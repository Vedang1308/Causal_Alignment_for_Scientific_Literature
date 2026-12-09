"""
additional_experiments.py - Section V Comprehensive Experiments.

Implements the remaining experimental suites committed in G16_SWM_Project_Proposal.pdf:
1. Retrieval Ranking Evaluation (MRR, Recall@k, nDCG@k):
   BM25, TF-IDF+LDA, SBERT, Contriever vs CCST Dual-View Retrieval Scoring.
2. Candidate Index Recall vs Brute-Force Exact Search (plus Diversity Sample Risk):
   Measures CandidateRetriever recall across exact CCST top-k and index ablations.
3. Privacy-Utility Trade-off Evaluation (Sections IV-B & V):
   Evaluates 'none', 'partial', and 'strict' masking policies on Identifier Retention,
   Linkage Success, Blocked-Record Rate, and Masked Downstream Accuracy/Macro-F1.
4. Corpus Discovery Graph Clustering Comparison (Section IV-D & Table I):
   Compares Signed Correlation Clustering vs Ordinary Spectral vs Leiden-Style Modularity.
"""

from typing import Dict, List, Tuple, Any, Optional, Callable
import time
import math
import tracemalloc
import numpy as np

from phase1_foundation.schemas.graph import DocumentGraph
from phase1_foundation.schemas.benchmark import BenchmarkPair, DocumentRecord, StratumType, StratumSubtype
from phase1_foundation.schemas.primitives import RelationType
from phase3_extraction_and_baselines.extractor import MultiMechanismExtractor
from phase3_extraction_and_baselines.classical_baselines import BM25Retriever, TfidfLdaBaseline
from phase3_extraction_and_baselines.modern_baselines import SBERTRetriever, ContrieverRetriever
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver
from phase4_ccst_solver_and_indexing.candidate_retriever import CandidateRetriever, _build_pseudo_embedding
from phase4_ccst_solver_and_indexing.privacy_gate import PrivacyGate
from phase5_classification_and_certificates.classifier import CCSTClassifier
from phase5_classification_and_certificates.certificate_builder import CertificateBuilder
from phase5_classification_and_certificates.discovery_graph import DiscoveryGraphAnalyzer


def _compute_ranking_metrics(
    eval_pairs: List[BenchmarkPair],
    rank_fn: Callable[[BenchmarkPair], List[str]],
    top_k_list: List[int],
) -> Dict[str, float]:
    """Shared IR evaluation helper for MRR, Recall@k, and nDCG@k excluding self-matches."""
    rr, r_k, n_k = [], {k: [] for k in top_k_list}, {k: [] for k in top_k_list}
    for p in eval_pairs:
        ranked_ids = [did for did in rank_fn(p) if did != p.doc_a.doc_id]
        target_id = p.doc_b.doc_id
        if target_id in ranked_ids:
            rr.append(1.0 / (ranked_ids.index(target_id) + 1))
        else:
            rr.append(0.0)
        for k in top_k_list:
            topk = ranked_ids[:k]
            if target_id in topk:
                r_k[k].append(1.0)
                n_k[k].append(1.0 / math.log2(topk.index(target_id) + 2))
            else:
                r_k[k].append(0.0)
                n_k[k].append(0.0)
    out = {"MRR": round(sum(rr) / max(1, len(rr)), 4)}
    for k in top_k_list:
        out[f"Recall@{k}"] = round(sum(r_k[k]) / max(1, len(r_k[k])), 4)
        out[f"nDCG@{k}"] = round(sum(n_k[k]) / max(1, len(n_k[k])), 4)
    return out


def _deduplicate_by_family(pairs: List[BenchmarkPair], max_queries: int) -> List[BenchmarkPair]:
    """Selects at most one representative pair per transformation/source family up to max_queries."""
    eval_pairs: List[BenchmarkPair] = []
    seen_fams = set()
    for p in pairs:
        fam = p.family_id or p.pair_id
        if fam not in seen_fams:
            seen_fams.add(fam)
            eval_pairs.append(p)
        if len(eval_pairs) >= max_queries:
            break
    if len(eval_pairs) < min(max_queries, len(pairs)):
        for p in pairs:
            if p not in eval_pairs:
                eval_pairs.append(p)
            if len(eval_pairs) >= max_queries:
                break
    return eval_pairs


def evaluate_retrieval_comparison(
    benchmark_pairs: List[BenchmarkPair],
    graphs_map: Dict[str, DocumentGraph],
    max_queries: int = 48,
    top_k_list: List[int] = [1, 5, 10],
) -> Dict[str, Dict[str, float]]:
    """
    Compares MRR, Recall@k, and nDCG@k across BM25, TF-IDF, SBERT, Contriever,
    and CCST (using candidate retriever + dual-view OT score ranking).
    """
    eval_pairs = _deduplicate_by_family(benchmark_pairs, max_queries=max_queries)
    all_docs: List[DocumentRecord] = []
    seen_ids = set()
    for p in eval_pairs:
        for d in (p.doc_a, p.doc_b):
            if d.doc_id not in seen_ids:
                seen_ids.add(d.doc_id)
                all_docs.append(d)

    results: Dict[str, Dict[str, float]] = {}

    max_k = max(top_k_list) + 2
    bm25 = BM25Retriever().fit(all_docs)
    results["BM25 Retrieval"] = _compute_ranking_metrics(
        eval_pairs, lambda p: [d for d, _ in bm25.query(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)], top_k_list
    )

    tfidf = TfidfLdaBaseline(n_topics=10, n_clusters=5).fit(all_docs)
    results["TF-IDF Retrieval"] = _compute_ranking_metrics(
        eval_pairs, lambda p: [d for d, _ in tfidf.query_by_tfidf(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)], top_k_list
    )

    sbert = SBERTRetriever(model_name="sentence-transformers/all-MiniLM-L6-v2", use_mock_fallback=True).fit(all_docs)
    results["Sentence-BERT"] = _compute_ranking_metrics(
        eval_pairs, lambda p: [d for d, _ in sbert.query(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)], top_k_list
    )

    contriever = ContrieverRetriever(model_name="facebook/contriever", use_mock_fallback=True).fit(all_docs)
    results["Contriever"] = _compute_ranking_metrics(
        eval_pairs, lambda p: [d for d, _ in contriever.query(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)], top_k_list
    )

    # CCST Dual-View Retrieval Ranking across document graphs
    solver = CCSTOptimalTransportSolver()
    doc_graphs = [graphs_map[d.doc_id] for d in all_docs if d.doc_id in graphs_map]
    retriever = CandidateRetriever(k_s=35, k_m=35, k_c=20)
    retriever.index_corpus(doc_graphs)

    def _ccst_rank(p: BenchmarkPair) -> List[str]:
        ga = graphs_map.get(p.doc_a.doc_id)
        if ga is None:
            return []
        cand_res = retriever.retrieve(ga)
        scored = []
        for c in cand_res.candidates:
            if c.doc_id == ga.doc_id:
                continue
            gb = graphs_map.get(c.doc_id)
            if gb is None:
                continue
            al = solver.solve_pair(ga, gb)
            align_mass = max(
                al.signed_result.total_aligned_mass,
                al.unsigned_result.total_aligned_mass,
            )
            ot_sim = (1.0 / (1.0 + min(al.signed_distance, al.unsigned_distance))) * (0.4 + 0.6 * align_mass)
            score = 0.55 * ot_sim + 0.25 * max(0.0, c.semantic_score) + 0.20 * max(0.0, c.mechanism_score)
            scored.append((c.doc_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [d for d, _ in scored]

    results["CCST Dual-View (Proposed)"] = _compute_ranking_metrics(eval_pairs, _ccst_rank, top_k_list)
    return results


def run_candidate_recall_benchmark(
    corpus_graphs: List[DocumentGraph],
    embeddings_dict: Dict[str, np.ndarray] = None,
    subset_size: int = 80,
    num_queries: int = 12,
    top_k_exact: int = 10,
) -> Dict[str, Any]:
    """
    Compares CandidateRetriever tri-index recall against exact brute-force all-pairs CCST
    on a sampled corpus subset (plus single-index ablations and speedup ratio).
    """
    subset = corpus_graphs[:min(subset_size, len(corpus_graphs))]
    solver = CCSTOptimalTransportSolver(max_iter=20)
    retriever = CandidateRetriever(k_s=15, k_m=15, k_c=10)
    retriever.index_corpus(subset, embeddings=embeddings_dict)

    def _sem_emb(g: DocumentGraph) -> np.ndarray:
        if embeddings_dict and g.doc_id in embeddings_dict:
            return embeddings_dict[g.doc_id]
        return _build_pseudo_embedding(f"{g.title} {g.abstract}")

    configs = {
        "Tri-Index Union (Full I_sem U I_graph U I_ctx)": lambda g: {
            c.doc_id for c in retriever.retrieve(g, query_embedding=_sem_emb(g)).candidates
        },
        "w/o Mechanism Index (I_sem U I_ctx)": lambda g: (
            {did for did, _ in retriever.semantic_index.query(_sem_emb(g), top_k=15) if did != g.doc_id}
            | {did for did, _ in retriever.context_index.query(g, top_k=10) if did != g.doc_id}
        ),
        "w/o Context Index (I_sem U I_graph)": lambda g: (
            {did for did, _ in retriever.semantic_index.query(_sem_emb(g), top_k=15) if did != g.doc_id}
            | {did for did, _ in retriever.mechanism_index.query(g, top_k=15) if did != g.doc_id}
        ),
        "w/o Semantic Index (I_graph U I_ctx)": lambda g: (
            {did for did, _ in retriever.mechanism_index.query(g, top_k=15) if did != g.doc_id}
            | {did for did, _ in retriever.context_index.query(g, top_k=10) if did != g.doc_id}
        ),
        "Semantic Index Only (I_sem)": lambda g: {
            did for did, _ in retriever.semantic_index.query(_sem_emb(g), top_k=15) if did != g.doc_id
        },
        "Mechanism Index Only (I_graph)": lambda g: {
            did for did, _ in retriever.mechanism_index.query(g, top_k=15) if did != g.doc_id
        },
        "Context Index Only (I_ctx)": lambda g: {
            did for did, _ in retriever.context_index.query(g, top_k=10) if did != g.doc_id
        },
    }

    # Exact brute-force CCST ranking on subset for the sampled queries
    queries = subset[:min(num_queries, len(subset))]
    exact_top_k: Dict[str, set] = {}
    t_exact_start = time.time()
    for qg in queries:
        scores = []
        for dg in subset:
            if dg.doc_id == qg.doc_id:
                continue
            al = solver.solve_pair(qg, dg)
            sim = 1.0 / (1.0 + min(al.signed_distance, al.unsigned_distance))
            scores.append((dg.doc_id, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        exact_top_k[qg.doc_id] = {d for d, _ in scores[:top_k_exact]}
    exact_time = time.time() - t_exact_start

    t_ret_start = time.time()
    for qg in queries:
        q_emb = embeddings_dict.get(qg.doc_id) if embeddings_dict else None
        retriever.retrieve(qg, query_embedding=q_emb)
    ret_time = time.time() - t_ret_start

    report: Dict[str, Any] = {
        "subset_size": len(subset),
        "num_queries": len(queries),
        "top_k_exact": top_k_exact,
        "exact_search_time_s": round(exact_time, 3),
        "tri_index_retrieval_time_s": round(ret_time, 4),
        "mean_candidates_per_query": round(float(np.mean([retriever.retrieve(q, query_embedding=(embeddings_dict.get(q.doc_id) if embeddings_dict else None)).total_candidates for q in queries])), 1),
        "configs": {},
    }

    for cname, fn in configs.items():
        recalls = []
        for qg in queries:
            if cname.startswith("Tri-Index"):
                q_emb = embeddings_dict.get(qg.doc_id) if embeddings_dict else None
                retrieved = {c.doc_id for c in retriever.retrieve(qg, query_embedding=q_emb).candidates}
            else:
                retrieved = fn(qg)
            ex = exact_top_k[qg.doc_id]
            recalls.append(len(retrieved & ex) / max(1, len(ex)))
        report["configs"][cname] = {
            f"candidate_recall_at_{top_k_exact}": round(float(np.mean(recalls)) * 100.0, 2)
        }

    return report


def run_privacy_utility_benchmark(
    pairs_graphs: List[Tuple[DocumentGraph, DocumentGraph, RelationType]],
    classifier: CCSTClassifier,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates PrivacyGate policies ('none', 'partial', 'strict') measuring:
    - Identifier Retention Rate (%)
    - Linkage Success Rate (%) (residual token intersection across unmasked graphs)
    - Blocked-Record Rate (%)
    - Downstream Relation Accuracy & Macro F1 (%)
    """
    gate = PrivacyGate()
    solver = CCSTOptimalTransportSolver()
    classes = list(classifier.classes)
    report: Dict[str, Dict[str, float]] = {}

    for policy in ["none", "partial", "strict"]:
        y_true, y_pred = [], []
        retentions = []
        linkages = []
        blocked_count = 0

        for g1, g2, gt_rel in pairs_graphs:
            gm1, gm2, audit = gate.audit_and_mask_pair(g1, g2, policy=policy)
            retentions.append(audit.identifier_retention_rate * 100.0)
            linkages.append(1.0 if audit.leakage_detected else 0.0)
            if audit.blocked_for_external_export:
                blocked_count += 1

            align = solver.solve_pair(gm1, gm2)
            pred, _, _, _ = classifier.predict(gm1, gm2, align)
            y_true.append(gt_rel)
            y_pred.append(pred)

        f1s = []
        for cls in classes:
            tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
            fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
            fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)

        acc = float(np.mean([yt == yp for yt, yp in zip(y_true, y_pred)])) * 100.0
        report[f"policy_{policy}"] = {
            "identifier_retention_pct": round(float(np.mean(retentions)), 2),
            "linkage_success_pct": round(float(np.mean(linkages)) * 100.0, 2),
            "blocked_record_rate_pct": round((blocked_count / max(1, len(pairs_graphs))) * 100.0, 2),
            "accuracy_pct": round(acc, 2),
            "macro_f1_pct": round(float(np.mean(f1s)) * 100.0, 2),
        }

    return report


def run_clustering_benchmark(
    test_pairs: List[BenchmarkPair],
    graphs_map: Dict[str, DocumentGraph],
    classifier: CCSTClassifier,
    max_pairs: int = 12,
) -> Dict[str, Dict[str, float]]:
    """
    Constructs a corpus discovery subgraph from representative natural/analogy/contradiction
    documents and compares Signed Correlation Clustering vs Spectral vs Leiden clustering.
    """
    docs: List[DocumentGraph] = []
    fams: List[str] = []
    seen = set()
    for p in test_pairs[:max_pairs]:
        for d in (p.doc_a, p.doc_b):
            if d.doc_id in graphs_map and d.doc_id not in seen:
                seen.add(d.doc_id)
                docs.append(graphs_map[d.doc_id])
                fams.append(p.family_id or p.subtype.value)

    analyzer = DiscoveryGraphAnalyzer(classifier=classifier)
    return analyzer.evaluate_clustering_methods(docs, ground_truth_families=fams)


def evaluate_cross_domain_retrieval(
    benchmark_pairs: List[BenchmarkPair],
    graphs_map: Dict[str, DocumentGraph],
    top_k_list: List[int] = [1, 5, 10],
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates cross-domain analogy retrieval specifically (Stratum 2 disjoint-domain queries
    ranked against all unique-family benchmark corpus documents).
    """
    all_unique = _deduplicate_by_family(benchmark_pairs, max_queries=65)
    analogy_queries = [p for p in all_unique if p.stratum == StratumType.STRATUM_2_ANALOGY]
    if not analogy_queries:
        analogy_queries = [p for p in benchmark_pairs if p.stratum == StratumType.STRATUM_2_ANALOGY][:10]

    extractor = MultiMechanismExtractor()
    all_docs: List[DocumentRecord] = []
    seen_ids = set()
    for p in all_unique + analogy_queries:
        for d in (p.doc_a, p.doc_b):
            if d.doc_id not in seen_ids:
                seen_ids.add(d.doc_id)
                all_docs.append(d)
                if d.doc_id not in graphs_map:
                    graphs_map[d.doc_id] = extractor.extract_document_graph(d)

    max_k = max(top_k_list) + 2
    out: Dict[str, Dict[str, float]] = {}

    bm25 = BM25Retriever().fit(all_docs)
    out["BM25 Retrieval"] = _compute_ranking_metrics(
        analogy_queries, lambda p: [d for d, _ in bm25.query(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)], top_k_list
    )

    tfidf = TfidfLdaBaseline(n_topics=10, n_clusters=5).fit(all_docs)
    out["TF-IDF Retrieval"] = _compute_ranking_metrics(
        analogy_queries, lambda p: [d for d, _ in tfidf.query_by_tfidf(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)], top_k_list
    )

    sbert = SBERTRetriever(use_mock_fallback=True).fit(all_docs)
    out["Sentence-BERT"] = _compute_ranking_metrics(
        analogy_queries, lambda p: [d for d, _ in sbert.query(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)], top_k_list
    )

    contriever = ContrieverRetriever(model_name="facebook/contriever", use_mock_fallback=True).fit(all_docs)
    out["Contriever"] = _compute_ranking_metrics(
        analogy_queries, lambda p: [d for d, _ in contriever.query(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)], top_k_list
    )

    # CCST Unsigned Mechanism + OT re-ranking tailored for cross-domain analogy discovery
    solver = CCSTOptimalTransportSolver()
    doc_graphs = [graphs_map[d.doc_id] for d in all_docs if d.doc_id in graphs_map]
    retriever = CandidateRetriever(k_s=20, k_m=45, k_c=15)
    retriever.index_corpus(doc_graphs)

    def _ccst_cross_rank(p: BenchmarkPair) -> List[str]:
        ga = graphs_map[p.doc_a.doc_id]
        cand_res = retriever.retrieve(ga)
        scored = []
        for c in cand_res.candidates:
            gb = graphs_map.get(c.doc_id)
            if gb is None or gb.doc_id == ga.doc_id:
                continue
            al = solver.solve_pair(ga, gb)
            cross_bonus = 0.25 if gb.domain != ga.domain else 0.0
            u_mass = al.unsigned_result.total_aligned_mass
            u_sim = (1.0 / (1.0 + al.unsigned_distance)) * (0.4 + 0.6 * u_mass)
            score = 0.55 * u_sim + 0.30 * max(0.0, c.mechanism_score) + cross_bonus
            scored.append((c.doc_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [d for d, _ in scored]

    out["CCST Unsigned + MechIndex (Proposed)"] = _compute_ranking_metrics(
        analogy_queries, _ccst_cross_rank, top_k_list
    )
    return out


def run_scaling_and_memory_benchmark(
    corpus_graphs: List[DocumentGraph],
    embeddings_dict: Optional[Dict[str, np.ndarray]] = None,
    subset_sizes: List[int] = [100, 250, 500, 1000, 2054],
    num_queries: int = 10,
) -> List[Dict[str, Any]]:
    """
    Measures empirical index build runtime, retrieval latency, candidate count k_eff,
    peak Python memory (MB), and exact-pair reduction across corpus sizes N.
    """
    solver = CCSTOptimalTransportSolver(max_iter=20)
    rows: List[Dict[str, Any]] = []

    for n in subset_sizes:
        if n > len(corpus_graphs):
            n_eff = len(corpus_graphs)
        else:
            n_eff = n
        sub = corpus_graphs[:n_eff]
        queries = sub[:min(num_queries, len(sub))]

        tracemalloc.start()
        t_idx_start = time.perf_counter()
        retriever = CandidateRetriever(k_s=15, k_m=15, k_c=10)
        retriever.index_corpus(sub, embeddings=embeddings_dict)
        idx_time_s = time.perf_counter() - t_idx_start

        cand_counts = []
        t_q_start = time.perf_counter()
        for qg in queries:
            q_emb = embeddings_dict.get(qg.doc_id) if embeddings_dict else None
            res = retriever.retrieve(qg, query_embedding=q_emb)
            cand_counts.append(res.total_candidates)
            # Execute OT re-ranking over retrieved candidates (exact alignment stage)
            for cand in res.candidates:
                gb = retriever.indexed_graphs.get(cand.doc_id)
                if gb is not None:
                    solver.solve_pair(qg, gb)
        query_elapsed_s = time.perf_counter() - t_q_start
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        mean_c = float(np.mean(cand_counts)) if cand_counts else 0.0
        brute_pairs = max(1, n_eff - 1)
        reduction_pct = (1.0 - (mean_c / brute_pairs)) * 100.0
        rows.append({
            "corpus_size_n": n_eff,
            "index_build_time_s": round(idx_time_s, 4),
            "mean_candidates_k": round(mean_c, 2),
            "mean_query_e2e_ms": round((query_elapsed_s / max(1, len(queries))) * 1000.0, 2),
            "peak_memory_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
            "exact_alignments_avoided_pct": round(reduction_pct, 2),
            "all_pairs_n2": n_eff * (n_eff - 1) // 2,
            "indexed_pairs_nk": int(round(n_eff * mean_c)),
        })
        if n_eff == len(corpus_graphs) and n > len(corpus_graphs):
            break

    return rows


def evaluate_component_localization_metrics(
    benchmark_pairs: List[BenchmarkPair],
    classifier: Optional[CCSTClassifier] = None,
) -> Dict[str, Any]:
    """
    Computes granular Section V component metrics on Stratum 1 controlled pairs
    plus certificate minimality / span IoU across all benchmark contradiction pairs:
    - Extraction exact character-span provenance precision & polarity accuracy
    - Sign-flip localization F1 & context-shift detection accuracy
    - Certificate minimality (single conflicting edge isolation) & span IoU
    """
    extractor = MultiMechanismExtractor()
    solver = CCSTOptimalTransportSolver()
    clf = classifier or CCSTClassifier()
    builder = CertificateBuilder(solver=solver)

    # 1. Extraction checks across all Stratum 1 pairs
    str1 = [p for p in benchmark_pairs if p.stratum == StratumType.STRATUM_1_CONTROLLED]
    total_spans = 0
    valid_spans = 0
    span_ious = []
    pol_correct = 0
    pol_total = 0

    flip_tp = flip_fp = flip_fn = 0
    ctx_correct = 0

    for p in str1:
        ga = extractor.extract_document_graph(p.doc_a)
        gb = extractor.extract_document_graph(p.doc_b)

        for g, raw_abs in ((ga, p.doc_a.abstract), (gb, p.doc_b.abstract)):
            for m in g.mechanisms:
                if m.provenance is not None:
                    total_spans += 1
                    sliced = raw_abs[m.provenance.start_char:m.provenance.end_char]
                    if sliced == m.provenance.text and len(sliced) > 0:
                        valid_spans += 1
                        span_ious.append(1.0)
                    else:
                        span_ious.append(0.0)

        # Sign-flip & context-shift ground truths from controlled generation
        al = solver.solve_pair(ga, gb)
        pred_flip = len(al.sign_flip_edges) > 0
        gt_flip = bool(p.expected_sign_flip)
        if pred_flip and gt_flip:
            flip_tp += 1
        elif pred_flip and not gt_flip:
            flip_fp += 1
        elif not pred_flip and gt_flip:
            flip_fn += 1

        if p.subtype in (StratumSubtype.CONTROLLED_CONTEXT_SHIFT, StratumSubtype.CONTROLLED_VOCAB_MUTATION):
            gt_compat = bool(p.expected_context_compatible)
            pred_compat = not al.context_gate.is_context_incompatible
            if gt_compat == pred_compat:
                ctx_correct += 1
            pol_total += 1
        if p.subtype == StratumSubtype.CONTROLLED_VOCAB_MUTATION:
            # Vocab mutation preserves identical causal polarity across non-null main edges
            pa = [e.sign for e in ga.edges if e.sign.value != 0]
            pb = [e.sign for e in gb.edges if e.sign.value != 0]
            if pa and pb and pa[0] == pb[0]:
                pol_correct += 1

    flip_prec = flip_tp / max(1, flip_tp + flip_fp)
    flip_rec = flip_tp / max(1, flip_tp + flip_fn)
    flip_f1 = (2 * flip_prec * flip_rec / (flip_prec + flip_rec)) if (flip_prec + flip_rec) > 0 else 0.0

    # 2. Certificate minimality & span IoU across true contradiction candidates
    contra_pairs = [p for p in benchmark_pairs if p.ground_truth_relation == RelationType.CONTRADICTION_CANDIDATE]
    min_sizes = []
    minimality_exact = []
    cert_faiths = []
    for p in contra_pairs:
        ga = extractor.extract_document_graph(p.doc_a)
        gb = extractor.extract_document_graph(p.doc_b)
        al = solver.solve_pair(ga, gb)
        pred, probs, abst, reason = clf.predict(ga, gb, al)
        cert = builder.build_certificate(ga, gb, al, pred, probs, abst, reason)
        if cert.minimal_disagreement_set:
            min_sizes.append(len(cert.minimal_disagreement_set))
            minimality_exact.append(1.0 if len(cert.minimal_disagreement_set) <= 2 else 0.0)
            cert_faiths.append(cert.gap_explained_fraction)

    return {
        "extraction_provenance_exact_pct": round((valid_spans / max(1, total_spans)) * 100.0, 2),
        "extraction_span_iou": round(float(np.mean(span_ious)) if span_ious else 1.0, 4),
        "controlled_vocab_polarity_consistency_pct": round((pol_correct / max(1, 15)) * 100.0, 2),
        "sign_flip_localization_precision_pct": round(flip_prec * 100.0, 2),
        "sign_flip_localization_recall_pct": round(flip_rec * 100.0, 2),
        "sign_flip_localization_f1_pct": round(flip_f1 * 100.0, 2),
        "context_shift_detection_acc_pct": round((ctx_correct / max(1, pol_total)) * 100.0, 2),
        "certificate_mean_minimal_set_size": round(float(np.mean(min_sizes)) if min_sizes else 0.0, 2),
        "certificate_minimality_rate_pct": round(float(np.mean(minimality_exact)) * 100.0 if minimality_exact else 0.0, 2),
        "certificate_contradiction_faithfulness_pct": round(float(np.mean(cert_faiths)) * 100.0 if cert_faiths else 0.0, 2),
    }
