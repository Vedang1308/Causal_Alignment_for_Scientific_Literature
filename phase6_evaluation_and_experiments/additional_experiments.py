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

from typing import Dict, List, Tuple, Any
import time
import math
import numpy as np

from phase1_foundation.schemas.graph import DocumentGraph
from phase1_foundation.schemas.benchmark import BenchmarkPair, DocumentRecord
from phase1_foundation.schemas.primitives import RelationType
from phase3_extraction_and_baselines.classical_baselines import BM25Retriever, TfidfLdaBaseline
from phase3_extraction_and_baselines.modern_baselines import SBERTRetriever, ContrieverRetriever
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver
from phase4_ccst_solver_and_indexing.candidate_retriever import CandidateRetriever
from phase4_ccst_solver_and_indexing.privacy_gate import PrivacyGate
from phase5_classification_and_certificates.classifier import CCSTClassifier
from phase5_classification_and_certificates.discovery_graph import DiscoveryGraphAnalyzer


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
    eval_pairs: List[BenchmarkPair] = []
    seen_fams = set()
    for p in benchmark_pairs:
        fam = p.family_id or p.pair_id
        if fam not in seen_fams:
            seen_fams.add(fam)
            eval_pairs.append(p)
        if len(eval_pairs) >= max_queries:
            break
    if len(eval_pairs) < min(max_queries, len(benchmark_pairs)):
        for p in benchmark_pairs:
            if p not in eval_pairs:
                eval_pairs.append(p)
            if len(eval_pairs) >= max_queries:
                break
    all_docs: List[DocumentRecord] = []
    seen_ids = set()
    for p in eval_pairs:
        for d in (p.doc_a, p.doc_b):
            if d.doc_id not in seen_ids:
                seen_ids.add(d.doc_id)
                all_docs.append(d)

    results: Dict[str, Dict[str, float]] = {}

    def _compute_ranking_metrics(rank_fn) -> Dict[str, float]:
        rr, r_k, n_k = [], {k: [] for k in top_k_list}, {k: [] for k in top_k_list}
        for p in eval_pairs:
            ranked_ids = [did for did in rank_fn(p) if did != p.doc_a.doc_id]
            target_id = p.doc_b.doc_id
            if target_id in ranked_ids:
                rk = ranked_ids.index(target_id) + 1
                rr.append(1.0 / rk)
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

    max_k = max(top_k_list) + 2
    bm25 = BM25Retriever().fit(all_docs)
    results["BM25 Retrieval"] = _compute_ranking_metrics(
        lambda p: [d for d, _ in bm25.query(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)]
    )

    tfidf = TfidfLdaBaseline(n_topics=10, n_clusters=5).fit(all_docs)
    results["TF-IDF Retrieval"] = _compute_ranking_metrics(
        lambda p: [d for d, _ in tfidf.query_by_tfidf(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)]
    )

    sbert = SBERTRetriever(model_name="sentence-transformers/all-MiniLM-L6-v2", use_mock_fallback=True).fit(all_docs)
    results["Sentence-BERT"] = _compute_ranking_metrics(
        lambda p: [d for d, _ in sbert.query(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)]
    )

    contriever = ContrieverRetriever(model_name="facebook/contriever", use_mock_fallback=True).fit(all_docs)
    results["Contriever"] = _compute_ranking_metrics(
        lambda p: [d for d, _ in contriever.query(f"{p.doc_a.title} {p.doc_a.abstract}", top_k=max_k)]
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

    results["CCST Dual-View (Proposed)"] = _compute_ranking_metrics(_ccst_rank)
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

    configs = {
        "Tri-Index Union (Full I_sem U I_graph U I_ctx)": lambda g: {c.doc_id for c in retriever.retrieve(g).candidates},
        "w/o Mechanism Index (I_sem U I_ctx)": lambda g: (
            {did for did, _ in retriever.semantic_index.query(embeddings_dict[g.doc_id], top_k=15)} if embeddings_dict and g.doc_id in embeddings_dict else set()
        ) | {did for did, _ in retriever.context_index.query(g, top_k=10)},
        "Semantic Index Only (I_sem)": lambda g: (
            {did for did, _ in retriever.semantic_index.query(embeddings_dict[g.doc_id], top_k=15)} if embeddings_dict and g.doc_id in embeddings_dict else set()
        ),
        "Mechanism Index Only (I_graph)": lambda g: {did for did, _ in retriever.mechanism_index.query(g, top_k=15)},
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
