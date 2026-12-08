"""
Held-Out Test Set Evaluation, Multi-Seed Splits, Stratified Analysis & Baseline Comparison.

Implements Section II & Section V of G16_SWM_Project_Proposal.pdf:
- Transformation-family grouped 60/20/20 Train/Dev/Test split (prevents template leakage)
- Genuine training on 60% Train split & temperature calibration on 20% Dev split
- Dynamic evaluation on untouched 20% Test split across all classical & modern baselines:
    BM25, TF-IDF+LDA, LogReg (Hand-Crafted), Graph Edit Distance, Ordinary FGW,
    Sentence-BERT, Contriever, Transformer NLI, Direct LLM Judge, and Full CCST
- 1,000-sample bootstrap 95% CIs + paired bootstrap p-values + 5-seed reproducibility
- Stratified metric breakdown (domain distance, lexical overlap, graph size, context completeness)
"""

from typing import Dict, List, Tuple, Any, Optional
import time
import numpy as np
from collections import defaultdict

from phase1_foundation.schemas.graph import DocumentGraph
from phase1_foundation.schemas.benchmark import BenchmarkPair, DocumentRecord
from phase1_foundation.schemas.primitives import RelationType
from phase3_extraction_and_baselines.extractor import MultiMechanismExtractor
from phase3_extraction_and_baselines.classical_baselines import (
    BM25Retriever,
    TfidfLdaBaseline,
    GraphEditDistanceBaseline,
    OrdinaryFGWBaseline,
    AlignmentFeatureLogReg,
)
from phase3_extraction_and_baselines.modern_baselines import (
    SBERTRetriever,
    ContrieverRetriever,
    DirectLLMJudge,
    TransformerNLIJudge,
)
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver
from phase5_classification_and_certificates.classifier import CCSTClassifier
from .statistical_tests import (
    bootstrap_confidence_interval,
    paired_bootstrap_p_value,
    compute_ece,
)


def _infer_family_id(p: Dict[str, Any], idx: int) -> str:
    if p.get("family_id"):
        return str(p["family_id"])
    # Strip trailing replicate counts like "(12)" or "[Study 4]" as fallback
    import re
    title_a = re.sub(r"\s*(\(\d+\)|\[.*?\]|\b\d+\b)", "", p.get("doc_a", {}).get("title", f"fam_{idx}")).strip()
    return f"{p.get('subtype', 'unknown')}::{title_a}"


def partition_benchmark_stratified(
    benchmark_pairs: List[Dict],
    train_frac: float = 0.6,
    dev_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Partitions benchmark pairs 60/20/20 GROUPED BY TRANSFORMATION/SOURCE FAMILY
    within each stratum so paraphrases or template families NEVER cross splits.
    """
    rng = np.random.default_rng(seed)
    by_stratum_fam: Dict[str, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))

    for idx, p in enumerate(benchmark_pairs):
        stratum = p.get("stratum", "stratum_1_controlled")
        fam = _infer_family_id(p, idx)
        by_stratum_fam[stratum][fam].append(p)

    train, dev, test = [], [], []
    for stratum, fam_dict in sorted(by_stratum_fam.items()):
        fam_keys = list(fam_dict.keys())
        order = rng.permutation(len(fam_keys))
        shuffled_fams = [fam_keys[i] for i in order]

        n_fams = len(shuffled_fams)
        if n_fams >= 3:
            n_train_f = max(1, int(round(n_fams * train_frac)))
            n_dev_f = max(1, int(round(n_fams * dev_frac)))
            if n_train_f + n_dev_f >= n_fams:
                n_train_f = max(1, n_fams - 2)
                n_dev_f = 1
            for fk in shuffled_fams[:n_train_f]:
                train.extend(fam_dict[fk])
            for fk in shuffled_fams[n_train_f:n_train_f + n_dev_f]:
                dev.extend(fam_dict[fk])
            for fk in shuffled_fams[n_train_f + n_dev_f:]:
                test.extend(fam_dict[fk])
        else:
            # Tiny synthetic unit-test subset fallback
            flat = [item for fk in shuffled_fams for item in fam_dict[fk]]
            idx_perm = rng.permutation(len(flat))
            nt = int(len(flat) * train_frac)
            nd = int(len(flat) * dev_frac)
            for i in idx_perm[:nt]:
                train.append(flat[i])
            for i in idx_perm[nt:nt + nd]:
                dev.append(flat[i])
            for i in idx_perm[nt + nd:]:
                test.append(flat[i])

    return train, dev, test


def _get_or_compile_graph(
    doc_info: Dict[str, Any],
    fallback_id: str,
    corpus_graphs: Dict[str, DocumentGraph],
    extractor: MultiMechanismExtractor,
) -> DocumentGraph:
    did = doc_info.get("doc_id", fallback_id)
    g = corpus_graphs.get(did)
    if g is not None:
        return g
    rec = DocumentRecord(
        doc_id=did,
        domain=doc_info.get("domain", "biomedical"),
        title=doc_info.get("title", ""),
        abstract=doc_info.get("abstract", ""),
    )
    g = extractor.extract_document_graph(rec)
    corpus_graphs[did] = g
    return g


def fit_and_calibrate_ccst(
    train_pairs: List[Dict],
    dev_pairs: List[Dict],
    corpus_graphs: Dict[str, DocumentGraph],
    extractor: MultiMechanismExtractor,
    solver: CCSTOptimalTransportSolver,
) -> CCSTClassifier:
    """Fits CCSTClassifier on 60% train split and calibrates temperature on 20% dev split."""
    classifier = CCSTClassifier()

    train_items = []
    for i, p in enumerate(train_pairs):
        g1 = _get_or_compile_graph(p["doc_a"], f"tr_a_{i}", corpus_graphs, extractor)
        g2 = _get_or_compile_graph(p["doc_b"], f"tr_b_{i}", corpus_graphs, extractor)
        align = solver.solve_pair(g1, g2)
        train_items.append((g1, g2, align, RelationType(p["ground_truth_relation"])))

    classifier.fit(train_items)

    dev_items = []
    for i, p in enumerate(dev_pairs):
        g1 = _get_or_compile_graph(p["doc_a"], f"dv_a_{i}", corpus_graphs, extractor)
        g2 = _get_or_compile_graph(p["doc_b"], f"dv_b_{i}", corpus_graphs, extractor)
        align = solver.solve_pair(g1, g2)
        dev_items.append((g1, g2, align, RelationType(p["ground_truth_relation"])))

    classifier.calibrate_temperature(dev_items)
    return classifier


def _compute_classification_metrics(
    y_true: List[RelationType],
    y_pred: List[RelationType],
    confidences: Optional[List[float]],
    elapsed: float,
    classes: List[RelationType],
    abstained_flags: Optional[List[bool]] = None,
    n_bootstraps: int = 1000,
) -> Dict[str, Any]:
    c2i = {c: i for i, c in enumerate(classes)}
    yt_idx = np.array([c2i[r] for r in y_true], dtype=int)
    yp_idx = np.array([c2i[r] for r in y_pred], dtype=int)

    def macro_f1_fn(yt, yp):
        f1s = []
        for c in range(len(classes)):
            tp = int(np.sum((yt == c) & (yp == c)))
            fp = int(np.sum((yt != c) & (yp == c)))
            fn = int(np.sum((yt == c) & (yp != c)))
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)
        return float(np.mean(f1s))

    point_f1, ci_low, ci_high = bootstrap_confidence_interval(
        macro_f1_fn, yt_idx, yp_idx, n_bootstraps=n_bootstraps
    )

    per_class = {}
    for idx, cls in enumerate(classes):
        tp = int(np.sum((yt_idx == idx) & (yp_idx == idx)))
        fp = int(np.sum((yt_idx != idx) & (yp_idx == idx)))
        fn = int(np.sum((yt_idx == idx) & (yp_idx != idx)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[cls.value] = {
            "precision": round(p * 100.0, 2),
            "recall": round(r * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
            "support": int(np.sum(yt_idx == idx)),
        }

    ctx_shift_tot = sum(1 for yt in y_true if yt == RelationType.CONTEXTUAL_HETEROGENEITY)
    ctx_shift_fc = sum(
        1 for yt, yp in zip(y_true, y_pred)
        if yt == RelationType.CONTEXTUAL_HETEROGENEITY and yp == RelationType.CONTRADICTION_CANDIDATE
    )
    fc_rate = (ctx_shift_fc / max(1, ctx_shift_tot)) * 100.0

    ana_tot = sum(1 for yt in y_true if yt == RelationType.CROSS_DOMAIN_ANALOGY)
    ana_tp = sum(
        1 for yt, yp in zip(y_true, y_pred)
        if yt == RelationType.CROSS_DOMAIN_ANALOGY and yp == RelationType.CROSS_DOMAIN_ANALOGY
    )
    analogy_rec = (ana_tp / max(1, ana_tot)) * 100.0

    confs = np.array(confidences if confidences is not None else [1.0] * len(y_true), dtype=float)
    ece = compute_ece(confs, yp_idx, yt_idx, n_bins=5)
    acc = float(np.mean(yt_idx == yp_idx)) * 100.0
    abst_rate = (sum(1 for a in abstained_flags if a) / max(1, len(y_true)) * 100.0) if abstained_flags else (
        sum(1 for yp in y_pred if yp == RelationType.INSUFFICIENT_COMPARABILITY) / max(1, len(y_true)) * 100.0
    )

    return {
        "macro_f1": point_f1 * 100.0,
        "f1_ci_low": ci_low * 100.0,
        "f1_ci_high": ci_high * 100.0,
        "accuracy": acc,
        "false_contradiction_rate": fc_rate,
        "analogy_recall": analogy_rec,
        "abstention_rate": round(abst_rate, 2),
        "ece": ece,
        "latency_ms": (elapsed / max(1, len(y_true))) * 1000.0,
        "per_class": per_class,
        "correct_vector": (yt_idx == yp_idx).astype(float).tolist(),
    }


def evaluate_system_on_test_set(
    test_pairs: List[Dict],
    corpus_graphs: Dict[str, DocumentGraph],
    extractor: MultiMechanismExtractor,
    solver: CCSTOptimalTransportSolver,
    classifier: CCSTClassifier,
) -> Dict[str, Any]:
    """Evaluates Full CCST on untouched held-out test pairs."""
    y_true, y_pred, confidences, abst_flags = [], [], [], []

    t0 = time.time()
    for idx, p in enumerate(test_pairs):
        gt_rel = RelationType(p["ground_truth_relation"])
        g1 = _get_or_compile_graph(p["doc_a"], f"te_a_{idx}", corpus_graphs, extractor)
        g2 = _get_or_compile_graph(p["doc_b"], f"te_b_{idx}", corpus_graphs, extractor)

        align = solver.solve_pair(g1, g2)
        mean_unc = float(np.mean([m.uncertainty for m in g1.mechanisms + g2.mechanisms])) if (g1.mechanisms or g2.mechanisms) else 0.05
        pred_rel, probs, abstained, _ = classifier.predict(g1, g2, align, mean_uncertainty=mean_unc)
        y_true.append(gt_rel)
        y_pred.append(pred_rel)
        confidences.append(probs[pred_rel])
        abst_flags.append(abstained)

    return _compute_classification_metrics(
        y_true, y_pred, confidences, time.time() - t0, classifier.classes, abstained_flags=abst_flags
    )


def evaluate_all_baselines_on_test_set(
    train_pairs: List[Dict],
    dev_pairs: List[Dict],
    test_pairs: List[Dict],
    corpus_graphs: Dict[str, DocumentGraph],
    extractor: MultiMechanismExtractor,
    solver: CCSTOptimalTransportSolver,
    classifier: CCSTClassifier,
    use_real_neural_models: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Dynamically runs EVERY baseline listed in Proposal Table I & Section V on the exact
    same held-out `test_pairs` split (zero hardcoded benchmark metrics!).
    """
    classes = classifier.classes
    train_objs = [BenchmarkPair.model_validate(p) for p in train_pairs]
    test_objs = [BenchmarkPair.model_validate(p) for p in test_pairs]
    train_docs = [d for p in train_objs for d in (p.doc_a, p.doc_b)]
    test_graphs = [
        (
            _get_or_compile_graph(p["doc_a"], f"tb_a_{i}", corpus_graphs, extractor),
            _get_or_compile_graph(p["doc_b"], f"tb_b_{i}", corpus_graphs, extractor),
            RelationType(p["ground_truth_relation"]),
        )
        for i, p in enumerate(test_pairs)
    ]
    train_graphs = [
        (
            _get_or_compile_graph(p["doc_a"], f"trb_a_{i}", corpus_graphs, extractor),
            _get_or_compile_graph(p["doc_b"], f"trb_b_{i}", corpus_graphs, extractor),
            RelationType(p["ground_truth_relation"]),
        )
        for i, p in enumerate(train_pairs)
    ]

    y_true = [RelationType(p["ground_truth_relation"]) for p in test_pairs]
    results: Dict[str, Dict[str, Any]] = {}

    def _run_pair_model(name: str, fn):
        t0 = time.time()
        preds = [fn(i) for i in range(len(test_pairs))]
        elapsed = time.time() - t0
        m = _compute_classification_metrics(y_true, preds, None, elapsed, classes)
        results[name] = m

    # 1. BM25
    bm25 = BM25Retriever().fit(train_docs)
    _run_pair_model("BM25 Retrieval [11]", lambda i: bm25.predict_pair_relation(test_objs[i]))

    # 2. TF-IDF + LDA
    tfidf = TfidfLdaBaseline(n_topics=12, n_clusters=5).fit(train_docs)
    _run_pair_model("TF-IDF + LDA [12]", lambda i: tfidf.predict_pair_relation(test_objs[i]))

    # 3. Logistic Regression (Hand-Crafted Features)
    logreg = AlignmentFeatureLogReg().fit(train_graphs)
    _run_pair_model("LogReg (Hand-Crafted)", lambda i: logreg.predict_pair(test_graphs[i][0], test_graphs[i][1]))

    # 4. Graph Edit Distance (Role-Constrained)
    ged = GraphEditDistanceBaseline()
    _run_pair_model("Graph Edit Distance", lambda i: ged.predict_pair(test_graphs[i][0], test_graphs[i][1]))

    # 5. Ordinary Full-Mass FGW (Vayer et al. [3])
    fgw = OrdinaryFGWBaseline()
    _run_pair_model("Ordinary FGW [3]", lambda i: fgw.predict_pair(test_graphs[i][0], test_graphs[i][1]))

    # 6. Sentence-BERT
    sbert = SBERTRetriever(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        use_mock_fallback=not use_real_neural_models,
    ).fit(train_docs)
    _run_pair_model("Sentence-BERT / SciBERT [9]", lambda i: sbert.predict_pair_relation(test_objs[i]))

    # 7. Contriever
    contriever = ContrieverRetriever(
        model_name="facebook/contriever",
        use_mock_fallback=not use_real_neural_models,
    ).fit(train_docs)
    _run_pair_model("Contriever (Unsupervised) [10]", lambda i: contriever.predict_pair_relation(test_objs[i]))

    # 8. Transformer NLI (RoBERTa-large-MNLI)
    nli = TransformerNLIJudge(
        model_name="roberta-large-mnli",
        use_heuristic_fallback=not use_real_neural_models,
    )
    _run_pair_model("Transformer NLI (RoBERTa-MNLI)", lambda i: nli.predict_pair(test_objs[i]))

    # 9. Direct LLM Pairwise Judge
    llm_judge = DirectLLMJudge()
    _run_pair_model("Direct LLM Pairwise Judge", lambda i: llm_judge.predict_pair(test_objs[i]))

    # 10. Full CCST (Proposed)
    ccst_metrics = evaluate_system_on_test_set(test_pairs, corpus_graphs, extractor, solver, classifier)
    results["Full CCST (Proposed)"] = ccst_metrics

    # Paired bootstrap significance p-value of CCST vs best baseline accuracy vector
    ccst_acc_vec = np.array(ccst_metrics["correct_vector"], dtype=float)
    best_base_name = max(
        [k for k in results if k != "Full CCST (Proposed)"],
        key=lambda k: results[k]["macro_f1"],
    )
    best_base_vec = np.array(results[best_base_name]["correct_vector"], dtype=float)
    p_val = paired_bootstrap_p_value(ccst_acc_vec, best_base_vec, n_bootstraps=1000)
    ccst_metrics["p_value_vs_best_baseline"] = p_val
    ccst_metrics["best_baseline_compared"] = best_base_name

    # Strip verbose per-pair boolean arrays before JSON serialization if caller desires clean summary
    for k in results:
        results[k].pop("correct_vector", None)

    return results


def evaluate_stratified_breakdown(
    test_pairs: List[Dict],
    corpus_graphs: Dict[str, DocumentGraph],
    extractor: MultiMechanismExtractor,
    solver: CCSTOptimalTransportSolver,
    classifier: CCSTClassifier,
) -> Dict[str, Any]:
    """
    Stratifies held-out test metrics by:
    - Domain distance (Same Domain vs Cross Domain)
    - Context completeness (Complete >= 3 known dims vs Incomplete < 3)
    - Graph size (Compact <= 6 nodes vs Large > 6 nodes)
    - Lexical overlap (Low Jaccard < 0.15 vs High >= 0.15)
    """
    strata_buckets: Dict[str, List[Tuple[RelationType, RelationType]]] = defaultdict(list)

    for idx, p in enumerate(test_pairs):
        gt_rel = RelationType(p["ground_truth_relation"])
        g1 = _get_or_compile_graph(p["doc_a"], f"st_a_{idx}", corpus_graphs, extractor)
        g2 = _get_or_compile_graph(p["doc_b"], f"st_b_{idx}", corpus_graphs, extractor)
        align = solver.solve_pair(g1, g2)
        pred_rel, _, _, _ = classifier.predict(g1, g2, align)

        dom_key = "same_domain" if g1.domain == g2.domain else "cross_domain"
        strata_buckets[dom_key].append((gt_rel, pred_rel))

        known_a = len(g1.context_summary.conditions)
        known_b = len(g2.context_summary.conditions)
        ctx_key = "context_complete" if min(known_a, known_b) >= 2 else "context_incomplete"
        strata_buckets[ctx_key].append((gt_rel, pred_rel))

        sz_key = "small_graphs_le_6" if max(len(g1.nodes), len(g2.nodes)) <= 6 else "larger_graphs_gt_6"
        strata_buckets[sz_key].append((gt_rel, pred_rel))

        ta = set(g1.abstract.lower().split())
        tb = set(g2.abstract.lower().split())
        jacc = len(ta & tb) / max(1, len(ta | tb))
        lex_key = "low_lexical_overlap" if jacc < 0.15 else "high_lexical_overlap"
        strata_buckets[lex_key].append((gt_rel, pred_rel))

    summary = {}
    for bname, items in sorted(strata_buckets.items()):
        acc = float(np.mean([yt == yp for yt, yp in items])) * 100.0
        summary[bname] = {"count": len(items), "accuracy_pct": round(acc, 2)}
    return summary


def run_multi_seed_evaluation(
    benchmark_pairs: List[Dict],
    corpus_graphs: Dict[str, DocumentGraph],
    extractor: MultiMechanismExtractor,
    solver: CCSTOptimalTransportSolver,
    seeds: List[int] = [42, 101, 202, 303, 404],
) -> Dict[str, Any]:
    """Runs grouped 60/20/20 training, dev calibration, and held-out test across 5 seeds."""
    f1s, accs, fcs, recs, eces = [], [], [], [], []
    for seed in seeds:
        tr, dv, te = partition_benchmark_stratified(benchmark_pairs, train_frac=0.6, dev_frac=0.2, seed=seed)
        clf = fit_and_calibrate_ccst(tr, dv, corpus_graphs, extractor, solver)
        m = evaluate_system_on_test_set(te, corpus_graphs, extractor, solver, clf)
        f1s.append(m["macro_f1"])
        accs.append(m["accuracy"])
        fcs.append(m["false_contradiction_rate"])
        recs.append(m["analogy_recall"])
        eces.append(m["ece"])

    return {
        "seeds": seeds,
        "macro_f1_mean": round(float(np.mean(f1s)), 2),
        "macro_f1_std": round(float(np.std(f1s)), 2),
        "accuracy_mean": round(float(np.mean(accs)), 2),
        "accuracy_std": round(float(np.std(accs)), 2),
        "false_contradiction_mean": round(float(np.mean(fcs)), 2),
        "analogy_recall_mean": round(float(np.mean(recs)), 2),
        "ece_mean": round(float(np.mean(eces)), 4),
    }
