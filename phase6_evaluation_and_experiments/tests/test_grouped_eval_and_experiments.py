"""
Unit tests for Phase 6 grouped 60/20/20 splitting, extended ablations, candidate recall, and privacy-utility evaluation.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase1_foundation.schemas.graph import DocumentGraph
from phase1_foundation.schemas.benchmark import BenchmarkPair
from phase1_foundation.schemas.primitives import RelationType
from phase3_extraction_and_baselines.extractor import MultiMechanismExtractor
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver
from phase5_classification_and_certificates.classifier import CCSTClassifier
from phase5_classification_and_certificates.tests.test_phase5 import _create_sample_graphs
from phase6_evaluation_and_experiments.run_heldout_eval import partition_benchmark_stratified, _infer_family_id
from phase6_evaluation_and_experiments.run_ablations import run_extended_ablations
from phase6_evaluation_and_experiments.additional_experiments import (
    run_candidate_recall_benchmark,
    run_privacy_utility_benchmark,
    evaluate_cross_domain_retrieval,
    run_scaling_and_memory_benchmark,
    evaluate_component_localization_metrics,
)


def test_grouped_split_zero_family_leakage():
    bench_path = PROJECT_ROOT / "data" / "benchmark" / "benchmark_240.jsonl"
    pairs = [json.loads(line) for line in open(bench_path, "r", encoding="utf-8") if line.strip()]
    tr, dv, te = partition_benchmark_stratified(pairs, train_frac=0.6, dev_frac=0.2, seed=42)

    assert len(tr) + len(dv) + len(te) == len(pairs)
    tr_fams = {_infer_family_id(p, i) for i, p in enumerate(tr)}
    dv_fams = {_infer_family_id(p, i) for i, p in enumerate(dv)}
    te_fams = {_infer_family_id(p, i) for i, p in enumerate(te)}

    assert len(tr_fams & dv_fams) == 0
    assert len(tr_fams & te_fams) == 0
    assert len(dv_fams & te_fams) == 0


def test_extended_ablations_candidate_recall_and_privacy_utility():
    g_a, g_b, g_c, g_d = _create_sample_graphs()
    sample_pairs = [
        (g_a, g_a, RelationType.AGREEMENT),
        (g_a, g_b, RelationType.CONTRADICTION_CANDIDATE),
        (g_a, g_c, RelationType.CONTEXTUAL_HETEROGENEITY),
        (g_a, g_d, RelationType.CROSS_DOMAIN_ANALOGY),
    ]
    ext_res = run_extended_ablations(sample_pairs)
    assert "w/o Species Context Dim" in ext_res
    assert "w/o Calibration & Fit (Prior Only)" in ext_res

    cand_res = run_candidate_recall_benchmark([g_a, g_b, g_c, g_d], subset_size=4, num_queries=2, top_k_exact=2)
    assert "configs" in cand_res
    assert "Tri-Index Union (Full I_sem U I_graph U I_ctx)" in cand_res["configs"]

    priv_res = run_privacy_utility_benchmark(sample_pairs, CCSTClassifier())
    assert set(priv_res.keys()) == {"policy_none", "policy_partial", "policy_strict"}
    assert priv_res["policy_strict"]["identifier_retention_pct"] <= priv_res["policy_none"]["identifier_retention_pct"]


def test_scaling_cross_domain_and_localization_metrics():
    g_a, g_b, g_c, g_d = _create_sample_graphs()
    scale_rows = run_scaling_and_memory_benchmark([g_a, g_b, g_c, g_d], subset_sizes=[4], num_queries=2)
    assert len(scale_rows) == 1
    assert scale_rows[0]["corpus_size_n"] == 4
    assert scale_rows[0]["peak_memory_mb"] >= 0.0

    bench_path = PROJECT_ROOT / "data" / "benchmark" / "benchmark_240.jsonl"
    bench_objs = [BenchmarkPair.model_validate_json(line) for line in open(bench_path, "r", encoding="utf-8") if line.strip()]
    loc = evaluate_component_localization_metrics(bench_objs[:30])
    assert loc["extraction_provenance_exact_pct"] == 100.0
    assert loc["sign_flip_localization_f1_pct"] >= 0.0

    cd_ret = evaluate_cross_domain_retrieval(bench_objs[:80], {})
    assert "CCST Unsigned + MechIndex (Proposed)" in cd_ret

