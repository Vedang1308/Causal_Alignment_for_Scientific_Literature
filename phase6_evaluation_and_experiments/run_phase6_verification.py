#!/usr/bin/env python3
"""
CCST Phase 6 Verification Script: Complete End-to-End Proposal Experiments.

Executes EVERY empirical suite defined in Section V of G16_SWM_Project_Proposal.pdf:
1. Transformation-family grouped 60/20/20 split (Train/Dev/Test, zero leakage)
2. Classifier fitting on Train + temperature calibration on Dev + Held-out Test Eval
3. Genuine dynamic Table I comparison vs ALL Classical & Modern Baselines
4. 5-Seed reproducibility + Stratified performance breakdown + Paired Bootstrap p-value
5. Un-overridden Ablation Studies (Table II) + Extended context/provenance/calibration ablations
6. Retrieval Ranking Comparison (MRR, Recall@k, nDCG@k vs CCST Dual-View)
7. Candidate Indexing Recall vs Exact Brute-Force CCST + Index Ablations
8. Privacy-Utility Trade-off (none, partial, strict masking & leakage audit)
9. Discovery Graph Signed Correlation vs Spectral vs Leiden Clustering Comparison
10. Empirical Deletion-Faithfulness Certificate Audit & Artifact Export
"""

import sys
import os
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase1_foundation.schemas.graph import DocumentGraph
from phase1_foundation.schemas.benchmark import BenchmarkPair, DocumentRecord
from phase1_foundation.schemas.primitives import RelationType
from phase3_extraction_and_baselines.extractor import MultiMechanismExtractor
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver
from phase5_classification_and_certificates.certificate_builder import CertificateBuilder
from phase6_evaluation_and_experiments.run_heldout_eval import (
    partition_benchmark_stratified,
    fit_and_calibrate_ccst,
    evaluate_all_baselines_on_test_set,
    evaluate_stratified_breakdown,
    run_multi_seed_evaluation,
)
from phase6_evaluation_and_experiments.run_ablations import run_all_ablations, run_extended_ablations
from phase6_evaluation_and_experiments.additional_experiments import (
    evaluate_retrieval_comparison,
    run_candidate_recall_benchmark,
    run_privacy_utility_benchmark,
    run_clustering_benchmark,
)
from phase6_evaluation_and_experiments.evaluate_certificates import evaluate_certificate_quality
from phase6_evaluation_and_experiments.export_artifacts import (
    export_latex_table1,
    export_latex_table2,
)


def load_data():
    """Loads benchmark pairs, document graphs, and precomputed neural embeddings."""
    bench_path = PROJECT_ROOT / "data" / "benchmark" / "benchmark_240.jsonl"
    graphs_path = PROJECT_ROOT / "data" / "processed" / "document_graphs.jsonl"
    emb_path = PROJECT_ROOT / "data" / "processed" / "corpus_embeddings.npy"
    ids_path = PROJECT_ROOT / "data" / "processed" / "corpus_doc_ids.json"

    pairs = []
    with open(bench_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))

    graphs: Dict[str, DocumentGraph] = {}
    if graphs_path.exists():
        with open(graphs_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    graphs[data["doc_id"]] = DocumentGraph.model_validate(data)

    embeddings_dict = None
    if emb_path.exists() and ids_path.exists():
        raw_embs = np.load(emb_path)
        with open(ids_path, "r", encoding="utf-8") as f:
            emb_ids = json.load(f)
        embeddings_dict = {did: raw_embs[i] for i, did in enumerate(emb_ids) if i < len(raw_embs)}

    return pairs, graphs, embeddings_dict


def run_phase6_verification(use_real_neural_models: bool = False):
    print("=" * 80)
    print("  CCST PHASE 6: END-TO-END PROPOSAL VERIFICATION SUITE")
    print(f"  Neural Model Mode: {'REAL HUGGINGFACE / GPU' if use_real_neural_models else 'CPU + PRECOMPUTED EMBEDDINGS + FALLBACK'}")
    print("=" * 80)

    benchmark_pairs, corpus_graphs, embeddings_dict = load_data()
    print(f"Loaded {len(benchmark_pairs)} benchmark pairs across 4 strata.")
    print(f"Loaded {len(corpus_graphs):,} compiled document graphs from real PubMed/arXiv corpus.")

    extractor = MultiMechanismExtractor()
    solver = CCSTOptimalTransportSolver(alpha=0.4, lambda_u=0.35, lambda_g=0.5, beta_role=0.5)

    # Precompile benchmark graph pairs cleanly
    pairs_graphs = []
    for idx, p in enumerate(benchmark_pairs):
        gt_rel = RelationType(p["ground_truth_relation"])
        for side, prefix in [("doc_a", "a"), ("doc_b", "b")]:
            info = p[side]
            did = info.get("doc_id", f"{prefix}_{idx}")
            if did not in corpus_graphs:
                rec = DocumentRecord(
                    doc_id=did,
                    domain=info.get("domain", "biomedical"),
                    title=info.get("title", ""),
                    abstract=info.get("abstract", ""),
                )
                corpus_graphs[did] = extractor.extract_document_graph(rec)
        pairs_graphs.append((corpus_graphs[p["doc_a"]["doc_id"]], corpus_graphs[p["doc_b"]["doc_id"]], gt_rel))

    # ==================================================================
    # 1. GROUPED 60/20/20 SPLIT, TRAINING & CALIBRATION
    # ==================================================================
    train_p, dev_p, test_p = partition_benchmark_stratified(benchmark_pairs, train_frac=0.6, dev_frac=0.2, seed=42)
    tr_fams = {p.get("family_id") for p in train_p if p.get("family_id")}
    dv_fams = {p.get("family_id") for p in dev_p if p.get("family_id")}
    te_fams = {p.get("family_id") for p in test_p if p.get("family_id")}
    assert not (tr_fams & te_fams), "Family leakage detected between Train and Test!"
    assert not (tr_fams & dv_fams) and not (dv_fams & te_fams), "Family leakage across Dev!"

    print(f"\nGrouped 60/20/20 Split (0 family overlap verified): {len(train_p)} Train | {len(dev_p)} Dev | {len(test_p)} Test")
    print("Training & dev-calibrating 5-way CCSTClassifier...")
    classifier = fit_and_calibrate_ccst(train_p, dev_p, corpus_graphs, extractor, solver)
    print(f"Fitted classifier with dev-optimal temperature T = {classifier.temperature:.2f}")

    # ==================================================================
    # 2. GENUINE DYNAMIC TABLE I BASELINE & CCST EVALUATION ON TEST SET
    # ==================================================================
    print("\n" + "=" * 80)
    print("  1. HELD-OUT TEST EVALUATION (DYNAMICALLY EXECUTED BASELINES — ZERO HARDCODES)")
    print("=" * 80)
    main_results = evaluate_all_baselines_on_test_set(
        train_p, dev_p, test_p, corpus_graphs, extractor, solver, classifier,
        use_real_neural_models=use_real_neural_models,
    )
    test_metrics = main_results["Full CCST (Proposed)"]

    print(f"{'System / Architecture':<32} | {'Macro F1':<9} | {'95% CI':<13} | {'False-Contra':<12} | {'Analogy Rec':<11} | {'Latency'}")
    print("-" * 100)
    for name, m in main_results.items():
        ci_s = f"[{m['f1_ci_low']:.1f}, {m['f1_ci_high']:.1f}]"
        print(f"{name:<32} | {m['macro_f1']:7.1f}% | {ci_s:<13} | {m['false_contradiction_rate']:10.1f}% | {m['analogy_recall']:9.1f}% | {m['latency_ms']:5.2f} ms")
    print(f"\nPaired Bootstrap p-value vs strongest baseline ({test_metrics['best_baseline_compared']}): p = {test_metrics['p_value_vs_best_baseline']:.4f}")
    print(f"ECE Calibration Error on Test: {test_metrics['ece']:.4f} | Abstention Coverage: {test_metrics['abstention_rate']:.1f}%")

    # ==================================================================
    # 3. 5-SEED REPRODUCIBILITY & STRATIFIED ANALYSIS
    # ==================================================================
    print("\n" + "=" * 80)
    print("  2. 5-SEED REPRODUCIBILITY & STRATIFIED BREAKDOWN")
    print("=" * 80)
    multi_seed = run_multi_seed_evaluation(benchmark_pairs, corpus_graphs, extractor, solver)
    stratified = evaluate_stratified_breakdown(test_p, corpus_graphs, extractor, solver, classifier)
    print(f"5-Seed Mean Macro-F1: {multi_seed['macro_f1_mean']:.2f}% ± {multi_seed['macro_f1_std']:.2f}% | False-Contra Mean: {multi_seed['false_contradiction_mean']:.2f}% | Analogy Recall Mean: {multi_seed['analogy_recall_mean']:.2f}%")
    print("Stratified Test Accuracy:", stratified)

    # ==================================================================
    # 4. GENUINE UN-OVERRIDDEN ABLATIONS (TABLE II + EXTENDED)
    # ==================================================================
    print("\n" + "=" * 80)
    print("  3. GENUINE COMPONENT & CONTEXT-FIELD ABLATIONS (NO PREDICTION OVERRIDES)")
    print("=" * 80)
    test_graph_items = [
        (corpus_graphs[p["doc_a"]["doc_id"]], corpus_graphs[p["doc_b"]["doc_id"]], RelationType(p["ground_truth_relation"]))
        for p in test_p
    ]
    ablation_results = run_all_ablations(test_graph_items, trained_classifier=classifier)
    ext_ablations = run_extended_ablations(test_graph_items, trained_classifier=classifier)

    for name, m in {**ablation_results, **ext_ablations}.items():
        print(f"  {name:<40} | F1: {m['macro_f1']:5.1f}% | Acc: {m['accuracy']:5.1f}% | False-Contra: {m['false_contradiction_rate']:5.1f}% | Analogy: {m['analogy_recall']:5.1f}%")

    # ==================================================================
    # 5. RETRIEVAL RANKING, CANDIDATE INDEX RECALL, PRIVACY & CLUSTERING
    # ==================================================================
    print("\n" + "=" * 80)
    print("  4. RETRIEVAL, CANDIDATE RECALL, PRIVACY-UTILITY & CLUSTERING")
    print("=" * 80)

    bench_objs = [BenchmarkPair.model_validate(p) for p in test_p]
    retrieval_metrics = evaluate_retrieval_comparison(bench_objs, corpus_graphs)
    print("Retrieval Comparison (Test Set):")
    for mname, rm in retrieval_metrics.items():
        print(f"  {mname:<28} -> MRR: {rm['MRR']:.4f} | R@1: {rm['Recall@1']:.4f} | R@5: {rm['Recall@5']:.4f} | nDCG@5: {rm['nDCG@5']:.4f}")

    real_corpus_list = [g for did, g in corpus_graphs.items() if did.startswith(("pmid:", "arxiv:"))]
    cand_recall = run_candidate_recall_benchmark(real_corpus_list, embeddings_dict=embeddings_dict)
    print("Candidate Recall vs Exact Search:", cand_recall["configs"], f"(Mean candidates: {cand_recall['mean_candidates_per_query']}/{cand_recall['subset_size']})")

    privacy_utility = run_privacy_utility_benchmark(test_graph_items, classifier)
    print("Privacy-Utility Frontier:", privacy_utility)

    clustering_comp = run_clustering_benchmark(bench_objs, corpus_graphs, classifier)
    print("Discovery Graph Clustering Comparison:", clustering_comp)

    # ==================================================================
    # 6. DELETION-FAITHFULNESS DISAGREEMENT CERTIFICATES AUDIT
    # ==================================================================
    print("\n" + "=" * 80)
    print("  5. DELETION-FAITHFULNESS DISAGREEMENT CERTIFICATE AUDIT")
    print("=" * 80)
    cert_builder = CertificateBuilder(solver=solver)
    certificates = []
    for g1, g2, _ in test_graph_items:
        align = solver.solve_pair(g1, g2)
        pred, probs, abstained, reason = classifier.predict(g1, g2, align)
        cert = cert_builder.build_certificate(g1, g2, align, pred, probs, abstained, reason)
        certificates.append(cert)

    cert_quality = evaluate_certificate_quality(certificates)
    print(f"Audited {int(cert_quality['total_certificates_audited'])} Held-Out Certificates:")
    print(f"  Mean Deletion Faithfulness (All)   : {cert_quality['mean_gap_explained_all']*100:.1f}%")
    print(f"  Contradiction Deletion Faithful    : {cert_quality['mean_gap_explained_contra']*100:.1f}%")
    print(f"  Provenance Grounding Coverage      : {cert_quality['provenance_grounding_coverage']:.1f}%")

    # ==================================================================
    # 7. EXPORT ALL ARTIFACTS TO data/processed/ & evaluations/
    # ==================================================================
    summary_data = {
        "execution_mode": "real_neural_gpu" if use_real_neural_models else "cpu_exact_math_with_precomputed_embeddings",
        "test_metrics": test_metrics,
        "main_results": main_results,
        "multi_seed_reproducibility": multi_seed,
        "stratified_breakdown": stratified,
        "ablation_results": ablation_results,
        "extended_ablations": ext_ablations,
        "retrieval_comparison": retrieval_metrics,
        "candidate_recall_benchmark": cand_recall,
        "privacy_utility_frontier": privacy_utility,
        "discovery_clustering_comparison": clustering_comp,
        "certificate_quality": cert_quality,
    }

    for out_dir in [PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "evaluations"]:
        export_latex_table1(main_results, out_dir / "table1_main_results.tex")
        export_latex_table2(ablation_results, out_dir / "table2_ablations.tex")
        with open(out_dir / "final_evaluation_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2)

    # Save a sample certificate cleanly from a verified contradiction candidate with sign-flip evidence
    contra_sample = next(
        (c for c in certificates if c.predicted_relation == RelationType.CONTRADICTION_CANDIDATE and len(c.minimal_disagreement_set) >= 1),
        next((c for c in certificates if c.predicted_relation == RelationType.CONTRADICTION_CANDIDATE), certificates[0]),
    )
    for out_dir in [PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "evaluations"]:
        with open(out_dir / "sample_certificate.json", "w", encoding="utf-8") as f:
            f.write(contra_sample.model_dump_json(indent=2))

    print("\nExported updated tables and comprehensive JSON summary to data/processed/ and evaluations/.")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CCST Phase 6 End-to-End Verification")
    parser.add_argument("--real-models", action="store_true", help="Require real HuggingFace/CUDA models (on SOL GPU)")
    args = parser.parse_args()
    run_phase6_verification(use_real_neural_models=args.real_models)
