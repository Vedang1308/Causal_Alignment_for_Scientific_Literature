#!/usr/bin/env python3
"""
run_supplemental_metrics.py - Generates the remaining Section V empirical measurements:
1. Cross-Domain Analogy Retrieval Comparison (Stratum 2 disjoint-domain queries)
2. Corpus-Scale Runtime, Peak Memory & Complexity Scaling (N = 100..2054)
3. Granular Extraction, Sign-Flip Localization & Certificate Minimality/IoU Metrics
4. Complete 7-Config Candidate Index Ablation & Extra Clustering Baselines (K-Means + Text-Affinity)

Preserves GPU-backed evaluations/final_evaluation_summary.json untouched and writes
verified supplemental outputs to evaluations/supplemental_metrics.json and data/processed/supplemental_metrics.json.
"""

import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase1_foundation.schemas.graph import DocumentGraph
from phase1_foundation.schemas.benchmark import BenchmarkPair
from phase3_extraction_and_baselines.extractor import MultiMechanismExtractor
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver
from phase5_classification_and_certificates.discovery_graph import DiscoveryGraphAnalyzer
from phase6_evaluation_and_experiments.run_heldout_eval import (
    partition_benchmark_stratified,
    fit_and_calibrate_ccst,
)
from phase6_evaluation_and_experiments.additional_experiments import (
    evaluate_cross_domain_retrieval,
    run_scaling_and_memory_benchmark,
    run_candidate_recall_benchmark,
    evaluate_component_localization_metrics,
)


def main():
    print("=" * 80)
    print("  CCST SUPPLEMENTAL PROPOSAL METRICS (CROSS-DOMAIN, SCALING, LOCALIZATION)")
    print("=" * 80)

    bench_path = PROJECT_ROOT / "data" / "benchmark" / "benchmark_240.jsonl"
    graphs_path = PROJECT_ROOT / "data" / "processed" / "document_graphs.jsonl"
    emb_path = PROJECT_ROOT / "data" / "processed" / "corpus_embeddings.npy"
    ids_path = PROJECT_ROOT / "data" / "processed" / "corpus_doc_ids.json"

    raw_bench = [json.loads(line) for line in open(bench_path, "r", encoding="utf-8") if line.strip()]
    bench_objs = [BenchmarkPair.model_validate(p) for p in raw_bench]

    corpus_graphs = {}
    with open(graphs_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                corpus_graphs[data["doc_id"]] = DocumentGraph.model_validate(data)

    embeddings_dict = None
    if emb_path.exists() and ids_path.exists():
        raw_embs = np.load(emb_path)
        emb_ids = json.load(open(ids_path, "r", encoding="utf-8"))
        embeddings_dict = {did: raw_embs[i] for i, did in enumerate(emb_ids) if i < len(raw_embs)}

    ordered_graphs = list(corpus_graphs.values())
    extractor = MultiMechanismExtractor()
    solver = CCSTOptimalTransportSolver()
    tr, dv, te = partition_benchmark_stratified(raw_bench, seed=42)
    classifier = fit_and_calibrate_ccst(tr, dv, dict(corpus_graphs), extractor, solver)

    print("\n[1/5] Evaluating Cross-Domain Analogy Retrieval (Stratum 2)...")
    cross_domain_ret = evaluate_cross_domain_retrieval(bench_objs, dict(corpus_graphs))
    for k, m in cross_domain_ret.items():
        print(f"  {k:38s} -> MRR: {m['MRR']:.4f} | R@1: {m['Recall@1']:.4f} | R@5: {m['Recall@5']:.4f} | nDCG@5: {m['nDCG@5']:.4f}")

    print(f"\n[2/5] Evaluating Corpus Scaling & Peak Memory (N = 100..{len(ordered_graphs)})...")
    scaling_rows = run_scaling_and_memory_benchmark(
        ordered_graphs, embeddings_dict=embeddings_dict, subset_sizes=[100, 250, 500, 1000, len(ordered_graphs)], num_queries=10
    )
    for r in scaling_rows:
        print(
            f"  N={r['corpus_size_n']:4d} | Build: {r['index_build_time_s']:.4f}s | "
            f"Query E2E: {r['mean_query_e2e_ms']:.1f}ms | Mean k: {r['mean_candidates_k']:.1f} | "
            f"Avoided: {r['exact_alignments_avoided_pct']:.1f}% | Peak Mem: {r['peak_memory_mb']:.2f} MB"
        )

    print("\n[3/5] Running Complete 7-Config Candidate Index Ablation (N=80, top-10 exact)...")
    cand_7way = run_candidate_recall_benchmark(ordered_graphs, embeddings_dict=embeddings_dict, subset_size=80, num_queries=12, top_k_exact=10)
    print(" ", cand_7way["configs"])

    print("\n[4/5] Measuring Extraction Provenance, Sign-Flip Localization & Certificate Minimality...")
    loc_metrics = evaluate_component_localization_metrics(bench_objs, classifier=classifier)
    print(" ", loc_metrics)

    print("\n[5/5] Comparing All Clustering Methods (+ K-Means & Text-Affinity)...")
    test_objs = [BenchmarkPair.model_validate(p) for p in te[:12]]
    c_docs, c_fams, seen = [], [], set()
    for p in test_objs:
        for d in (p.doc_a, p.doc_b):
            if d.doc_id not in seen:
                seen.add(d.doc_id)
                c_docs.append(corpus_graphs.get(d.doc_id) or extractor.extract_document_graph(d))
                c_fams.append(p.family_id or p.subtype.value)
    analyzer = DiscoveryGraphAnalyzer(classifier=classifier)
    clustering_full = analyzer.evaluate_clustering_methods(c_docs, ground_truth_families=c_fams, include_extra_baselines=True)
    for k, m in clustering_full.items():
        print(f"  {k:36s} -> Frust: {m['signed_frustration_rate']:5.2f}% | ModQ: {m['positive_modularity']:+.4f} | Clusters: {int(m['num_clusters'])}")

    output = {
        "cross_domain_retrieval": cross_domain_ret,
        "corpus_scaling_and_memory": scaling_rows,
        "candidate_index_ablation_7way": cand_7way,
        "component_localization_metrics": loc_metrics,
        "clustering_full_comparison": clustering_full,
    }
    for out_dir in [PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "evaluations"]:
        with open(out_dir / "supplemental_metrics.json", "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
    print("\nSaved supplemental metrics cleanly to data/processed/supplemental_metrics.json and evaluations/supplemental_metrics.json")


if __name__ == "__main__":
    main()
