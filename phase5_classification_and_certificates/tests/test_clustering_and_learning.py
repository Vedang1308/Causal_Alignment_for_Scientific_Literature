"""
Unit tests for newly added Phase 5 capabilities:
- CCSTClassifier.fit() + calibrate_temperature()
- CertificateBuilder genuine empirical deletion faithfulness
- DiscoveryGraphAnalyzer clustering methods & metrics
"""

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase1_foundation.schemas.primitives import RelationType, NodeRole, Polarity
from phase1_foundation.schemas.graph import DocumentGraph, GraphNode, GraphEdge
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver
from phase5_classification_and_certificates.classifier import CCSTClassifier
from phase5_classification_and_certificates.certificate_builder import CertificateBuilder
from phase5_classification_and_certificates.discovery_graph import (
    DiscoveryGraphAnalyzer,
    compute_cluster_purity,
    compute_adjusted_rand_index,
)
from phase5_classification_and_certificates.tests.test_phase5 import _create_sample_graphs


def test_classifier_fit_and_temperature_calibration():
    g_a, g_b, g_c, g_d = _create_sample_graphs()
    solver = CCSTOptimalTransportSolver()

    al_aa = solver.solve_pair(g_a, g_a)
    al_ab = solver.solve_pair(g_a, g_b)
    al_ac = solver.solve_pair(g_a, g_c)
    al_ad = solver.solve_pair(g_a, g_d)

    train_items = [
        (g_a, g_a, al_aa, RelationType.AGREEMENT),
        (g_a, g_b, al_ab, RelationType.CONTRADICTION_CANDIDATE),
        (g_a, g_c, al_ac, RelationType.CONTEXTUAL_HETEROGENEITY),
        (g_a, g_d, al_ad, RelationType.CROSS_DOMAIN_ANALOGY),
    ]

    clf = CCSTClassifier().fit(train_items, epochs=200)
    temp = clf.calibrate_temperature(train_items)
    assert temp in [0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]

    pred_ab, _, _, _ = clf.predict(g_a, g_b, al_ab)
    pred_ac, _, _, _ = clf.predict(g_a, g_c, al_ac)
    assert pred_ab == RelationType.CONTRADICTION_CANDIDATE
    assert pred_ac == RelationType.CONTEXTUAL_HETEROGENEITY


def test_empirical_deletion_faithfulness_and_clustering():
    g_a, g_b, g_c, g_d = _create_sample_graphs()
    solver = CCSTOptimalTransportSolver()
    clf = CCSTClassifier()
    builder = CertificateBuilder(solver=solver)

    al_ab = solver.solve_pair(g_a, g_b)
    pred, probs, abst, reason = clf.predict(g_a, g_b, al_ab)
    cert = builder.build_certificate(g_a, g_b, al_ab, pred, probs, abst, reason)
    assert cert.gap_explained_fraction > 0.7

    # Construct 4 graphs from 2 clean clusters
    g1 = DocumentGraph(
        doc_id="C1_A", title="Statin lowers LDL", abstract="Statin lowers LDL cholesterol.",
        domain="biomedical",
        nodes=[
            GraphNode(id="n1", role=NodeRole.INTERVENTION, label="statin", mass=1.0),
            GraphNode(id="n2", role=NodeRole.OUTCOME, label="ldl cholesterol", mass=1.0),
        ],
        edges=[GraphEdge(source="n1", target="n2", sign=Polarity.NEGATIVE)],
    )
    g2 = g1.model_copy(deep=True)
    g2.doc_id = "C1_B"

    analyzer = DiscoveryGraphAnalyzer(solver=solver, classifier=clf)
    metrics = analyzer.evaluate_clustering_methods(
        [g1, g2, g_b, g_d],
        ground_truth_families=["F1", "F1", "F2", "F3"],
    )
    assert set(metrics.keys()) == {
        "Signed Correlation Clustering (CCST)",
        "Ordinary Spectral Clustering",
        "Leiden-Style Modularity",
    }
    assert compute_cluster_purity(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])) == 1.0
    assert abs(compute_adjusted_rand_index(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])) - 1.0) < 1e-6
