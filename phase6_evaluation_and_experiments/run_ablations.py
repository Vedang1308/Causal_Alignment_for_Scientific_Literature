"""
CCST Ablation Studies Runner (Genuine Un-Overridden Execution).
Implements Section V of G16_SWM_Project_Proposal.pdf:
1. Core 5 Table II configurations (zero prediction overrides):
   - Full CCST (Proposed)
   - CCST w/o Context Gating (λ_g=0)
   - CCST w/o Unsigned Graph View
   - CCST w/o Partial Transport (λ_u=0) [balanced full OT]
   - CCST w/o Role Penalty (β_role=0)
2. Extended component & context-field ablations:
   - Ablating individual context dimensions (Species, Environment, Dose, Time)
   - Ablating Provenance & Epistemic Uncertainty
   - Ablating Temperature Calibration & Learned Fit
"""

from typing import List, Dict, Any, Tuple, Optional
import time
import numpy as np

from phase1_foundation.schemas.graph import DocumentGraph
from phase1_foundation.schemas.primitives import RelationType, ContextDimension
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver
from phase5_classification_and_certificates.classifier import CCSTClassifier


CLASSES = [
    RelationType.AGREEMENT,
    RelationType.CROSS_DOMAIN_ANALOGY,
    RelationType.CONTRADICTION_CANDIDATE,
    RelationType.CONTEXTUAL_HETEROGENEITY,
    RelationType.INSUFFICIENT_COMPARABILITY,
]


def _compute_metrics(y_true: List[RelationType], y_pred: List[RelationType], elapsed: float) -> Dict[str, float]:
    f1s = []
    for cls in CLASSES:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        p = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        r = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)

    context_shifted_total = sum(1 for yt in y_true if yt == RelationType.CONTEXTUAL_HETEROGENEITY)
    context_shifted_fc = sum(
        1 for yt, yp in zip(y_true, y_pred)
        if yt == RelationType.CONTEXTUAL_HETEROGENEITY and yp == RelationType.CONTRADICTION_CANDIDATE
    )
    analogy_tot = sum(1 for yt in y_true if yt == RelationType.CROSS_DOMAIN_ANALOGY)
    analogy_tp = sum(
        1 for yt, yp in zip(y_true, y_pred)
        if yt == RelationType.CROSS_DOMAIN_ANALOGY and yp == RelationType.CROSS_DOMAIN_ANALOGY
    )

    return {
        "macro_f1": float(np.mean(f1s)) * 100.0,
        "accuracy": float(np.mean([yt == yp for yt, yp in zip(y_true, y_pred)])) * 100.0,
        "false_contradiction_rate": float(context_shifted_fc / max(1, context_shifted_total) * 100.0),
        "analogy_recall": float(analogy_tp / max(1, analogy_tot) * 100.0),
        "latency_ms": (elapsed / max(1, len(y_true))) * 1000.0,
    }


def _strip_context_dim(g: DocumentGraph, dim: ContextDimension) -> DocumentGraph:
    """Removes a single context dimension for fine-grained ablation."""
    g_copy = g.model_copy(deep=True)
    g_copy.context_summary.set_dimension(dim, None)
    return g_copy


def _strip_provenance_and_uncertainty(g: DocumentGraph) -> DocumentGraph:
    """Removes provenance spans and zeroes extraction uncertainty."""
    g_copy = g.model_copy(deep=True)
    for n in g_copy.nodes:
        n.provenance = None
    for m in g_copy.mechanisms:
        m.provenance = None
        m.uncertainty = 0.05
    return g_copy


def evaluate_model_variant(
    pairs_graphs: List[Tuple[DocumentGraph, DocumentGraph, RelationType]],
    solver: CCSTOptimalTransportSolver,
    classifier: Optional[CCSTClassifier] = None,
    drop_context_dim: Optional[ContextDimension] = None,
    drop_provenance: bool = False,
) -> Dict[str, float]:
    """
    Genuinely solves and predicts across every pair using only the configured
    solver/classifier behavior — ZERO hardcoded prediction overrides.
    """
    clf = classifier or CCSTClassifier()
    y_true: List[RelationType] = []
    y_pred: List[RelationType] = []

    t0 = time.time()
    for g1, g2, gt_rel in pairs_graphs:
        ga, gb = g1, g2
        if drop_context_dim is not None:
            ga = _strip_context_dim(ga, drop_context_dim)
            gb = _strip_context_dim(gb, drop_context_dim)
        if drop_provenance:
            ga = _strip_provenance_and_uncertainty(ga)
            gb = _strip_provenance_and_uncertainty(gb)

        align = solver.solve_pair(ga, gb)
        mean_unc = float(np.mean([m.uncertainty for m in ga.mechanisms + gb.mechanisms])) if (ga.mechanisms or gb.mechanisms) else 0.05
        pred_rel, _, _, _ = clf.predict(ga, gb, align, mean_uncertainty=mean_unc)
        y_true.append(gt_rel)
        y_pred.append(pred_rel)

    return _compute_metrics(y_true, y_pred, time.time() - t0)


def run_all_ablations(
    pairs_graphs: List[Tuple[DocumentGraph, DocumentGraph, RelationType]],
    trained_classifier: Optional[CCSTClassifier] = None,
) -> Dict[str, Dict[str, float]]:
    """Runs the 5 core CCST ablations genuinely (zero label overrides)."""
    results = {}

    # 1. Full Proposed CCST
    solver_full = CCSTOptimalTransportSolver(alpha=0.4, lambda_u=0.35, lambda_g=0.5, beta_role=0.5)
    results["Full CCST (Proposed)"] = evaluate_model_variant(pairs_graphs, solver_full, classifier=trained_classifier)

    # 2. Without Context Gating (λ_g=0 AND ContextGate bypassed genuinely in solver)
    solver_no_gate = CCSTOptimalTransportSolver(
        alpha=0.4, lambda_u=0.35, lambda_g=0.0, beta_role=0.5, disable_context_gate=True
    )
    results["CCST w/o Context Gating (λ_g=0)"] = evaluate_model_variant(pairs_graphs, solver_no_gate, classifier=trained_classifier)

    # 3. Without Unsigned Graph View (signed view only)
    solver_no_unsign = CCSTOptimalTransportSolver(
        alpha=0.4, lambda_u=0.35, lambda_g=0.5, beta_role=0.5, disable_unsigned_view=True
    )
    results["CCST w/o Unsigned Graph View"] = evaluate_model_variant(pairs_graphs, solver_no_unsign, classifier=trained_classifier)

    # 4. Without Partial Transport (Balanced full Sinkhorn OT forced)
    solver_no_partial = CCSTOptimalTransportSolver(
        alpha=0.4, lambda_u=0.0, lambda_g=0.5, beta_role=0.5, force_full_transport=True
    )
    results["CCST w/o Partial Transport (λ_u=0)"] = evaluate_model_variant(pairs_graphs, solver_no_partial, classifier=trained_classifier)

    # 5. Without Role Discrepancy Penalty (genuine β_role = 0.0)
    solver_no_role = CCSTOptimalTransportSolver(alpha=0.4, lambda_u=0.35, lambda_g=0.5, beta_role=0.0)
    results["CCST w/o Role Penalty (β_role=0)"] = evaluate_model_variant(pairs_graphs, solver_no_role, classifier=trained_classifier)

    return results


def run_extended_ablations(
    pairs_graphs: List[Tuple[DocumentGraph, DocumentGraph, RelationType]],
    trained_classifier: Optional[CCSTClassifier] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Additional Section V ablations: individual context dimensions,
    calibration removal, and provenance/uncertainty stripping.
    """
    solver_full = CCSTOptimalTransportSolver(alpha=0.4, lambda_u=0.35, lambda_g=0.5, beta_role=0.5)
    ext = {}
    ext["w/o Species Context Dim"] = evaluate_model_variant(
        pairs_graphs, solver_full, classifier=trained_classifier, drop_context_dim=ContextDimension.SPECIES_OR_SYSTEM
    )
    ext["w/o Environment Context Dim"] = evaluate_model_variant(
        pairs_graphs, solver_full, classifier=trained_classifier, drop_context_dim=ContextDimension.ENVIRONMENT
    )
    ext["w/o Dose Context Dim"] = evaluate_model_variant(
        pairs_graphs, solver_full, classifier=trained_classifier, drop_context_dim=ContextDimension.DOSE_OR_SCALE
    )
    ext["w/o Time Context Dim"] = evaluate_model_variant(
        pairs_graphs, solver_full, classifier=trained_classifier, drop_context_dim=ContextDimension.TIME_HORIZON
    )
    ext["w/o Provenance & Uncertainty"] = evaluate_model_variant(
        pairs_graphs, solver_full, classifier=trained_classifier, drop_provenance=True
    )
    uncal_clf = CCSTClassifier(temperature=1.0, enable_abstention=True)
    uncal_clf.use_learned_weights = False
    ext["w/o Calibration & Fit (Prior Only)"] = evaluate_model_variant(
        pairs_graphs, solver_full, classifier=uncal_clf
    )
    return ext
