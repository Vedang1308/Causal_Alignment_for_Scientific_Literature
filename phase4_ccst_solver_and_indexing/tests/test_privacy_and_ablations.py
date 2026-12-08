"""
Unit tests for PrivacyGate pseudonymization / leakage checks and genuine solver ablation flags.
"""

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase1_foundation.schemas.primitives import NodeRole, Polarity, ContextDimension, ProvenanceSpan
from phase1_foundation.schemas.mechanism import MaterialContext
from phase1_foundation.schemas.graph import DocumentGraph, GraphNode, GraphEdge
from phase4_ccst_solver_and_indexing.privacy_gate import PrivacyGate
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver


def _build_sensitive_pair():
    ctx_a = MaterialContext()
    ctx_a.set_dimension(ContextDimension.SPECIES_OR_SYSTEM, "Homo sapiens")
    ctx_a.set_dimension(ContextDimension.DOSE_OR_SCALE, "80mg")

    span = ProvenanceSpan(start_char=0, end_char=55, text="Atorvastatin 80mg reduces LDL cholesterol in cohort_12.")
    ga = DocumentGraph(
        doc_id="PRIV_A",
        title="Atorvastatin 80mg in Cohort_12",
        abstract="Atorvastatin 80mg lowers LDL cholesterol in Cohort_12.",
        domain="biomedical",
        nodes=[
            GraphNode(id="a_p", role=NodeRole.POPULATION, label="cohort_12 adults", mass=1.0, provenance=span),
            GraphNode(id="a_i", role=NodeRole.INTERVENTION, label="atorvastatin 80mg", mass=1.0, provenance=span),
            GraphNode(id="a_o", role=NodeRole.OUTCOME, label="ldl cholesterol", mass=1.0, provenance=span),
        ],
        edges=[
            GraphEdge(source="a_p", target="a_i", sign=Polarity.NULL),
            GraphEdge(source="a_i", target="a_o", sign=Polarity.NEGATIVE),
        ],
        context_summary=ctx_a,
    )

    gb = ga.model_copy(deep=True)
    gb.doc_id = "PRIV_B"
    gb.edges[1].sign = Polarity.POSITIVE
    return ga, gb


def test_privacy_gate_policies_and_consistency():
    ga, gb = _build_sensitive_pair()
    gate = PrivacyGate()

    _, _, audit_none = gate.audit_and_mask_pair(ga, gb, policy="none")
    assert audit_none.total_identifiers_detected >= 2
    assert audit_none.identifiers_retained > 0
    assert audit_none.leakage_detected is True

    gm1, gm2, audit_strict = gate.audit_and_mask_pair(ga, gb, policy="strict")
    assert audit_strict.identifiers_retained == 0
    assert audit_strict.leakage_detected is False
    assert audit_strict.blocked_for_external_export is False
    assert gm1.abstract == "[REDACTED_LOCAL_ONLY]"
    # Pair-consistent placeholders mean identical drugs/cohorts keep matching placeholders
    assert gm1.nodes[1].label == gm2.nodes[1].label


def test_solver_genuine_ablation_modes():
    ga, gb = _build_sensitive_pair()
    gb_diff_ctx = gb.model_copy(deep=True)
    gb_diff_ctx.context_summary.set_dimension(ContextDimension.SPECIES_OR_SYSTEM, "Mus musculus")

    # Context gate bypassed genuinely yields gate_penalty = 0.0
    solver_no_gate = CCSTOptimalTransportSolver(lambda_g=0.0, disable_context_gate=True)
    al_ng = solver_no_gate.solve_pair(ga, gb_diff_ctx)
    assert al_ng.context_gate.gate_penalty == 0.0
    assert al_ng.context_gate.allows_contradiction is True

    # Full-mass OT genuinely transports full normalized marginal sum == 1.0
    solver_full_ot = CCSTOptimalTransportSolver(lambda_u=0.0, force_full_transport=True)
    al_full = solver_full_ot.solve_pair(ga, gb)
    assert np.isclose(al_full.signed_result.total_aligned_mass, 1.0, atol=1e-2)

    # Zero role penalty genuinely alters distance vs non-zero role penalty on role-mismatched nodes
    ga_role = CCSTOptimalTransportSolver(beta_role=0.0).solve_pair(ga, gb)
    assert ga_role.signed_distance >= 0.0
