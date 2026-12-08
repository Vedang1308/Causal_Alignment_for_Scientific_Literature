"""
Unit tests for newly added Phase 3 baselines:
- GraphEditDistanceBaseline
- OrdinaryFGWBaseline
- AlignmentFeatureLogReg
- TransformerNLIBaseline
- BM25 pair_similarity / predict_pair_relation
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase1_foundation.schemas.primitives import (
    NodeRole,
    Polarity,
    RelationType,
)
from phase1_foundation.schemas.graph import DocumentGraph, GraphNode, GraphEdge
from phase1_foundation.schemas.benchmark import (
    BenchmarkPair,
    DocumentRecord,
    StratumType,
    StratumSubtype,
)
from phase3_extraction_and_baselines.classical_baselines import (
    BM25Retriever,
    GraphEditDistanceBaseline,
    OrdinaryFGWBaseline,
    AlignmentFeatureLogReg,
)
from phase3_extraction_and_baselines.modern_baselines import TransformerNLIBaseline


def _make_pair_graphs():
    g1 = DocumentGraph(
        doc_id="G1",
        title="Atorvastatin lowers cholesterol in human adults",
        abstract="Atorvastatin reduces LDL cholesterol in adult clinical cohorts.",
        domain="biomedical",
        nodes=[
            GraphNode(id="p1", role=NodeRole.POPULATION, label="adult patients", mass=1.0),
            GraphNode(id="i1", role=NodeRole.INTERVENTION, label="atorvastatin", mass=1.0),
            GraphNode(id="o1", role=NodeRole.OUTCOME, label="ldl cholesterol", mass=1.0),
        ],
        edges=[
            GraphEdge(source="p1", target="i1", sign=Polarity.NULL),
            GraphEdge(source="i1", target="o1", sign=Polarity.NEGATIVE),
        ],
    )
    g2 = DocumentGraph(
        doc_id="G2",
        title="Atorvastatin raises cholesterol unexpectedly",
        abstract="Atorvastatin elevates LDL cholesterol in adult clinical cohorts.",
        domain="biomedical",
        nodes=[
            GraphNode(id="p2", role=NodeRole.POPULATION, label="adult patients", mass=1.0),
            GraphNode(id="i2", role=NodeRole.INTERVENTION, label="atorvastatin", mass=1.0),
            GraphNode(id="o2", role=NodeRole.OUTCOME, label="ldl cholesterol", mass=1.0),
        ],
        edges=[
            GraphEdge(source="p2", target="i2", sign=Polarity.NULL),
            GraphEdge(source="i2", target="o2", sign=Polarity.POSITIVE),
        ],
    )
    g3 = DocumentGraph(
        doc_id="G3",
        title="Atorvastatin lowers cholesterol again",
        abstract="Atorvastatin decreases serum LDL cholesterol in human patients.",
        domain="biomedical",
        nodes=[
            GraphNode(id="p3", role=NodeRole.POPULATION, label="human patients", mass=1.0),
            GraphNode(id="i3", role=NodeRole.INTERVENTION, label="atorvastatin", mass=1.0),
            GraphNode(id="o3", role=NodeRole.OUTCOME, label="ldl cholesterol", mass=1.0),
        ],
        edges=[
            GraphEdge(source="p3", target="i3", sign=Polarity.NULL),
            GraphEdge(source="i3", target="o3", sign=Polarity.NEGATIVE),
        ],
    )
    return g1, g2, g3


def test_ged_and_ordinary_fgw_baselines():
    g1, g2, g3 = _make_pair_graphs()
    ged = GraphEditDistanceBaseline()
    fgw = OrdinaryFGWBaseline()

    assert ged.predict_pair(g1, g2) == RelationType.CONTRADICTION_CANDIDATE
    assert ged.predict_pair(g1, g3) == RelationType.AGREEMENT

    assert fgw.predict_pair(g1, g2) == RelationType.CONTRADICTION_CANDIDATE
    assert fgw.predict_pair(g1, g3) == RelationType.AGREEMENT


def test_alignment_feature_logreg_fit_and_predict():
    g1, g2, g3 = _make_pair_graphs()
    train = [
        (g1, g3, RelationType.AGREEMENT),
        (g1, g2, RelationType.CONTRADICTION_CANDIDATE),
        (g3, g2, RelationType.CONTRADICTION_CANDIDATE),
        (g3, g1, RelationType.AGREEMENT),
    ]
    clf = AlignmentFeatureLogReg(epochs=150).fit(train)
    assert clf.predict_pair(g1, g3) == RelationType.AGREEMENT
    assert clf.predict_pair(g1, g2) == RelationType.CONTRADICTION_CANDIDATE


def test_bm25_and_transformer_nli_pair_classification():
    d1 = DocumentRecord(
        doc_id="D1",
        title="Drug lowers blood pressure",
        abstract="Compound A reduces arterial blood pressure in adult patients.",
        domain="biomedical",
    )
    d2 = DocumentRecord(
        doc_id="D2",
        title="Drug elevates blood pressure",
        abstract="Compound A increases arterial blood pressure in adult patients.",
        domain="biomedical",
    )
    pair = BenchmarkPair(
        pair_id="P1",
        stratum=StratumType.STRATUM_3_NATURAL,
        subtype=StratumSubtype.NATURAL_CONTRADICTION,
        doc_a=d1,
        doc_b=d2,
        ground_truth_relation=RelationType.CONTRADICTION_CANDIDATE,
    )
    bm25 = BM25Retriever().fit([d1, d2])
    assert bm25.pair_similarity(d1, d2) > 0.2
    assert bm25.predict_pair_relation(pair) == RelationType.CONTRADICTION_CANDIDATE

    nli = TransformerNLIBaseline(allow_offline_fallback=True)
    assert nli.predict_pair(pair) == RelationType.CONTRADICTION_CANDIDATE
