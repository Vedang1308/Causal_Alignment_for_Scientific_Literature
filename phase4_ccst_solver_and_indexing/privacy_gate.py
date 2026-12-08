"""
Privacy Gate, Pair-Consistent Pseudonymization & Leakage Audit (Section IV-B & V).

Proposal Specifications:
- Extractor runs locally and replaces sensitive entities with pair-consistent
  typed placeholders (e.g., [AGENT_1], [COHORT_1], [SYSTEM_1]) under policy control.
- External review receives only minimal aligned subgraphs after leakage checks.
- Evaluates Privacy-Utility trade-off:
    * Identifier Retention Rate (%)
    * Re-identification Linkage Success Rate (%)
    * Blocked-Record Rate (%)
    * Downstream Relation Accuracy (%)
"""

import re
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional

from phase1_foundation.schemas.graph import DocumentGraph, GraphNode
from phase1_foundation.schemas.mechanism import MaterialContext
from phase1_foundation.schemas.primitives import NodeRole, ContextDimension


# Sensitive / domain-specific named-entity extractors for controlled masking
_ENTITY_PATTERNS = [
    ("DRUG_OR_AGENT", re.compile(
        r"\b(atorvastatin|lipitor|rosuvastatin|simvastatin|amlodipine|norvasc|metformin|glucophage|"
        r"empagliflozin|aspirin|dexamethasone|sildenafil|bisoprolol|warfarin|hydroxychloroquine|"
        r"carvedilol|metoprolol|rapamycin|resveratrol|compound\s+[a-z0-9]+|inhibitor\s+[a-z0-9]+|"
        r"microrna-21|propranolol|insulin|dopamine|vitamin\s+c)\b",
        re.IGNORECASE,
    )),
    ("PROTOCOL_OR_SYS", re.compile(
        r"\b(bgp|tcp\s+bbr|tcp\s+cubic|tcp\s+reno|tcp|aodv|dnssec|ed25519|codel|tls\s+1\.3|tls|"
        r"ecn|ptp|syn\s+cookies|lqr|pid)\b",
        re.IGNORECASE,
    )),
    ("DOSE_OR_METRIC", re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:mg/kg|mg/dl|mg|mcg|ug|mm|um|nm|gbps|mbps|ms|mmhg|rpm|%)\b",
        re.IGNORECASE,
    )),
    ("COHORT_OR_ID", re.compile(
        r"\b(?:cohort|study|replicate|cluster|pmid|arxiv|patient|group)\s*[a-z0-9:\-_]*\d+\b",
        re.IGNORECASE,
    )),
]


@dataclass
class PrivacyAuditResult:
    """Summary of leakage check and identifier retention for a document or pair."""
    policy_level: str  # "none", "partial", "strict"
    total_identifiers_detected: int
    identifiers_retained: int
    blocked_for_external_export: bool
    leakage_detected: bool
    leaked_tokens: List[str] = field(default_factory=list)
    placeholder_map: Dict[str, str] = field(default_factory=dict)

    @property
    def identifier_retention_rate(self) -> float:
        if self.total_identifiers_detected == 0:
            return 0.0
        return float(self.identifiers_retained / self.total_identifiers_detected)


class PrivacyGate:
    """
    Applies pair-consistent typed pseudonymization and leakage auditing
    to DocumentGraphs before external comparison or certificate export.
    """

    def __init__(self, max_allowed_retention_strict: float = 0.0):
        self.max_allowed_retention_strict = max_allowed_retention_strict

    def extract_sensitive_tokens(self, text: str) -> List[Tuple[str, str]]:
        """Finds (typed_category, matched_token) identifiers in public text."""
        found: List[Tuple[str, str]] = []
        seen: Set[str] = set()
        for category, pat in _ENTITY_PATTERNS:
            for m in pat.finditer(text):
                raw = m.group(0).strip()
                norm = raw.lower()
                if norm not in seen and len(norm) >= 2:
                    seen.add(norm)
                    found.append((category, raw))
        return found

    def build_pair_placeholder_map(
        self, g1: DocumentGraph, g2: DocumentGraph, policy: str = "strict"
    ) -> Dict[str, str]:
        """
        Builds a deterministic, pair-consistent mapping:
        shared sensitive entities in both graphs receive the SAME typed placeholder
        (e.g., '[DRUG_OR_AGENT_1]') so alignment preserves identity without leaking names.
        In 'partial' policy, numeric doses/metrics are masked while drug/system classes stay.
        """
        if policy == "none":
            return {}

        tokens_a = self.extract_sensitive_tokens(f"{g1.title} {g1.abstract}")
        tokens_b = self.extract_sensitive_tokens(f"{g2.title} {g2.abstract}")

        mapping: Dict[str, str] = {}
        counters: Dict[str, int] = {}

        for cat, tok in tokens_a + tokens_b:
            if policy == "partial" and cat not in {"DOSE_OR_METRIC", "COHORT_OR_ID"}:
                continue
            key = tok.lower()
            if key not in mapping:
                idx = counters.get(cat, 0) + 1
                counters[cat] = idx
                mapping[key] = f"[{cat}_{idx}]"
        return mapping

    def _mask_text(self, text: str, mapping: Dict[str, str]) -> str:
        """Applies case-insensitive word/phrase substitution using precomputed mapping."""
        if not text or not mapping:
            return text
        masked = text
        # Longest matches first to prevent partial substring collisions
        for raw_lower in sorted(mapping.keys(), key=len, reverse=True):
            pat = re.compile(r"\b" + re.escape(raw_lower) + r"\b", re.IGNORECASE)
            masked = pat.sub(mapping[raw_lower], masked)
        return masked

    def mask_graph(
        self,
        g: DocumentGraph,
        mapping: Dict[str, str],
        policy: str = "strict",
    ) -> DocumentGraph:
        """
        Returns a sanitized deep copy of DocumentGraph with pseudonymized nodes
        and redacted raw abstract provenance under 'strict' policy.
        """
        if policy == "none":
            return g.model_copy(deep=True)

        g_masked = g.model_copy(deep=True)
        g_masked.title = self._mask_text(g_masked.title, mapping)
        g_masked.abstract = (
            "[REDACTED_LOCAL_ONLY]" if policy == "strict" else self._mask_text(g_masked.abstract, mapping)
        )

        for node in g_masked.nodes:
            node.label = self._mask_text(node.label, mapping)
            if node.provenance is not None:
                if policy == "strict":
                    node.provenance.text = self._mask_text(node.provenance.text, mapping)
                else:
                    node.provenance.text = self._mask_text(node.provenance.text, mapping)

        for mech in g_masked.mechanisms:
            mech.intervention = self._mask_text(mech.intervention, mapping)
            mech.outcome = self._mask_text(mech.outcome, mapping)
            mech.population = self._mask_text(mech.population, mapping)
            if mech.provenance is not None:
                mech.provenance.text = self._mask_text(mech.provenance.text, mapping)

        if policy == "strict":
            # Mask dose numbers inside context_summary too while keeping coarse category
            dose = g_masked.context_summary.get_dimension(ContextDimension.DOSE_OR_SCALE)
            if dose:
                g_masked.context_summary.set_dimension(
                    ContextDimension.DOSE_OR_SCALE, self._mask_text(dose, mapping)
                )

        return g_masked

    def audit_and_mask_pair(
        self,
        g1: DocumentGraph,
        g2: DocumentGraph,
        policy: str = "strict",
    ) -> Tuple[DocumentGraph, DocumentGraph, PrivacyAuditResult]:
        """
        Masks a pair consistently and runs a post-masking leakage audit.
        """
        raw_tokens_a = self.extract_sensitive_tokens(f"{g1.title} {g1.abstract}")
        raw_tokens_b = self.extract_sensitive_tokens(f"{g2.title} {g2.abstract}")
        all_raw = {tok.lower() for _, tok in raw_tokens_a + raw_tokens_b}

        mapping = self.build_pair_placeholder_map(g1, g2, policy=policy)
        gm1 = self.mask_graph(g1, mapping, policy=policy)
        gm2 = self.mask_graph(g2, mapping, policy=policy)

        # Inspect serialized node labels & titles to detect remaining sensitive identifiers
        exposed_text = (
            gm1.title + " " + " ".join(n.label for n in gm1.nodes) + " " +
            gm2.title + " " + " ".join(n.label for n in gm2.nodes)
        ).lower()
        leaked = sorted([
            tok for tok in all_raw
            if re.search(r"\b" + re.escape(tok) + r"\b", exposed_text)
        ])

        blocked = False
        if policy == "strict" and len(all_raw) > 0:
            retention = len(leaked) / len(all_raw)
            if retention > self.max_allowed_retention_strict:
                blocked = True

        audit = PrivacyAuditResult(
            policy_level=policy,
            total_identifiers_detected=len(all_raw),
            identifiers_retained=len(leaked),
            blocked_for_external_export=blocked,
            leakage_detected=len(leaked) > 0,
            leaked_tokens=leaked,
            placeholder_map=mapping,
        )
        return gm1, gm2, audit
