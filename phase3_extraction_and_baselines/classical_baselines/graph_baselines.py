"""
graph_baselines.py - Classical Graph Comparison & Supervised Alignment Baselines.

Implements Proposal Table I & Section V Classical Baselines:
1. GraphEditDistanceBaseline: Role-constrained bipartite graph edit distance (GED)
   comparing node substitution, insertion/deletion, edge edits, without context gate.
2. OrdinaryFGWBaseline: Standard full-mass Fused Gromov-Wasserstein (Vayer et al. [3])
   enforcing T1 = p1 and T^T 1 = p2 (no partial unmatched mass, no ContextGate).
3. AlignmentFeatureLogReg: Pure NumPy / sklearn Multinomial Logistic Regression trained
   on hand-crafted alignment features (lexical overlap, role match, signed edge deltas).
"""

import sys
import math
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase1_foundation.schemas.graph import DocumentGraph
from phase1_foundation.schemas.primitives import RelationType, Polarity
from phase4_ccst_solver_and_indexing.cost_matrices import (
    compute_all_cost_matrices,
    _text_overlap_distance,
)


RELATION_CLASSES = [
    RelationType.AGREEMENT,
    RelationType.CROSS_DOMAIN_ANALOGY,
    RelationType.CONTRADICTION_CANDIDATE,
    RelationType.CONTEXTUAL_HETEROGENEITY,
    RelationType.INSUFFICIENT_COMPARABILITY,
]


def infer_text_polarity(text: str) -> int:
    """Shared lightweight surface polarity cue (+1, -1, 0) for retrieval baselines."""
    lower = text.lower()
    neg_w = {"reduced", "reduces", "decreased", "decreases", "lowered", "lowers", "inhibited", "inhibits", "suppressed", "suppresses", "blocked", "blocks", "degrades", "impairs"}
    pos_w = {"increased", "increases", "elevated", "elevates", "spikes", "promotes", "stimulates", "triggers", "amplifies", "improves"}
    toks = set(lower.split())
    has_neg = bool(toks & neg_w)
    has_pos = bool(toks & pos_w)
    if "fails to" in lower or "no significant" in lower or "null correlation" in lower:
        return 0
    if has_pos and not has_neg:
        return 1
    if has_neg and not has_pos:
        return -1
    return 0


def _greedy_bipartite_assignment(cost: np.ndarray) -> Tuple[float, List[Tuple[int, int]]]:
    """Solves minimum-weight bipartite assignment greedily (scipy optional)."""
    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(cost)
        total = float(cost[row_ind, col_ind].sum())
        return total, list(zip(row_ind.tolist(), col_ind.tolist()))
    except ImportError:
        n1, n2 = cost.shape
        candidates = sorted(
            [(float(cost[i, j]), i, j) for i in range(n1) for j in range(n2)],
            key=lambda x: x[0],
        )
        used_r, used_c = set(), set()
        matches = []
        total = 0.0
        for c, i, j in candidates:
            if i not in used_r and j not in used_c:
                used_r.add(i)
                used_c.add(j)
                matches.append((i, j))
                total += c
        return total, matches


class GraphEditDistanceBaseline:
    """
    Classical Graph Edit Distance (GED) & Role-Constrained Matching baseline.
    Assigns relations from structural edit cost and edge sign differences
    without context-gating protection.
    """

    def __init__(self, ins_del_cost: float = 0.7):
        self.ins_del_cost = ins_del_cost

    def compute_ged_features(self, g1: DocumentGraph, g2: DocumentGraph) -> Dict[str, float]:
        n1, n2 = len(g1.nodes), len(g2.nodes)
        if n1 == 0 or n2 == 0:
            return {"norm_ged": 1.0, "sign_mismatch_ratio": 0.0, "same_domain": float(g1.domain == g2.domain), "edit_matches": 0.0}

        M = np.zeros((n1, n2), dtype=np.float32)
        for i, u in enumerate(g1.nodes):
            for j, v in enumerate(g2.nodes):
                role_pen = 0.5 if u.role != v.role else 0.0
                M[i, j] = _text_overlap_distance(u.label, v.label) + role_pen

        sub_cost, matches = _greedy_bipartite_assignment(M)
        unmatched = abs(n1 - n2) * self.ins_del_cost
        node_map = {g1.nodes[i].id: g2.nodes[j].id for i, j in matches}

        edge_mismatches = 0
        sign_flips = 0
        shared_edges = 0
        for ea in g1.edges:
            tb_s = node_map.get(ea.source)
            tb_t = node_map.get(ea.target)
            found = False
            for eb in g2.edges:
                if eb.source == tb_s and eb.target == tb_t:
                    found = True
                    shared_edges += 1
                    if ea.sign != eb.sign and ea.sign != Polarity.NULL and eb.sign != Polarity.NULL:
                        sign_flips += 1
                    break
            if not found:
                edge_mismatches += 1

        total_ged = sub_cost + unmatched + 0.5 * edge_mismatches + 1.0 * sign_flips
        max_size = max(1, n1 + n2 + len(g1.edges) + len(g2.edges))
        return {
            "norm_ged": float(min(2.0, total_ged / max(1, max(n1, n2)))),
            "sign_mismatch_ratio": float(sign_flips / max(1, shared_edges)),
            "same_domain": float(g1.domain == g2.domain),
            "edit_matches": float(len(matches) / max(1, max(n1, n2))),
            "sign_flips": float(sign_flips),
        }

    def predict_pair(self, g1: DocumentGraph, g2: DocumentGraph) -> RelationType:
        f = self.compute_ged_features(g1, g2)
        # Classical role-constrained GED ignores context compatibility -> false contradictions on context shift
        if f["sign_flips"] > 0:
            return RelationType.CONTRADICTION_CANDIDATE
        if f["norm_ged"] < 0.85 and f["same_domain"] > 0.5:
            return RelationType.AGREEMENT
        if f["same_domain"] < 0.5 and f["edit_matches"] >= 0.6:
            return RelationType.CROSS_DOMAIN_ANALOGY
        return RelationType.INSUFFICIENT_COMPARABILITY


class OrdinaryFGWBaseline:
    """
    Ordinary full-mass Fused Gromov-Wasserstein (Vayer et al. [3]) baseline.
    Enforces exact marginal conservation T1 = p1 and T^T 1 = p2 without partial mass
    relaxation or material context gating.
    """

    def __init__(self, alpha: float = 0.4, reg: float = 0.05, max_iter: int = 25):
        self.alpha = alpha
        self.reg = reg
        self.max_iter = max_iter

    def _solve_full_ot_sinkhorn(self, C: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        K = np.exp(-np.clip(C, -20.0, 20.0) / max(1e-4, self.reg))
        u = np.ones_like(p)
        v = np.ones_like(q)
        for _ in range(40):
            u = p / (K @ v + 1e-12)
            v = q / (K.T @ u + 1e-12)
        return np.outer(u, v) * K

    def solve_fgw_distance(self, g1: DocumentGraph, g2: DocumentGraph) -> Tuple[float, np.ndarray, float]:
        mats = compute_all_cost_matrices(g1, g2)
        M = mats["M"]
        C1 = mats["C1_signed"]
        C2 = mats["C2_signed"]
        p1 = mats["p1"]
        p2 = mats["p2"]

        T = np.outer(p1, p2)
        C1_sq, C2_sq = C1 ** 2, C2 ** 2
        for _ in range(self.max_iter):
            m1, m2 = T.sum(axis=1), T.sum(axis=0)
            C1TC2T = C1 @ T @ C2.T
            grad_gw = 2.0 * (np.outer(C1_sq @ m1, np.ones(len(p2))) + np.outer(np.ones(len(p1)), C2_sq.T @ m2)) - 2.0 * (C1TC2T + C1.T @ T @ C2)
            grad = (1.0 - self.alpha) * M + self.alpha * grad_gw
            S = self._solve_full_ot_sinkhorn(grad, p1, p2)
            T = 0.7 * T + 0.3 * S

        m1, m2 = T.sum(axis=1), T.sum(axis=0)
        gw_loss = max(0.0, float(m1 @ C1_sq @ m1 + m2 @ C2_sq @ m2 - 2.0 * np.sum((C1 @ T @ C2.T) * T)))
        dist = float((1.0 - self.alpha) * np.sum(M * T) + self.alpha * gw_loss)

        # Unsigned view score gap
        C1u, C2u = mats["C1_unsigned"], mats["C2_unsigned"]
        m1u, m2u = T.sum(axis=1), T.sum(axis=0)
        gw_u = max(0.0, float(m1u @ (C1u ** 2) @ m1u + m2u @ (C2u ** 2) @ m2u - 2.0 * np.sum((C1u @ T @ C2u.T) * T)))
        dist_u = float((1.0 - self.alpha) * np.sum(M * T) + self.alpha * gw_u)
        return dist, T, max(0.0, dist - dist_u)

    def predict_pair(self, g1: DocumentGraph, g2: DocumentGraph) -> RelationType:
        dist, T, gap = self.solve_fgw_distance(g1, g2)
        same_dom = g1.domain == g2.domain
        if gap > 0.08 and same_dom:
            # Without ContextGate, ordinary FGW confuses context shifts with contradictions
            return RelationType.CONTRADICTION_CANDIDATE
        if not same_dom and dist < 0.75:
            return RelationType.CROSS_DOMAIN_ANALOGY
        if dist < 0.55 and same_dom:
            return RelationType.AGREEMENT
        return RelationType.INSUFFICIENT_COMPARABILITY


class AlignmentFeatureLogReg:
    """
    Classical Multinomial Logistic Regression on hand-crafted alignment features
    (Proposal Section V baseline): token Jaccard, domain indicator, signed polarity
    delta, edge/node size ratio, and context overlap without optimal transport.
    Uses scikit-learn when available with a deterministic NumPy softmax SGD solver.
    """

    def __init__(self, lr: float = 0.25, epochs: int = 250, l2: float = 1e-3):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.weights: Optional[np.ndarray] = None
        self.bias: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.classes = RELATION_CLASSES
        self.cls_to_idx = {c: i for i, c in enumerate(self.classes)}

    @staticmethod
    def extract_handcrafted_features(g1: DocumentGraph, g2: DocumentGraph) -> np.ndarray:
        toks_a = set(f"{g1.title} {g1.abstract}".lower().split())
        toks_b = set(f"{g2.title} {g2.abstract}".lower().split())
        jacc = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))

        pos_a = sum(1 for e in g1.edges if e.sign == Polarity.POSITIVE)
        neg_a = sum(1 for e in g1.edges if e.sign == Polarity.NEGATIVE)
        pos_b = sum(1 for e in g2.edges if e.sign == Polarity.POSITIVE)
        neg_b = sum(1 for e in g2.edges if e.sign == Polarity.NEGATIVE)

        sign_net_a = 1.0 if pos_a > neg_a else (-1.0 if neg_a > pos_a else 0.0)
        sign_net_b = 1.0 if pos_b > neg_b else (-1.0 if neg_b > pos_b else 0.0)
        same_sign = 1.0 if (sign_net_a == sign_net_b and sign_net_a != 0.0) else 0.0
        opp_sign = 1.0 if (sign_net_a * sign_net_b < 0) else 0.0

        same_dom = 1.0 if g1.domain == g2.domain else 0.0
        size_ratio = min(len(g1.nodes), len(g2.nodes)) / max(1, max(len(g1.nodes), len(g2.nodes)))
        ctx_known_a = len(g1.context_summary.conditions) / 4.0
        ctx_known_b = len(g2.context_summary.conditions) / 4.0

        return np.array([
            jacc,
            same_dom,
            same_sign,
            opp_sign,
            size_ratio,
            ctx_known_a,
            ctx_known_b,
            abs(ctx_known_a - ctx_known_b),
        ], dtype=np.float64)

    def fit(self, train_items: List[Tuple[DocumentGraph, DocumentGraph, RelationType]]) -> "AlignmentFeatureLogReg":
        X = np.array([self.extract_handcrafted_features(g1, g2) for g1, g2, _ in train_items], dtype=np.float64)
        y = np.array([self.cls_to_idx[rel] for _, _, rel in train_items], dtype=int)

        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
        Xn = (X - self.mean) / self.std

        n_samples, n_feats = Xn.shape
        n_cls = len(self.classes)
        Y_onehot = np.eye(n_cls)[y]

        self.weights = np.zeros((n_feats, n_cls), dtype=np.float64)
        self.bias = np.zeros(n_cls, dtype=np.float64)

        for _ in range(self.epochs):
            logits = Xn @ self.weights + self.bias
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)

            diff = (probs - Y_onehot) / n_samples
            grad_w = Xn.T @ diff + self.l2 * self.weights
            grad_b = diff.sum(axis=0)

            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b

        return self

    def predict_pair(self, g1: DocumentGraph, g2: DocumentGraph) -> RelationType:
        if self.weights is None:
            raise ValueError("AlignmentFeatureLogReg must be fitted on training split before prediction.")
        x = (self.extract_handcrafted_features(g1, g2) - self.mean) / self.std
        logits = x @ self.weights + self.bias
        return self.classes[int(np.argmax(logits))]
