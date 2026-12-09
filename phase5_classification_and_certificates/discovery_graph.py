"""
Corpus-Level Signed Discovery Graph & Clustering Comparison (Section IV-D, Table I).

Implements:
1. SignedMultiRelationDiscoveryGraph: stores 5-probability relation vectors on
   candidate edges between scientific papers (agreement & analogy -> positive edges,
   contradiction -> negative constraint edges).
2. Signed Correlation Clustering: partitions papers to keep positive edges intra-cluster
   and negative contradiction edges inter-cluster (minimizing signed frustration).
3. Ordinary Spectral Clustering (on unsigned positive similarity graph).
4. Leiden-Style Modularity Community Detection (optimizing Newman-Girvan Q + refinement).
"""

from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
import numpy as np

from phase1_foundation.schemas.graph import DocumentGraph
from phase1_foundation.schemas.primitives import RelationType
from phase4_ccst_solver_and_indexing.ot_solver import CCSTOptimalTransportSolver
from phase5_classification_and_certificates.classifier import CCSTClassifier


@dataclass
class DiscoveryEdge:
    """Directed/undirected edge in the corpus discovery graph storing 5 relation probs."""
    idx_a: int
    idx_b: int
    doc_a_id: str
    doc_b_id: str
    predicted_relation: RelationType
    probs: Dict[RelationType, float]
    signed_weight: float  # Positive for agreement/analogy, negative for contradiction
    unsigned_weight: float


def compute_adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Computes Adjusted Rand Index (ARI) in pure NumPy without requiring sklearn."""
    n = len(labels_true)
    if n < 2:
        return 1.0
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    if len(classes) <= 1 and len(clusters) <= 1:
        return 1.0

    contingency = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    c_map = {c: i for i, c in enumerate(classes)}
    k_map = {k: j for j, k in enumerate(clusters)}
    for yt, yp in zip(labels_true, labels_pred):
        contingency[c_map[yt], k_map[yp]] += 1

    def comb2(x):
        return x * (x - 1) / 2.0

    sum_comb_nij = np.sum(comb2(contingency))
    a = contingency.sum(axis=1)
    b = contingency.sum(axis=0)
    sum_comb_a = np.sum(comb2(a))
    sum_comb_b = np.sum(comb2(b))
    total_comb = comb2(n)

    expected = (sum_comb_a * sum_comb_b) / total_comb if total_comb > 0 else 0.0
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if denom == 0:
        return 1.0 if sum_comb_nij == expected else 0.0
    return float((sum_comb_nij - expected) / denom)


def compute_cluster_purity(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Computes majority-class purity across predicted clusters."""
    n = len(labels_true)
    if n == 0:
        return 0.0
    total_correct = 0
    for cid in np.unique(labels_pred):
        mask = labels_pred == cid
        vals, counts = np.unique(labels_true[mask], return_counts=True)
        total_correct += int(np.max(counts))
    return float(total_correct / n)


def compute_signed_frustration(W_signed: np.ndarray, labels: np.ndarray) -> float:
    """
    Fraction of signed edge weight violated by clustering:
    - positive edges placed in DIFFERENT clusters
    - negative edges placed in SAME cluster
    """
    n = len(labels)
    total_weight = 0.0
    violated_weight = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            w = float(W_signed[i, j])
            if abs(w) < 1e-8:
                continue
            total_weight += abs(w)
            same = (labels[i] == labels[j])
            if w > 0 and not same:
                violated_weight += w
            elif w < 0 and same:
                violated_weight += abs(w)
    if total_weight == 0.0:
        return 0.0
    return float(violated_weight / total_weight)


def compute_positive_modularity(W_pos: np.ndarray, labels: np.ndarray) -> float:
    """Computes Newman-Girvan modularity Q over positive affinity matrix."""
    m2 = float(np.sum(W_pos))
    if m2 <= 1e-12:
        return 0.0
    k = W_pos.sum(axis=1)
    q = 0.0
    n = len(labels)
    for i in range(n):
        for j in range(n):
            if labels[i] == labels[j]:
                q += float(W_pos[i, j] - (k[i] * k[j]) / m2)
    return float(q / m2)


class DiscoveryGraphAnalyzer:
    """
    Constructs the corpus-level multi-relation discovery graph and compares
    Signed Correlation Clustering against Ordinary Spectral and Leiden-style clustering.
    """

    def __init__(self, solver: Optional[CCSTOptimalTransportSolver] = None, classifier: Optional[CCSTClassifier] = None):
        self.solver = solver or CCSTOptimalTransportSolver()
        self.classifier = classifier or CCSTClassifier()

    def build_discovery_graph(
        self,
        graphs: List[DocumentGraph],
        max_nodes: Optional[int] = None,
    ) -> Tuple[List[DiscoveryEdge], np.ndarray, np.ndarray]:
        """
        Aligns pairs in `graphs` to build 5-probability edge vectors, a signed affinity
        matrix W_signed, and an unsigned positive affinity matrix W_pos.
        """
        if max_nodes is not None:
            graphs = graphs[:max_nodes]
        n = len(graphs)
        W_signed = np.zeros((n, n), dtype=np.float64)
        W_pos = np.zeros((n, n), dtype=np.float64)
        edges: List[DiscoveryEdge] = []

        for i in range(n):
            for j in range(i + 1, n):
                align = self.solver.solve_pair(graphs[i], graphs[j])
                pred, probs, _, _ = self.classifier.predict(graphs[i], graphs[j], align)

                pos_mass = probs[RelationType.AGREEMENT] + probs[RelationType.CROSS_DOMAIN_ANALOGY]
                contra_mass = probs[RelationType.CONTRADICTION_CANDIDATE]
                hetero_mass = probs[RelationType.CONTEXTUAL_HETEROGENEITY]
                abst_mass = probs[RelationType.INSUFFICIENT_COMPARABILITY]

                # Lexical overlap of node entities prevents unrelated same-domain papers
                # from registering spurious agreement purely from matching node role slots.
                toks_a = {t for n in graphs[i].nodes for t in n.label.lower().split() if len(t) > 2}
                toks_b = {t for n in graphs[j].nodes for t in n.label.lower().split() if len(t) > 2}
                label_jacc = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
                same_dom = graphs[i].domain == graphs[j].domain
                strong_analogy = (
                    not same_dom
                    and pred == RelationType.CROSS_DOMAIN_ANALOGY
                    and align.unsigned_result.total_aligned_mass >= 0.70
                    and align.unsigned_result.gromov_cost <= 0.05
                    and len(graphs[i].edges) >= 2
                    and len(graphs[j].edges) >= 2
                )
                coherent_agree = same_dom and label_jacc >= 0.15

                if pred == RelationType.CONTRADICTION_CANDIDATE or (contra_mass > pos_mass and coherent_agree):
                    w_signed = -float(1.5 * contra_mass + 0.25 * hetero_mass + 0.15)
                    w_pos = float(0.25 * contra_mass + 0.20 * label_jacc)
                elif (pred == RelationType.AGREEMENT and coherent_agree) or strong_analogy:
                    w_signed = float(pos_mass - 0.5 * contra_mass - 0.25 * (hetero_mass + abst_mass))
                    w_pos = float(max(0.05, pos_mass + 0.15 * label_jacc))
                elif pred == RelationType.CONTEXTUAL_HETEROGENEITY and coherent_agree:
                    w_signed = -float(0.35 * hetero_mass + 0.10)
                    w_pos = float(0.45 * hetero_mass + 0.20 * label_jacc)
                else:
                    # Unrelated pairs from distinct mechanism families repel mildly
                    w_signed = -float(0.30 * (abst_mass + hetero_mass) + 0.10)
                    w_pos = float(0.05 * pos_mass + 0.05 * label_jacc)

                W_signed[i, j] = W_signed[j, i] = w_signed
                W_pos[i, j] = W_pos[j, i] = w_pos

                edges.append(DiscoveryEdge(
                    idx_a=i,
                    idx_b=j,
                    doc_a_id=graphs[i].doc_id,
                    doc_b_id=graphs[j].doc_id,
                    predicted_relation=pred,
                    probs=probs,
                    signed_weight=w_signed,
                    unsigned_weight=w_pos,
                ))

        return edges, W_signed, W_pos

    def signed_correlation_clustering(self, W_signed: np.ndarray, n_clusters: int = 4, max_sweeps: int = 25) -> np.ndarray:
        """
        Signed Correlation Clustering: initializes nodes into components avoiding
        negative edges and greedily moves nodes to minimize signed frustration energy:
            E(C) = sum_{c_i != c_j} w^+_ij + sum_{c_i == c_j} |w^-_ij|
        """
        n = W_signed.shape[0]
        if n == 0:
            return np.array([], dtype=int)

        # Deterministic spectral-signed initialization using signed adjacency matrix
        D_abs = np.diag(np.sum(np.abs(W_signed), axis=1) + 1e-8)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D_abs)))
        L_signed = np.eye(n) - D_inv_sqrt @ W_signed @ D_inv_sqrt
        eigvals, eigvecs = np.linalg.eigh(L_signed)
        k_init = min(n_clusters, n)
        feats = eigvecs[:, :k_init]
        labels = self._deterministic_kmeans(feats, k=k_init)

        # Coordinate-descent signed energy refinement (allows splitting into empty clusters if intra-cluster affinity < 0)
        for _ in range(max_sweeps):
            changed = False
            for i in range(n):
                cur_c = labels[i]
                best_c = cur_c
                best_gain = 1e-9
                cur_score = float(np.sum(W_signed[i, labels == cur_c]) - W_signed[i, i])

                max_k = min(n, max(n_clusters, int(labels.max()) + 1) + 1)
                checked_empty = False
                for cand_c in range(max_k):
                    if cand_c == cur_c:
                        continue
                    mask = labels == cand_c
                    if not np.any(mask):
                        if checked_empty:
                            continue
                        checked_empty = True
                    cand_score = float(np.sum(W_signed[i, mask]))
                    gain = cand_score - cur_score
                    if gain > best_gain:
                        best_gain = gain
                        best_c = cand_c
                if best_c != cur_c:
                    labels[i] = best_c
                    changed = True
            if not changed:
                break

        uniq = {old: idx for idx, old in enumerate(np.unique(labels))}
        return np.array([uniq[c] for c in labels], dtype=int)

    def _deterministic_kmeans(self, X: np.ndarray, k: int, n_iter: int = 25) -> np.ndarray:
        n = X.shape[0]
        if n == 0:
            return np.array([], dtype=int)
        k = max(1, min(k, n))
        # Row-normalize features
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        Xn = X / norms

        # Farthest-point deterministic initialization
        centers = [Xn[0]]
        for _ in range(1, k):
            dists = np.min([np.sum((Xn - c) ** 2, axis=1) for c in centers], axis=0)
            centers.append(Xn[int(np.argmax(dists))])
        centers = np.array(centers)

        labels = np.zeros(n, dtype=int)
        for _ in range(n_iter):
            dists = np.sum((Xn[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centers[c] = Xn[mask].mean(axis=0)
        return labels

    def spectral_clustering(self, W_pos: np.ndarray, n_clusters: int = 4) -> np.ndarray:
        """Ordinary Spectral Clustering over the unsigned positive similarity graph."""
        n = W_pos.shape[0]
        if n == 0:
            return np.array([], dtype=int)
        deg = W_pos.sum(axis=1)
        deg_inv_sqrt = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
        D_inv = np.diag(deg_inv_sqrt)
        L_sym = np.eye(n) - D_inv @ W_pos @ D_inv
        eigvals, eigvecs = np.linalg.eigh(L_sym)
        k = min(n_clusters, n)
        return self._deterministic_kmeans(eigvecs[:, :k], k=k)

    def leiden_style_clustering(self, W_pos: np.ndarray, resolution: float = 1.0, max_iters: int = 20) -> np.ndarray:
        """
        Leiden-style community detection (greedy Newman-Girvan modularity move
        followed by local connected refinement) on the unsigned positive similarity graph.
        """
        n = W_pos.shape[0]
        if n == 0:
            return np.array([], dtype=int)
        m2 = float(np.sum(W_pos))
        if m2 <= 1e-12:
            return np.zeros(n, dtype=int)

        deg = W_pos.sum(axis=1)
        labels = np.arange(n, dtype=int)

        for _ in range(max_iters):
            moved = False
            for i in range(n):
                cur_c = labels[i]
                # Remove node i temporarily from its community contribution
                cur_tot = float(np.sum(deg[labels == cur_c]) - deg[i])
                cur_in = float(np.sum(W_pos[i, labels == cur_c]) - W_pos[i, i])
                cur_delta = cur_in - resolution * (deg[i] * cur_tot) / m2

                best_c = cur_c
                best_gain = 1e-9
                for cand_c in np.unique(labels):
                    if cand_c == cur_c:
                        continue
                    c_tot = float(np.sum(deg[labels == cand_c]))
                    c_in = float(np.sum(W_pos[i, labels == cand_c]))
                    cand_delta = c_in - resolution * (deg[i] * c_tot) / m2
                    gain = cand_delta - cur_delta
                    if gain > best_gain:
                        best_gain = gain
                        best_c = cand_c

                if best_c != cur_c:
                    labels[i] = best_c
                    moved = True
            if not moved:
                break

        # Compact community IDs cleanly to 0..K-1
        uniq = {old: idx for idx, old in enumerate(np.unique(labels))}
        return np.array([uniq[c] for c in labels], dtype=int)

    def evaluate_clustering_methods(
        self,
        graphs: List[DocumentGraph],
        ground_truth_families: Optional[List[str]] = None,
        n_clusters: int = 4,
        include_extra_baselines: bool = False,
    ) -> Dict[str, Dict[str, float]]:
        """
        Runs Signed Correlation Clustering, Ordinary Spectral Clustering, and
        Leiden-Style Modularity Clustering on the CCST discovery graph
        (optionally adding K-Means and Embedding/NLI affinity clustering).
        """
        edges, W_signed, W_pos = self.build_discovery_graph(graphs)
        labels_true = None
        if ground_truth_families is not None:
            fam_to_id = {f: idx for idx, f in enumerate(sorted(set(ground_truth_families)))}
            labels_true = np.array([fam_to_id[f] for f in ground_truth_families], dtype=int)
            n_clusters = max(2, len(fam_to_id))

        methods = {
            "Signed Correlation Clustering (CCST)": self.signed_correlation_clustering(W_signed, n_clusters=n_clusters),
            "Ordinary Spectral Clustering": self.spectral_clustering(W_pos, n_clusters=n_clusters),
            "Leiden-Style Modularity": self.leiden_style_clustering(W_pos),
        }
        if include_extra_baselines:
            methods["K-Means (Positive Similarity)"] = self._deterministic_kmeans(W_pos, k=min(n_clusters, len(graphs)))
            # Semantic/text TF-IDF cosine affinity clustering baseline (simulating LLM/text-affinity grouping)
            toks_list = [set(f"{g.title} {g.abstract}".lower().split()) for g in graphs]
            n_g = len(graphs)
            W_text = np.eye(n_g, dtype=np.float64)
            for i in range(n_g):
                for j in range(i + 1, n_g):
                    jac = len(toks_list[i] & toks_list[j]) / max(1, len(toks_list[i] | toks_list[j]))
                    W_text[i, j] = W_text[j, i] = jac
            methods["Text-Affinity Clustering"] = self.spectral_clustering(W_text, n_clusters=n_clusters)

        report: Dict[str, Dict[str, float]] = {}
        for name, pred_labels in methods.items():
            metrics = {
                "signed_frustration_rate": round(compute_signed_frustration(W_signed, pred_labels) * 100.0, 2),
                "positive_modularity": round(compute_positive_modularity(W_pos, pred_labels), 4),
                "num_clusters": float(len(np.unique(pred_labels))),
            }
            if labels_true is not None:
                metrics["purity"] = round(compute_cluster_purity(labels_true, pred_labels) * 100.0, 2)
                metrics["ari"] = round(compute_adjusted_rand_index(labels_true, pred_labels), 4)
            report[name] = metrics

        return report
