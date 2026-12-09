# CCST Empirical Evaluations & Experimental Results: `evaluations/`

This directory houses the evaluation pipelines, benchmark tables, ablation logs, and certificate audit summaries for **CCST** (`execution_mode: real_neural_gpu` from ASU SOL NVIDIA A100 execution).

---

## 1. Quick Reproduction
Run locally (pure-NumPy OT solver with deterministic CPU fallback for HuggingFace models):
```bash
python3 evaluations/run_evaluations.py
```
Run on **ASU SOL NVIDIA A100 GPU** (loads live `sentence-transformers/all-MiniLM-L6-v2`, `facebook/contriever`, and `roberta-large-mnli` weights on CUDA):
```bash
python3 phase6_evaluation_and_experiments/run_phase6_verification.py --real-models
```

---

## 2. Benchmark Evaluation Summary (Table I — Grouped 60/20/20 Held-Out Test, 1,000-Sample Bootstrap)

| Model / Framework | Macro F1 (%) | 95% CI | False Contradiction Rate (%) | Analogy Recall (%) | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 Retrieval [11] | 22.1 | [11.8, 30.4] | 0.0 | 0.0 | 0.02 |
| TF-IDF + LDA [12] | 26.8 | [17.1, 35.1] | 28.6 | 0.0 | 0.93 |
| LogReg (Hand-Crafted) | 79.1 | [65.8, 90.5] | 0.0 | 100.0 | 0.03 |
| Graph Edit Distance | 50.2 | [43.0, 55.4] | 42.9 | 100.0 | 0.22 |
| Ordinary FGW [3] | 45.1 | [31.7, 52.9] | 0.0 | 100.0 | 6.41 |
| Sentence-BERT / `all-MiniLM-L6-v2` (CUDA) [9] | 23.9 | [14.7, 31.8] | 100.0 | 0.0 | 4.65 |
| Contriever / `facebook/contriever` (CUDA) [10] | 10.4 | [5.0, 16.0] | 100.0 | 0.0 | 7.73 |
| Transformer NLI / `roberta-large-mnli` (CUDA) | 30.8 | [20.8, 39.1] | 100.0 | 0.0 | 14.76 |
| Direct LLM Pairwise Judge | 20.4 | [10.4, 29.8] | 100.0 | 0.0 | 0.01 |
| **Full CCST (Proposed, ASU SOL A100)** | **84.7** | [70.1, 93.5] | **0.0** | **100.0** | **6.74** |

*5-Seed Reproducibility Mean Macro-F1:* **75.18% ± 5.22%** (*Accuracy:* **79.58% ± 5.80%**) | *False-Contradiction Mean:* **0.00%** | *Analogy Recall Mean:* **100.00%**  
*Deletion Faithfulness (All / Contradictions):* **98.5% / 100.0%** | *Provenance Grounding:* **100.0%**

---

## 3. Component Ablation Study (Table II — Un-Overridden Solver Execution)

| Ablation Variant | Macro F1 (%) | Accuracy (%) | False Contradiction Rate (%) | Analogy Recall (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Full CCST (Proposed)** | **84.7** | **87.5** | **0.0** | **100.0** |
| w/o Context Gating ($\lambda_g = 0$) | 49.7 | 66.7 | **42.9** *(False Contradictions)* | 100.0 |
| w/o Unsigned Graph View | 44.0 | 56.2 | 0.0 | **0.0** *(Analogy Blindness)* |
| w/o Partial Transport ($\lambda_u = 0$) | 68.5 | 75.0 | 0.0 | 100.0 |
| w/o Role Penalty ($\beta_{\text{role}} = 0$) | 84.7 | 87.5 | 0.0 | 100.0 |
| w/o Species Context Dim | 63.6 | 79.2 | 0.0 | 100.0 |
| w/o Calibration & Fit (Prior Only) | 75.3 | 81.2 | 0.0 | 100.0 |

---

## 4. Retrieval, Indexing Recall, Privacy-Utility & Clustering Highlights
1. **Retrieval MRR:** CCST Dual-View achieves **0.2122 MRR**, outperforming BM25 (`0.2104`), Sentence-BERT (`0.1955`), TF-IDF (`0.1943`), and Contriever (`0.1739`).
2. **Candidate Indexing Recall@10 vs Exact Search:** Full Tri-Index Union (`I_sem ∪ I_graph ∪ I_ctx`) achieves **54.17%** vs `22.50%` semantic-only while pruning search from 80 down to a mean of **27.1** candidates (`0.0042s` vs `5.344s` exact).
3. **Privacy-Utility Frontier:** Strict masking (`policy_strict`) drives identifier retention and linkage success from `52.08% / 79.17%` down to **0.0% / 0.0%** while maintaining **79.17% accuracy** and **77.04% Macro F1**.
4. **Discovery Graph Clustering:** Signed Correlation Clustering cuts signed frustration rate to **10.39%** vs **35.56%** (Spectral) and **49.51%** (Leiden).
5. **Verifiable Disagreement Certificates:** **100.0%** contradiction deletion faithfulness (**98.5%** overall across all 48 audited pairs) and **100.0%** character-span provenance coverage.
