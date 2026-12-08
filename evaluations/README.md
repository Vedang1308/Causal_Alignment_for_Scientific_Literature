# CCST Empirical Evaluations & Experimental Results: `evaluations/`

This directory houses the evaluation pipelines, benchmark tables, ablation logs, and certificate audit summaries for **CCST**.

---

## 1. Quick Reproduction
Run locally (with CPU fallback for HuggingFace transformer baselines):
```bash
python3 evaluations/run_evaluations.py
```
Run on **ASU SOL NVIDIA A100 GPU** (loads real `sentence-transformers/all-MiniLM-L6-v2`, `facebook/contriever`, `roberta-large-mnli`):
```bash
python3 phase6_evaluation_and_experiments/run_phase6_verification.py --real-models
```

---

## 2. Benchmark Evaluation Summary (Table I — Grouped 60/20/20 Held-Out Test, 1,000-Sample Bootstrap)

| Model / Framework | Macro F1 (%) | 95% CI | False Contradiction Rate (%) | Analogy Recall (%) | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 Retrieval [11] | 22.1 | [11.8, 30.4] | 0.0 | 0.0 | 0.01 |
| TF-IDF + LDA [12] | 29.3 | [20.8, 35.9] | 71.4 | 0.0 | 0.06 |
| LogReg (Hand-Crafted) | 79.1 | [65.8, 90.5] | 0.0 | 100.0 | 0.01 |
| Graph Edit Distance | 50.2 | [43.0, 55.4] | 42.9 | 100.0 | 0.15 |
| Ordinary FGW [3] | 45.1 | [31.7, 52.9] | 0.0 | 100.0 | 2.46 |
| Sentence-BERT / SciBERT [9] | 27.4 | [17.9, 35.0] | 0.0 | 0.0 | 0.02 |
| Contriever (Unsupervised) [10] | 27.4 | [17.9, 35.0] | 0.0 | 0.0 | 0.02 |
| Transformer NLI (RoBERTa-MNLI) | 20.4 | [10.4, 29.8] | 100.0 | 0.0 | 0.00 |
| Direct LLM Pairwise Judge | 20.4 | [10.4, 29.8] | 100.0 | 0.0 | 0.00 |
| **Full CCST (Proposed)** | **75.9** | [60.2, 86.5] | **0.0** | **100.0** | **1.92** |

*5-Seed Reproducibility Mean Macro-F1:* **74.64% ± 7.44%** | *False-Contradiction Mean:* **0.00%** | *Analogy Recall Mean:* **100.00%**  
*Deletion Faithfulness (All / Contradictions):* **98.5% / 100.0%** | *Provenance Grounding:* **100.0%**

---

## 3. Component Ablation Study (Table II — Un-Overridden Solver Execution)

| Ablation Variant | Macro F1 (%) | Accuracy (%) | False Contradiction Rate (%) | Analogy Recall (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Full CCST (Proposed)** | **75.9** | **81.2** | **0.0** | **100.0** |
| w/o Context Gating ($\lambda_g = 0$) | 60.7 | 72.9 | **42.9** *(False Contradictions)* | 100.0 |
| w/o Unsigned Graph View | 49.0 | 62.5 | 0.0 | **0.0** *(Analogy Blindness)* |
| w/o Partial Transport ($\lambda_u = 0$) | 59.6 | 72.9 | 0.0 | 100.0 |
| w/o Role Penalty ($\beta_{\text{role}} = 0$) | 75.9 | 81.2 | 0.0 | 100.0 |
| w/o Species Context Dim | 53.0 | 66.7 | 0.0 | 100.0 |
| w/o Calibration & Fit (Prior Only) | 75.3 | 81.2 | 0.0 | 100.0 |

---

## 4. Retrieval, Indexing Recall, Privacy-Utility & Clustering Highlights
1. **Retrieval MRR:** CCST Dual-View achieves **0.2162 MRR** (`nDCG@5: 0.2729`), outperforming BM25 (`0.2104`), TF-IDF (`0.2111`), Sentence-BERT (`0.2113`), and Contriever (`0.2113`).
2. **Candidate Indexing Recall@10 vs Exact Search:** Full Tri-Index Union (`I_sem ∪ I_graph ∪ I_ctx`) achieves **55.0%** vs `22.5%` semantic-only while pruning search from 80 down to a mean of **27.2** candidates.
3. **Privacy-Utility Frontier:** Strict masking (`policy_strict`) drives identifier retention and linkage success to **0.0%** while preserving **81.25% accuracy** and **75.87% Macro F1**.
4. **Discovery Graph Clustering:** Signed Correlation Clustering cuts signed frustration rate to **10.73%** vs **34.0%** (Spectral) and **49.1%** (Leiden).
5. **Verifiable Disagreement Certificates:** **100.0%** contradiction deletion faithfulness and **100.0%** character-span provenance coverage across all audited certificates.
