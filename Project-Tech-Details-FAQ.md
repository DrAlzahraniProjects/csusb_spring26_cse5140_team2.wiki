# Project Tech Details

This document clarifies technical, methodological, fairness, and evaluation-related details of the project.  
It is considered part of the official project specification.

---

## 1️⃣ Why are the two teams predicting different target units (seconds vs. minutes), and how does this affect cross-dataset comparability?

**Answer:**  
The unit difference does not matter mathematically as long as we compare using **unitless/normalized metrics (R²)** and **scale-aware normalized error (MAPE)** in the final phase.

A constant unit conversion (minutes ↔ seconds):
- Scales RMSE/MAE  
- Does **not** change R²  
- Leaves MAPE comparable if computed consistently  

We avoid using raw RMSE/MAE for cross-dataset claims.

---

## 2️⃣ If the datasets represent different cities and transportation modes, how do we justify meaningful comparisons?

**Answer:**  
We do not claim tasks are identical. We claim the **methodological comparison** is meaningful: NN vs EA vs FS under similar constraints.

Cross-dataset comparisons are used to observe **relative trends** (e.g., EA improves NN by +ΔR² consistently), not to claim one city/task is “better.”

---

## 3️⃣ Why limit datasets to the first 1M rows instead of a randomized sample?

**Answer:**  
Ordering bias is possible if data is sorted.

Robust fix:
- Take first 1M rows (to satisfy instructor rule)
- Shuffle before splitting (fixed seed)

This preserves fairness while preventing “early-period-only” bias.

---

## 4️⃣ How do we ensure equivalent feature sets across different schemas?

**Answer:**  
We define required feature families:

- **Temporal:** hour, day-of-week, month, weekend/holiday  
- **Spatial/Distance:** Haversine distance or closest proxy  
- **Trip Context:** passenger/bike count proxies  

If a feature cannot exist in one dataset, we:
- Use the closest proxy  
- Or omit that feature family for both teams (documented)

---

## 5️⃣ What if one dataset contains more noise?

**Answer:**  
Fairness refers to **process constraints**, not identical difficulty.

If signal quality differs, this becomes part of the research question:
- Which method is more robust under noise?

---

## 6️⃣ Why use a Neural Network for tabular data?

**Answer:**  
The project compares **Computational Intelligence paradigms** (NN, EA, FS).  
NN serves as:
- A modern learning baseline  
- A target for EA optimization  

Tree models may be mentioned, but the rubric requires NN + classical baseline.

---

## 7️⃣ How do we prevent overfitting in the NN?

Use standard controls:

- Proper train/val/test split  
- Early stopping  
- Dropout / weight decay  
- Reasonable architecture size  
- Monitor generalization gap  
- Fix random seeds  

---

## 8️⃣ What defines a “properly tuned” NN?

- Documented tuning space  
- Finite search budget (e.g., 20–50 trials)  
- Selection based on validation only  
- Single final evaluation on test set  

Teams must justify their tuning procedure.

---

## 9️⃣ How do we prevent a weak baseline model?

We:
- Use identical features and splits  
- Tune regularization (Ridge/Lasso)  
- Report metrics transparently  

This avoids a “strawman baseline.”

---

## 🔟 How do we address instability in SHAP or permutation importance?

We:
- Compute importance across multiple folds  
- Report variance  
- Interpret correlated features at the group level  

---

## 1️⃣1️⃣ How do we distinguish real EA improvement from noise?

We report:
- Mean ± standard deviation  
- Bootstrap confidence intervals  
- Statistical tests on paired results  

---

## 1️⃣2️⃣ Why use Evolutionary Algorithms?

EA:
- Handles mixed discrete + continuous spaces  
- Optimizes hyperparameters + feature subsets jointly  
- Aligns with course CI theme  

---

## 1️⃣3️⃣ How sensitive is EA to hyperparameters?

EA can be sensitive.

We:
- Fix compute budget  
- Document settings  
- Optionally run ablations  

Sensitivity is discussed as a limitation.

---

## 1️⃣4️⃣ How do we prevent EA from overfitting validation?

- Test set remains untouched  
- Best EA solution selected on validation only  
- Optional nested validation  
- Early stopping + simple architectures  

---

## 1️⃣5️⃣ How is compute budget fairness ensured?

All teams use identical:
- Population size  
- Generations  
- Evaluation procedures  

We also report wall-clock time and resource usage.

---

## 1️⃣6️⃣ How do we measure interpretability objectively?

We use structured metrics:

- Number of rules  
- Average rule length  
- Coverage  
- Overlap/redundancy  

Plus a short qualitative explanation.

---

## 1️⃣7️⃣ How scalable is the fuzzy rule base?

Classic fuzzy systems scale poorly.

We:
- Limit features (top 5–8 meaningful inputs)  
- Document scalability limits  

---

## 1️⃣8️⃣ Who designs fuzzy rules?

Either:

- Human-designed (intuitive, subjective)  
- Automated (reproducible, less interpretable)  

Reproducibility requires saving code and seeds.

---

## 1️⃣9️⃣ If FS underperforms, how do we diagnose?

We compare:
- Simple baseline fuzzy model  
- Richer fuzzy model  

If both plateau, paradigm limits may exist.

---

## 2️⃣0️⃣ Why use R² and MAPE?

**R²:** Unitless, comparable  
**MAPE:** Scale-normalized  

Limitations:
- R² sensitive to outliers  
- MAPE unstable near zero  

We may use SMAPE or epsilon adjustments (documented).

---

## 2️⃣1️⃣ How do we ensure statistical validity?

If normality is questionable:
- Use bootstrap CIs  
- Use Wilcoxon signed-rank test  

Always pair results on same test instances.

---

## 2️⃣2️⃣ How do we compare runtime fairly?

We report:
- Total wall-clock time  
- Number of model evaluations  
- Hardware used  

Interpret trade-offs explicitly.

---

## 2️⃣3️⃣ What defines practical significance?

Example thresholds:
- ≥1–2% relative MAPE reduction  
- ≥0.01–0.02 R² gain  

We report statistical + practical significance.

---

## 2️⃣4️⃣ How does NRP JupyterHub ensure reproducibility?

NRP provides:
- Standardized Jupyter images  
- Fixed hardware configurations  
- Instructor-managed environment  

Remaining nondeterminism:
- GPU kernels  
- Parallel execution  
- Random initialization  

Mitigated via fixed seeds and reporting variance.

---

## 2️⃣5️⃣ Which model would be deployed in practice?

Depends on priorities:

- **Max accuracy:** EA-optimized NN  
- **Explainability/trust:** Fuzzy system or explainable NN  

Risks:
- Data bias  
- Concept drift  
- Operational misuse without oversight  

---
