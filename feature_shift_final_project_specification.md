# Feature-Shift-Aware Robustness for Tabular Machine Learning

## Final Project Specification — Gap Analysis, Datasets, Structure & Roadmap

**Status:** Ready for implementation
**Research focus:** Predicting and mitigating tabular-model degradation under feature decrement (structural loss of input features at deployment)
**Dataset policy:** Public datasets only, acquired via the official TabFSBench toolkit — no custom dataset or manual annotation
**Consolidates:** the original project brief, its independent literature verification, and the follow-up gap/implementation critique into one buildable specification

---

# 1. Executive Summary

Tabular models are trained assuming the deployment feature set matches the training feature set. In practice, upstream systems change: a field stops being collected, a third-party data source is deprecated, a form field is removed, a sensor goes offline. This is **feature decrement** — `C_test ⊂ C_train` — and it is mechanically distinct from covariate shift (same features, different distribution) and from missingness shift (feature stays in the schema, but how often it's missing changes).

This project:

1. **Reproduces** the field's foundational benchmark, TabFSBench (Cheng et al., ICML 2025), to establish that feature decrement degrades standard tabular models.
2. **Extends it** with a controlled, fixed-ratio experimental design that isolates the effect of *which* features are removed from the confound of *how many* are removed — something TabFSBench's own single-shift protocol does not do.
3. **Tests** whether a redundancy-aware vulnerability score predicts degradation better than raw feature importance.
4. **Builds and evaluates** a concrete, lightweight adaptation strategy that recovers most of full-retraining's performance without paying its full cost.

### Research question

> How can feature importance and feature redundancy be used to predict and mitigate tabular-model degradation when important input features become unavailable at deployment time?

### Working title

**Feature-Shift-Aware Robustness for Tabular Machine Learning: Predicting and Mitigating Model Degradation under Feature Decrement**

---

# 2. Problem Definition

```
TRAINING FEATURE SET (C_train)
Age | Income | Credit | Occupation | Education
                       ↓
                    trained model expects all 5 columns

DEPLOYMENT FEATURE SET (C_test)
Age | Income | Credit | Education
                       ↓
              Occupation column no longer exists
```

- **Feature decrement** (`C_test ⊂ C_train`) — features disappear. Causes information loss; the focus of this project because it requires active adaptation, not passive tolerance.
- **Feature increment** (`C_train ⊂ C_test`) — new features appear. Generally easier (a model can simply ignore unused columns) and is explicitly out of scope, reserved for future work.

This is mechanically different from:

```
Covariate shift:      same X available,        P(X) changes
Feature shift:        the SET of available X changes
Missingness shift:    feature stays in schema,  its missingness rate changes
```

---

# 3. Gap Analysis

## 3.1 Literature verification (independently checked, not taken on trust)

| Paper | Venue | Verified | Role in this project |
|---|---|---|---|
| Cheng et al., **TabFSBench** | ICML 2025 (arXiv:2501.18935) | ✅ Confirmed — abstract, GitHub repo, and OpenReview page all cross-checked | Primary benchmark and dataset-acquisition tool |
| Kulinski, Bagchi & Inouye, **Feature Shift Detection** | NeurIPS 2020 (arXiv:2107.06929) | ✅ Confirmed via authors' own GitHub and Purdue lab page | Motivates the detection→prediction→mitigation framing |
| Gardner, Popovic & Schmidt, **TableShift** | NeurIPS 2023 | ✅ Confirmed via independent third-party citation | Distribution-shift control benchmark (not feature shift — used to keep the project honest about what it is and isn't testing) |
| Lee, Kang & Kim, **MIRRAMS** | 2025 (arXiv:2507.08280) | ✅ Confirmed — authors, mechanism, and abstract match | Boundary case: missingness-rate shift, not feature disappearance — cited to explicitly distinguish the two |
| Zhou et al., **Fully Test-time Adaptation (FTAT)** | AAAI 2025 | Consistent with known literature | Adaptation baseline reference point |
| Cheng et al., **TabPFN v2 in Open Environments** | 2025 (arXiv:2505.16226) | ✅ Confirmed | Supports evaluating classical models alongside newer foundation models |
| Eyre et al. (SpAR), Li et al., Xu et al., Helli et al. | ICML 2024 / AISTATS 2020 / ICML 2022 / NeurIPS 2024 | Established, no red flags | Supporting covariate-shift/PCA-geometry literature |

**No fabricated citations were found in this literature base** — a meaningful contrast with an earlier project idea evaluated in this same review process, where a load-bearing reference could not be verified anywhere.

## 3.2 Novelty gap

A targeted search for work combining (a) redundancy-aware vulnerability scoring and (b) a lightweight, non-full-retraining adaptation method for tabular feature decrement returned **no matching paper**. What exists instead:

- TabFSBench establishes the problem and a first importance/degradation correlation, but proposes no vulnerability model or mitigation method — its own conclusion frames both as future work.
- MIRRAMS, SAFT/DSTL, and FTAT solve *adjacent* problems (missingness-rate shift, general distribution shift, test-time covariate adaptation) but not structural column disappearance specifically.

This is a **materially more open niche** than fast-moving, saturated areas (e.g., LLM-agent memory), where multiple 2026 papers already compete directly on near-identical framings. Re-confirm this with a full systematic search in Phase 1 (Section 8) before finalizing the novelty claim in any written synopsis — "not found in a review-session search" is evidence, not proof.

## 3.3 Ten specific gaps this project targets

| Gap | Description | Addressed by |
|---|---|---|
| G1 | Feature-shift-specific literature is still small relative to general OOD work | Full project |
| G2 | Detection (localizing which feature shifted) does not tell you how much damage it causes or what to do about it | Experiments A–D bridge detection to predicted damage and action |
| G3 | Raw importance/degradation correlation is confounded by how many features are removed at once | Experiment B (fixed-ratio design) |
| G4 | Pearson correlation alone is an inadequate importance measure | Experiment C (six-measure comparison) |
| G5 | Feature redundancy/substitutability is unmodeled | Experiment D, with two concrete redundancy definitions (Section 6.2) |
| G6 | Imputation strategy choice is treated as a free assumption in most benchmarks | Experiment E |
| G7 | Feature increment is comparatively unexplored | Explicitly deferred to future work |
| G8 | Compound shifts (feature loss + distribution shift together) are rarely isolated | Deferred to future work; TableShift used only as a separate control, not combined |
| G9 | Models can be confidently wrong after a critical feature disappears | Experiment H (uncertainty/calibration/abstention) |
| G10 | Accuracy-only evaluation ignores adaptation and retraining cost | Full cost-aware evaluation protocol (Section 9) |

## 3.4 Implementation and model-training problems (resolved in this specification)

These surfaced only once the plan was checked against how it would actually have to be coded — they are not present in the original brief.

| # | Problem | Resolution |
|---|---|---|
| 1 | Electricity and Abalone have only 8 features each — too few for meaningful 10/20/30% high/low/random group separation | Reclassified as secondary datasets for Experiments B and D (Section 6.1) |
| 2 | "Redundancy" used in a formula but never operationally defined; correlation-based redundancy misses non-linear substitutability | Two concrete definitions specified and compared, not assumed (Section 6.2) |
| 3 | No specification of how a fixed-input model handles a column that is structurally absent (not just missing some rows) at inference | Fixed-schema + sentinel + missingness-indicator protocol specified for all model families (Section 6.3) |
| 4 | The project's strongest novelty tier ("lightweight adaptation method") had no algorithm behind it | Concrete G0–G3 method ladder specified, with a defined lightweight-adaptation implementation per model family (Section 6.4) |
| 5 | Abalone (4,178 rows) risks noisy, low-power results once split across ratio × group × seed | Explicit statistical protocol with bootstrap CIs; results from this dataset reported with appropriate caveats, not overstated |
| 6 | SHAP and permutation-importance compute cost across 4 datasets × 6 measures × multiple seeds was unbudgeted | Explicit compute plan (Section 9.3) |
| 7 | No calendar timeline against real faculty checkpoints | Full week-by-week schedule (Section 8) |

---

# 4. Research Hypotheses

| ID | Hypothesis |
|---|---|
| H1 | At a fixed shift ratio, removing high-importance features causes greater degradation than removing low-importance features. |
| H2 | Model-based importance (permutation, SHAP) predicts feature-removal damage better than Pearson correlation alone. |
| H3 | Redundancy-aware importance predicts vulnerability better than raw importance. |
| H4 | Training with feature masking improves robustness to unseen feature-removal combinations. |
| H5 | Lightweight adaptation approaches full-retraining performance at a fraction of its cost. |
| H6 | Feature-shift-aware uncertainty estimates can flag unreliable predictions after a critical feature disappears. |

---

# 5. Datasets — Real, Public, No Custom Construction Required

All datasets are drawn from **TabFSBench** (Cheng et al., ICML 2025), which itself sources them from OpenML and Kaggle. Acquisition is done through the official toolkit, not manual download-and-clean — this keeps preprocessing standardized and reproducible.

## 5.1 TabFSBench full dataset inventory

| Task | Dataset | Samples | Numerical features | Categorical features |
|---|---|---|---|---|
| Binary | Credit | 1,000 | 7 | 13 |
| Binary | Electricity | 45,312 | 8 | 0 |
| Binary | Heart | 918 | 6 | 5 |
| Binary | MiniBooNE | 72,998 | 50 | 0 |
| Multiclass | Iris | 150 | 4 | 0 |
| Multiclass | Penguins | 345 | 4 | 2 |
| Multiclass | Eye Movements | 10,936 | 27 | 0 |
| Multiclass | JANNIS | 83,733 | 54 | 0 |
| Regression | Abalone | 4,178 | 7 | 1 |
| Regression | Bike | 10,886 | 6 | 3 |
| Regression | Concrete | 1,031 | 8 | 0 |
| Regression | Laptop | 1,275 | 8 | 14 |

## 5.2 Core dataset suite for this project

| Dataset | Role | Why |
|---|---|---|
| **MiniBooNE** | Primary — importance, redundancy, PCA, fixed-ratio experiments | 50 numerical features, 72,998 rows: enough dimensionality for distinct high/low/random groups, and enough data for stable multi-seed statistics |
| **JANNIS** | Primary — multiclass generalization check | 54 numerical features, 83,733 rows, 4 classes: tests whether findings hold beyond binary classification |
| **Electricity** | Secondary — single-feature removal, low-dimensionality generalization check | 45,312 rows but only 8 features: too few for fixed-ratio group experiments (Gap #1 above), but useful as a "does this replicate in a low-dimensional regime" check |
| **Abalone** | Secondary — regression validation, low-dimensionality generalization check | Only 4,178 rows, 8 features: same low-dimensionality caveat, plus a smaller sample; results reported with wider confidence intervals and explicit caveats |

## 5.3 Secondary benchmark — TableShift

TableShift (Gardner et al., NeurIPS 2023) provides 15 real-world tabular classification tasks with genuine distribution shift (e.g., ASSISTments, Hospital Readmission, ICU Mortality, Diabetes, HELOC, Income, Voting). It is used **only as a control**, never as a feature-shift benchmark, to verify that whatever robustness method this project proposes is doing something specific to feature-set change and is not just a generic distribution-shift fix in disguise.

## 5.4 Acquisition instructions

```bash
git clone https://github.com/LAMDASZ-ML/TabFSBench.git
cd TabFSBench
conda create --name tabfsbench python=3.10
conda activate tabfsbench
pip install -r requirements.txt

# Example: run a feature-shift experiment and export the underlying dataset
python run_experiment.py --dataset MiniBooNE --model XGBoost --task binary --degree all --export_dataset True
```

The toolkit exposes `dataset`, `model`, `task`, and `degree` (fraction of columns removed, or `all` to sweep every degree) as parameters, and datasets can be exported directly for use outside the benchmark's own runner — this is what feeds the custom experiments (B–H) in Section 6, which go beyond what `run_experiment.py` does natively.

---

# 6. Methodology — Resolved Design Decisions

## 6.1 Dataset-to-experiment mapping

| Experiment | Electricity | MiniBooNE | JANNIS | Abalone |
|---|---|---|---|---|
| A — Single-feature removal | ✅ | ✅ Primary | ✅ Primary | ✅ |
| B — Fixed-ratio (10/20/30%, high/low/random) | Secondary, caveated | ✅ Primary | ✅ Primary | Secondary, caveated |
| C — Importance measure comparison | ✅ | ✅ | ✅ | ✅ |
| D — Redundancy-aware vulnerability | Skip / report as degenerate case | ✅ Primary | ✅ Primary | Skip |
| E — Imputation comparison | ✅ | ✅ | ✅ | ✅ |
| F — Feature-masked training | ✅ | ✅ | ✅ | ✅ |
| G — Lightweight adaptation | ✅ | ✅ Primary | ✅ Primary | ✅ |
| H — Uncertainty | ✅ | ✅ | ✅ | ✅ |

## 6.2 Feature redundancy — two concrete definitions

`V_j = Importance_j × (1 − Redundancy_j)` is the candidate vulnerability score. Implement and compare both:

- **Redundancy_corr(j)** = max absolute Pearson correlation between feature *j* and any other feature. Cheap, linear-only.
- **Redundancy_MI(j)** = mutual information between feature *j* and the best-predicting remaining subset of features. Captures non-linear substitutability, more expensive.

Report which definition better predicts observed degradation — this is itself a reportable finding, not just a design choice to hide.

## 6.3 Feature-masking schema — fixed-schema protocol

Applied uniformly across Logistic Regression, Random Forest, and XGBoost so all three are directly comparable:

1. Always keep the full original column set.
2. When a feature is removed (training-time masking or test-time shift), replace its values with a sentinel (training-set median for numeric features, or a reserved out-of-range constant) **and** add a binary `<feature>_is_missing` indicator column.
3. This mirrors how a real production system would actually have to serve a request when a column vanishes upstream — you rarely get to reshape your serving schema on demand.

## 6.4 Lightweight adaptation — concrete method ladder (resolves the project's biggest open gap)

| Tier | Method | Description |
|---|---|---|
| G0 | Static baseline | Model trained on the full feature set, evaluated as-is on shifted input (sentinel + indicator scheme) |
| G1 | Feature-masked training | Trained from scratch with random feature dropout (Experiment F) |
| G2 | **Lightweight adaptation (the project's core proposed contribution)** | Take the G0 static model and, using only a small calibration sample under the *specific* observed shift, refit only the cheapest component: for XGBoost, continued/incremental boosting rounds on top of the existing ensemble; for Random Forest, reweighting/pruning affected trees; for Logistic Regression, refitting only the coefficients touching the sentinel/indicator columns (bias recalibration), with the rest frozen |
| G3 | Full retraining | Upper-bound cost/performance reference |

Report **both** performance and wall-clock/compute cost for all four tiers — this is what actually produces H5 as a testable result rather than an aspiration.

---

# 7. Full Experiment Suite

| Experiment | Question | Output |
|---|---|---|
| A — Single-feature removal | Which individual features cause the most damage when removed? | Per-feature vulnerability ranking |
| B — Fixed-ratio removal | Does importance matter independently of how many features are removed? | Degradation by ratio × importance-group |
| C — Importance measure comparison | Which of Pearson, Spearman, mutual information, permutation, SHAP, or tree importance best predicts actual damage? | Ranked comparison via Spearman/Kendall correlation with observed degradation |
| D — Redundancy-aware vulnerability | Does `V_j = Importance_j × (1 − Redundancy_j)` outperform raw importance? | Comparison against Experiment C's best raw measure |
| E — Imputation comparison | How much does recovery strategy matter (mean/median/mode/constant/KNN)? | Degradation by imputation method |
| F — Robust (feature-masked) training | Does training-time masking generalize to unseen removal patterns? | Standard vs. masked training comparison |
| G — Lightweight adaptation | Can G2 approach G3's performance at G1-level cost? | Performance-vs-cost frontier across G0–G3 |
| H — Uncertainty | Does confidence calibration degrade with feature loss, and can it be corrected? | ECE, Brier score, selective-prediction curves |

## 7.1 Ablation study

```
A0: Standard model
A1: + importance-aware feature selection
A2: + redundancy-aware vulnerability score
A3: + feature-masked training
A4: + lightweight adaptation (G2)
A5: + uncertainty/calibration layer
```

Each step isolates whether that specific component actually contributes, rather than crediting the final combined system for gains it didn't individually produce.

---

# 8. Project Structure

```
feature-shift-robustness/
├── README.md
├── requirements.txt
├── configs/
│   ├── datasets.yaml            # dataset paths, task types, feature schemas
│   └── experiments.yaml         # shift ratios, seeds, importance measures
├── data/
│   ├── raw/                     # TabFSBench-exported originals (not committed)
│   └── processed/                # cleaned, schema-locked versions
├── src/
│   ├── data/
│   │   ├── acquire.py           # wraps TabFSBench run_experiment.py / export
│   │   ├── clean.py             # missing values, duplicates, outliers, encoding
│   │   └── schema.py            # fixed-schema + sentinel + indicator logic (6.3)
│   ├── eda/
│   │   ├── distributions.py
│   │   ├── correlation_mi.py
│   │   └── pca_analysis.py
│   ├── importance/
│   │   ├── pearson_spearman.py
│   │   ├── mutual_information.py
│   │   ├── permutation.py
│   │   ├── shap_importance.py
│   │   └── tree_importance.py
│   ├── redundancy/
│   │   ├── redundancy_corr.py
│   │   └── redundancy_mi.py
│   ├── shift_engine/
│   │   ├── single_feature_removal.py     # Experiment A
│   │   ├── fixed_ratio_removal.py        # Experiment B
│   │   └── imputation_strategies.py      # Experiment E
│   ├── models/
│   │   ├── baselines.py         # LR, RF, XGBoost, optional CatBoost
│   │   ├── feature_masked_training.py    # Experiment F
│   │   └── lightweight_adaptation.py     # G0–G3, Section 6.4
│   ├── uncertainty/
│   │   ├── calibration.py       # ECE, Brier
│   │   └── selective_prediction.py       # Experiment H
│   └── evaluation/
│       ├── metrics.py           # classification + regression + robustness metrics
│       ├── statistical_tests.py # bootstrap CI, Wilcoxon signed-rank
│       └── cost_tracking.py     # wall-clock/compute logging for G0–G3
├── experiments/
│   ├── run_experiment_A.py … run_experiment_H.py
│   └── run_ablation.py
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline_results.ipynb
│   ├── 03_shift_analysis.ipynb
│   └── 04_final_results.ipynb
├── results/
│   ├── tables/
│   └── figures/
└── report/
    ├── synopsis.md
    └── final_paper/
```

---

# 9. Roadmap

## 9.1 Timeline (assuming a ~14–16 week semester)

| Weeks | Phase | Deliverable / checkpoint |
|---|---|---|
| 1–2 | Literature | Literature matrix (≥15 papers, re-confirming the novelty gap in 3.2), finalized research question |
| 2–3 | Dataset acquisition | All four core datasets + TableShift control acquired via TabFSBench toolkit; licenses confirmed; schemas locked |
| 3–5 | ML coursework pipeline | Cleaning, EDA, correlation/MI tables, PCA, baseline (clean, unshifted) model scores — **first faculty checkpoint** |
| 5–6 | Benchmark reproduction | TabFSBench feature-decrement scenarios reproduced on all four datasets |
| 6–9 | Core research experiments | Experiments A–E complete per the dataset mapping (6.1) — **mid-project checkpoint** |
| 9–11 | Proposed method | G0–G3 implemented (6.4); Experiment F complete |
| 11–13 | Validation | Multi-seed runs, bootstrap CIs, ablation (A0–A5), Wilcoxon tests |
| 13–15 | Report & paper drafting | Findings, failure cases, limitations, future work; draft paper |
| 15–16 | Buffer / final evaluation | Slide deck, live demo, Q&A prep |

## 9.2 Fallback — Minimum Viable Project (if time runs short)

- **Datasets:** MiniBooNE, JANNIS only (drop Electricity/Abalone to secondary mentions).
- **Models:** Logistic Regression, Random Forest, XGBoost.
- **Shift levels:** 10%, 20%, 30%.
- **Importance measures:** Pearson, mutual information, permutation.
- **Contribution:** the redundancy-aware vulnerability score (Experiment D) alone, without the full G0–G3 adaptation ladder.

This remains a coherent, defensible standalone study if Phase 9–11 has to be cut.

## 9.3 Statistical and compute protocol

- Minimum 5 random seeds per experimental cell; report mean ± 95% bootstrap CI.
- Paired comparisons (e.g., G1 vs. G2 on identical seeds/splits) via Wilcoxon signed-rank test.
- SHAP: `TreeExplainer` with a capped background sample (200–500 rows) for Random Forest/XGBoost on MiniBooNE/JANNIS; closed-form linear SHAP for Logistic Regression (cheap, exact — avoid Kernel SHAP).
- Cache all computed importance/redundancy values per dataset/model/seed to avoid recomputation across Experiments B–D.

## 9.4 Evaluation metrics

| Category | Metrics |
|---|---|
| Classification | Accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC |
| Regression | MAE, RMSE, R² |
| Robustness | Relative degradation, robustness ratio, worst-case degradation across shift patterns |
| Ranking | Spearman/Kendall correlation, top-k overlap |
| Calibration | ECE, Brier score |
| Efficiency | Training time, adaptation time, inference time, retraining cost |

---

# 10. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Reproducing TabFSBench without adding anything new | Fixed-ratio controls, redundancy analysis, imputation study, robust training, adaptation ladder, and uncertainty layer all go beyond TabFSBench's own reported experiments |
| Proposed adaptation method (G2) doesn't beat G1 | Not automatic failure — a rigorous negative result ("lightweight adaptation doesn't close the gap, here's where it fails") is still a publishable, honest finding |
| Scope becomes too large | Follow the priority order: EDA → baselines → TabFSBench reproduction → fixed-ratio analysis → redundancy → one mitigation tier → uncertainty (optional) |
| Novelty gap closes during the project (field moves fast) | Re-run the Phase 1 literature search once more before final report drafting (Week 13) to catch anything published mid-project |
| Low-dimensional datasets produce noisy results | Explicit statistical caveats on Electricity/Abalone findings; primary claims rest on MiniBooNE/JANNIS |

---

# 11. What This Project Will Not Do

- No custom dataset or manual annotation.
- No claim that feature shift is a completely unexplored problem — it isn't, and TabFSBench is credited as the foundation throughout.
- No presenting direct reproduction as novelty.
- No single-dataset or single-model conclusions.
- No accuracy-only evaluation — cost and calibration are reported alongside performance.
- No novelty claim finalized before the controlled experiments (B–D) actually run.

---

# 12. Final Project Specification Summary

**Title:** Feature-Shift-Aware Robustness for Tabular Machine Learning: Predicting and Mitigating Model Degradation under Feature Decrement

**Research question:** How can feature importance and redundancy be used to predict and mitigate degradation under feature decrement?

**Primary benchmark:** TabFSBench (public toolkit, OpenML/Kaggle-sourced datasets)

**Primary datasets:** MiniBooNE, JANNIS (core) · Electricity, Abalone (secondary/generalization)

**Secondary benchmark:** TableShift (distribution-shift control)

**Baseline models:** Logistic Regression, Random Forest, XGBoost (+ optional CatBoost)

**Core experiments:** A–H (Section 7), with dataset mapping (6.1)

**Resolved design decisions:** redundancy metric (6.2), feature-masking schema (6.3), lightweight adaptation method ladder G0–G3 (6.4)

**Potential contribution:** A redundancy-aware feature vulnerability model, and a lightweight feature-shift-aware adaptation strategy validated against full retraining on cost and performance.

**Coursework integration:** Data cleaning → EDA → correlation/MI → feature selection → PCA → model training → evaluation.

**Research integration:** Feature shift → controlled degradation → vulnerability prediction → robustness → adaptation → statistical validation.

## Final Verdict: GO

Research-relevant, dataset-backed with real and verified public data, implementable within a standard semester timeline, compatible with a classical ML coursework structure, supported by a verified and current literature base, and narrow enough to execute while remaining broad enough for a genuine research contribution.

---

# 13. Core References

1. Cheng, Z.-J., Jia, Z., Zhou, Z., Li, Y.-F., & Guo, L.-Z. (2025). *TabFSBench: Tabular Benchmark for Feature Shifts in Open Environments*. ICML. https://proceedings.mlr.press/v267/cheng25e.html · https://github.com/LAMDASZ-ML/TabFSBench
2. Kulinski, S., Bagchi, S., & Inouye, D. I. (2020). *Feature Shift Detection: Localizing Which Features Have Shifted via Conditional Distribution Tests*. NeurIPS. https://proceedings.neurips.cc/paper_files/paper/2020/hash/e2d52448d36918c575fa79d88647ba66-Abstract.html
3. Gardner, J., Popovic, Z., & Schmidt, L. (2023). *Benchmarking Distribution Shift in Tabular Data with TableShift*. NeurIPS. https://github.com/mlfoundations/tableshift
4. Zhou, Z., Yu, K.-Y., Guo, L.-Z., & Li, Y.-F. (2025). *Fully Test-time Adaptation for Tabular Data*. AAAI. https://ojs.aaai.org/index.php/AAAI/article/view/34466
5. Cheng, Z.-J., et al. (2025). *Realistic Evaluation of TabPFN v2 in Open Environments*. https://arxiv.org/abs/2505.16226
6. Lee, J., Kang, M., & Kim, D. (2025). *MIRRAMS: Learning Robust Tabular Models under Unseen Missingness Shifts*. https://arxiv.org/abs/2507.08280
7. Eyre, B., Creager, E., Madras, D., Papyan, V., & Zemel, R. (2024). *Out of the Ordinary: Spectrally Adapting Regression for Covariate Shift*. ICML. https://proceedings.mlr.press/v235/eyre24a.html
8. Li, F., Lam, H., & Prusty, S. (2020). *Robust Importance Weighting for Covariate Shift*. AISTATS. https://proceedings.mlr.press/v108/li20b.html
9. Xu, R., Zhang, X., Shen, Z., Zhang, T., & Cui, P. (2022). *A Theoretical Analysis on Independence-driven Importance Weighting for Covariate-shift Generalization*. ICML. https://proceedings.mlr.press/v162/xu22o.html
10. Helli, K., Schnurr, D., Hollmann, N., Müller, S., & Hutter, F. (2024). *Drift-Resilient TabPFN: In-Context Learning Temporal Distribution Shifts on Tabular Data*. NeurIPS. https://arxiv.org/abs/2411.10634
