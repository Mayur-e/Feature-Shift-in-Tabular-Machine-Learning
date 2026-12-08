# Integrated Roadmap: ML Syllabus (BCE25PC02) + Research Project + Research Paper

**Program:** B.Tech Computer Engineering, Semester V, Machine Learning (Credit 3 · 2L+2P+2Other)
**Research project:** Feature-Shift-Aware Robustness for Tabular Machine Learning
**Goal of this document:** one calendar that satisfies (a) every syllabus unit and lab assignment, (b) the research project's experiment plan, and (c) a 50%-drafted research paper by the project's midpoint — using the same code and datasets wherever the syllabus allows it, instead of treating them as three separate workloads.

---

# 1. How to Read This Roadmap

Three things are running in parallel across the semester, and they deliberately share work wherever possible:

- **Syllabus (30 lecture hrs, 4 units)** — must be learned regardless; delivered by your faculty on their own schedule, mapped here to when you'll *use* each topic.
- **Lab assignments (1–7, as listed in the syllabus)** — some are generic with a prescribed Kaggle dataset (2, 3, 4, 5, 6); others are open enough to be satisfied directly by the research project (1, 7).
- **Research project + paper** — the feature-shift-robustness project from the prior specification document, now sequenced against the syllabus so every technique you're taught gets a genuine use in the project rather than sitting unused.

**Core efficiency principle:** build each modeling technique *once*, generically, inside the project codebase, then point it at whichever dataset a given lab requires. A Ridge/Lasso regression pipeline built for Abalone (project) takes minutes to re-run on the car-price dataset (Lab 3) — you are not building the same thing twice.

---

# 2. Full Syllabus-to-Project Mapping

## Unit I — Feature selection, PCA, Perceptron (7 hrs)

| Syllabus topic | Where it lands in the project |
|---|---|
| Filter methods | Experiment C — Pearson, Spearman, mutual information are all filter-based importance measures already in the plan |
| Wrapper methods | **New addition:** Recursive Feature Elimination (RFE) as an extra importance/selection method compared in Experiment C |
| PCA | EDA phase — dimensionality/redundancy visualization on MiniBooNE (50 features) and JANNIS (54 features); PCA loadings also inform the Redundancy_corr definition (Section 6.2 of the project spec) |
| Feature engineering: normalization/standardization | Data cleaning phase — required before any distance-based method (KNN imputation, K-means, SVM) |
| Perceptron / ANN intro | **New addition:** a simple MLP (multi-layer perceptron) added as a fifth baseline model alongside LR/RF/XGBoost, evaluated under feature shift like everything else |

## Unit II — Linear Regression (7 hrs)

| Syllabus topic | Where it lands in the project |
|---|---|
| Linear regression, assumptions | Baseline regression model on Abalone |
| MAE, MSE, RMSE, R², Adjusted R² | Already in the project's regression metrics (Section 9.4 of the spec) |
| Ridge, Lasso, ElasticNet | **New addition:** three regularized regression variants compared on Abalone, both in clean and feature-shifted conditions — directly tests whether regularization changes shift-robustness, a genuinely useful side-question for the paper |
| Polynomial regression | **New addition:** used as a non-linearity check on Abalone before committing to linear baselines |
| RANSAC | **New addition:** outlier-robust regression comparison — ties naturally into the redundancy/importance-under-noise discussion |

## Unit III — Classification, Ensembles, Clustering (8 hrs)

| Syllabus topic | Where it lands in the project |
|---|---|
| Logistic regression, Naive Bayes, SVM, Decision Trees | **New addition:** Naive Bayes, SVM, and a single Decision Tree added as extra baseline models on MiniBooNE/JANNIS/Electricity, extending the model coverage beyond LR/RF/XGBoost |
| Ensemble learning | Already covered — Random Forest and XGBoost are both ensembles |
| Confusion matrix, precision, recall, F-score, AUC-ROC | Already in the project's classification metrics |
| K-means, Hierarchical clustering | **New addition, methodologically meaningful:** cluster features (not samples) by their pairwise correlation/mutual-information profile to identify redundant feature groups — this directly feeds the Redundancy_MI definition in Experiment D, rather than being a bolt-on |
| Inertia, Silhouette Score, Davies-Bouldin Index | Used to validate the feature-clustering above (how well-separated are the redundant feature groups?) |
| DBSCAN (self-study) | Optional secondary clustering method for feature grouping, compared against K-means/hierarchical |

## Unit IV — Reinforcement Learning & Genetic Algorithms (8 hrs)

This is the unit least naturally connected to a tabular robustness project — handled deliberately rather than bolted on:

| Syllabus topic | Where it lands in the project |
|---|---|
| Q-learning, temporal difference learning | **Optional stretch extension:** a small Q-learning agent that learns *which* adaptation tier (G0/G1/G2/G3, from Section 6.4 of the project spec) to select given the observed shift's degree and importance profile, trading off performance against adaptation cost. State space: (shift degree, importance lost, model type). Action space: {G0, G1, G2, G3}. Reward: performance gain minus compute cost. This converts a syllabus requirement into a genuine research extension rather than a disconnected demo — but treat it as optional/Phase-11+ only if time allows (see Section 5). |
| Genetic algorithms, hypothesis space search | **New addition, directly maps to Lab Assignment 7:** a GA-based feature-selection search for the most shift-robust feature subset — i.e., search for the subset that minimizes worst-case degradation across all single-feature-removal scenarios (Experiment A), rather than just maximizing clean accuracy. This gives the GA assignment a genuine research purpose instead of being a generic optimizer demo. |
| Genetic programming (self-study) | Not used in the project — cover for exam purposes only |

## Lab Assignments — What's Reused vs. What's Separate

| Lab | Prescribed dataset | Status |
|---|---|---|
| 1 — EDA on any UCI/Kaggle dataset | Open | **Fully satisfied by the project** — run this directly on MiniBooNE or JANNIS; it's the same EDA phase the project needs anyway |
| 2 — House price regression | Kaggle: yasserh/housing-prices-dataset (prescribed) | Separate lab — but reuse the Linear/Ridge/Lasso/ElasticNet/Polynomial pipeline built for Abalone; just re-fit it on this dataset (a few hours, not a rebuild) |
| 3 — Car price regression + regularization | Kaggle: hellbuoy/car-price-prediction (prescribed) | Same reused pipeline as Lab 2 |
| 4 — Telco churn classification | Kaggle: blastchar/telco-customer-churn (prescribed) | Separate lab — reuse the classification pipeline (LR/NB/SVM/Decision Tree/RF/XGBoost + confusion matrix/ROC-AUC) built for the project's baselines |
| 5 — Customer segmentation (K-means) | Kaggle: yasserh/customer-segmentation-dataset (prescribed) | Separate lab — reuse the K-means/Elbow-method code built for the project's feature-clustering step, applied to customers instead of features |
| 6 — RL traffic-light agent | Open/simulation-based | Separate lab, not reused directly — but the Q-learning skills transfer directly to the optional adaptation-policy extension above |
| 7 — GA feature selection | Open | **Fully satisfied by the project** — this is exactly the shift-robust feature selection extension above; no separate work needed |

**Net effect: Labs 1 and 7 need no separate work at all, and Labs 2–5 reuse pipelines you're building for the project anyway** — the only genuinely separate effort is Lab 6 (RL traffic-light simulation), which is self-contained and short.

---

# 3. Integrated Week-by-Week Roadmap (16 weeks)

| Week | Syllabus (lecture) | Lab due | Project phase | Paper progress |
|---|---|---|---|---|
| 1 | Unit I begins: AI/ML/DL intro, data formats | — | Literature search begins (Section 8, Phase 1 of project spec); finalize novelty framing | Start reading-notes file (not yet drafting) |
| 2 | Unit I: feature selection (filter/wrapper), PCA | Lab 1 assigned | Dataset acquisition via TabFSBench toolkit; schema lock | — |
| 3 | Unit I: Perceptron model | **Lab 1 due** (EDA — run on MiniBooNE/JANNIS) | EDA, correlation/MI tables, PCA plots, MLP baseline added | Draft **Introduction** (motivation, problem definition, feature decrement vs. covariate/missingness shift) |
| 4 | Unit II: Linear regression, assumptions | Lab 2 assigned | Baseline models trained (clean, unshifted) — LR, NB, SVM, Decision Tree, RF, XGBoost, MLP | Draft **Related Work** — TabFSBench, feature shift detection, TableShift, MIRRAMS, FTAT (Section 3.1 of project spec) |
| 5 | Unit II: MAE/RMSE/R², Ridge/Lasso/ElasticNet, Polynomial, RANSAC | **Lab 2 due** (re-run project regression pipeline on house-price dataset) | Abalone regression track: Linear + Ridge + Lasso + ElasticNet + Polynomial + RANSAC, clean baseline | Continue Related Work |
| 6 | Unit III begins: Logistic regression, Naive Bayes, SVM, Decision Trees | Lab 3 assigned | TabFSBench feature-decrement reproduction (Experiment A — single-feature removal) on all four datasets | Draft **Problem Formulation** section (formal definition of feature decrement, notation) |
| 7 | Unit III: Ensemble learning, classification metrics | **Lab 3 due** (car-price regression + regularization) | Experiment B (fixed-ratio removal) on MiniBooNE/JANNIS; Electricity/Abalone secondary runs | Draft **Methodology** section: dataset-to-experiment mapping, redundancy definitions (6.2), masking schema (6.3) |
| 8 | Unit III: Unsupervised — K-means, Hierarchical, clustering metrics | Lab 4 assigned | Experiment C (six importance measures compared, incl. RFE) | Draft **Dataset & Experimental Setup** section — full dataset table, acquisition method, statistical protocol |
| **9** | Unit III: DBSCAN (self-study) | **Lab 4 due** (telco churn classification) | Feature-clustering step (K-means/hierarchical/DBSCAN on feature correlation matrix) feeding Redundancy_MI; Experiment D (redundancy-aware vulnerability score) | **✅ Checkpoint: ~50% of paper drafted** — Abstract, Introduction, Related Work, Problem Formulation, Methodology, Dataset/Setup should all be in a complete first draft by end of this week |
| 10 | Unit IV begins: RL — Q-learning, TD learning | Lab 5 assigned | GA-based robust feature selection (maps to Lab 7); Experiment E (imputation comparison) | Begin **Results** section skeleton (tables/figures to be filled as experiments complete) |
| 11 | Unit IV: genetic algorithms, hypothesis space search | **Lab 5 due** (customer segmentation) | Experiment F — feature-masked training | Fill in Results as they land |
| 12 | Unit IV: parallelizing GA, RL applications | Lab 6 assigned | Lightweight adaptation ladder G0–G3 implemented (Section 6.4) — this is the project's core contribution | Fill in Results |
| 13 | Unit IV: relationship to dynamic learning, genetic programming (self-study) | **Lab 6 due** (RL traffic-light agent) | Experiment G (performance-vs-cost frontier); optional Q-learning adaptation-policy extension if time allows | Draft **Discussion** — what worked, what didn't, honest negative results |
| 14 | Revision / buffer | **Lab 7 due** (GA feature selection — reuse project's robust-selection run) | Experiment H (uncertainty/calibration); ablation study A0–A5 | Finalize Results, write **Limitations & Future Work** |
| 15 | Revision / buffer | — | Multi-seed validation, bootstrap CIs, Wilcoxon tests across all experiments | Draft **Conclusion**, finalize **Abstract** |
| 16 | — | — | Final report + slide deck | Full paper complete; proofread, format, finalize references |

---

# 4. What "50% of the Paper" Means, Concretely

By the **Week 9 checkpoint**, these sections should exist as complete first drafts (not results-dependent, so they can genuinely be finished before experiments conclude):

| Section | Status by Week 9 |
|---|---|
| Abstract | Draft (will need a one-line results update later) |
| Introduction | Complete |
| Related Work | Complete |
| Problem Formulation | Complete |
| Methodology (redundancy definitions, masking schema, experiment design) | Complete |
| Dataset & Experimental Setup | Complete |
| Results | Not yet — depends on Experiments E–H, which run Weeks 10–14 |
| Discussion | Not yet |
| Limitations & Future Work | Not yet |
| Conclusion | Not yet |

This is a genuine, honest 50% — roughly half the paper's *sections*, and the half that doesn't depend on experiments that haven't run yet, so nothing is faked or written speculatively.

---

# 5. Deliverables Checklist

- [ ] Lab 1 (EDA) — satisfied via project EDA on MiniBooNE/JANNIS, Week 3
- [ ] Lab 2 (house price regression) — reused pipeline, Week 5
- [ ] Lab 3 (car price + regularization) — reused pipeline, Week 7
- [ ] Lab 4 (telco churn classification) — reused pipeline, Week 9
- [ ] Lab 5 (customer segmentation) — reused clustering code, Week 11
- [ ] Lab 6 (RL traffic-light agent) — standalone, Week 13
- [ ] Lab 7 (GA feature selection) — satisfied via project's robust-selection experiment, Week 14
- [ ] Project baselines (LR, NB, SVM, Decision Tree, RF, XGBoost, MLP) — Week 4
- [ ] Regression track (Linear, Ridge, Lasso, ElasticNet, Polynomial, RANSAC on Abalone) — Week 5
- [ ] Experiments A–H — Weeks 6–14 (see table)
- [ ] Feature-clustering step (K-means/Hierarchical/DBSCAN) — Week 9
- [ ] GA-based robust feature selection — Week 10
- [ ] Optional RL adaptation-policy extension — Week 12–13, only if ahead of schedule
- [ ] 50% paper draft (Abstract–Dataset/Setup) — Week 9
- [ ] 100% paper draft — Week 16
- [ ] Faculty checkpoints — Weeks 5, 9, 13 align naturally with FA1/FA2/SA evaluation windows

---

This roadmap assumes the ~16-week structure and dataset/model plan from the project's final specification document. If your faculty's actual unit delivery schedule differs from the 7/7/8/8-hour pacing assumed here, shift the "Syllabus" and "Lab due" columns accordingly — the project-phase and paper columns are independent of exact lecture timing and can stay fixed to this week count.
