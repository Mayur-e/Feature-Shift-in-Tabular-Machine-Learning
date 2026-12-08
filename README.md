# Feature-Shift-Aware Robustness for Tabular Machine Learning

> **Note:** The accompanying research manuscript is currently unpublished and excluded from this repository. This repository provides the complete experimental notebooks, analysis scripts, evaluation results, and generated figures.

## Overview

Tabular machine learning models assume that the feature set available at deployment matches the training schema ($C_{\text{train}}$). In real-world pipelines, upstream changes—deprecated columns, offline sensors, or removed form fields—cause **feature decrement** ($C_{\text{test}} \subset C_{\text{train}}$), which is distinct from covariate shift (distribution change over the same columns) and missingness-rate shift.

This project systematically benchmarks how tabular models degrade under feature decrement, how importance and redundancy relate to vulnerability, and how lightweight mitigation strategies (feature-masked training, threshold/probability recalibration, partial refitting, and GA-based subset selection) recover performance without full retraining.

---

## Datasets & Models

### Datasets
* **Classification:** `Electricity`, `MiniBooNE`, `JANNIS`
* **Regression:** `Abalone`

*(Public benchmark datasets; preprocessed `.pkl` caches are excluded from Git and can be regenerated via `11-oct-new/Assignment_1_Data_Cleaning_EDA.ipynb`.)*

### Models Evaluated
* **Classification:** `LogisticRegression`, `NaiveBayes`, `KNN`, `DecisionTree`, `RandomForest`, `XGBoost`, `MLP`, `SVM`
* **Regression (Abalone):** `Linear`, `Ridge`, `Lasso`, `Elastic Net`, `BayesianRidge`, `SGD + Elastic Net`, `KNN`, `DecisionTree`, `RandomForest`, `XGBoost`, `MLP`

---

## Experimentation Pipeline

| Stage | Notebook(s) | Focus |
|---|---|---|
| **1. Data & Baselines** | `Assignment_1_Data_Cleaning_EDA.ipynb`<br>`Assignment_2_Model_Training_Feature_Selection.ipynb`<br>`Assignment_3_Regularization.ipynb` | Cleaning/EDA, clean baselines (`All Features`, `SelectKBest-8`, `PCA-90%var`), and L1/L2/ElasticNet regularization sweeps |
| **2. Feature Decrement** | `Assignment_4_Classification_Evaluation.ipynb`<br>`Final_C1_Fixed_Ratio_Full.ipynb` | Single-feature removal & fixed-ratio group removal (10%, 20%, 30% high-importance vs. random vs. low-importance) |
| **3. Redundancy & Clustering** | `Assignment_5_Clustering.ipynb`<br>`Final_C2_Redundancy_MI_GroupAware.ipynb` | Feature/row clustering, label-free shift signals (cluster reassignment & distortion), and group-aware removal |
| **4. Mitigation & Calibration** | `Final_C3_Feature_Masked_Training.ipynb`<br>`Final_C4_Lightweight_Adaptation.ipynb`<br>`Final_C6_Calibration_ECE_Brier.ipynb` | Uniform & importance-weighted feature masking, lightweight adaptation (`Static + re-calibration`, `Partial refit`, `Partial refit + re-calibration`), and ECE/Brier calibration |
| **5. Subset Search & Policies** | `Assignment_6_RL_and_Genetic_Algorithms.ipynb`<br>`Final_C5_GA_v2.ipynb` | GA v1 / GA v2 (external-loss fitness) robust feature subset selection & RL policy comparison for retrain/adapt decisions |

---

## Key Results

### 1. Clean Baselines (`All Features`)
* **Electricity:** `RandomForest` `90.9%` accuracy (`0.907` macro-F1), `XGBoost` `90.4%` accuracy (`0.902` macro-F1)
* **MiniBooNE:** `MLP` `94.0%` accuracy (`0.940` macro-F1), `XGBoost` `94.0%` (`0.940` macro-F1), `RandomForest` `93.2%`
* **JANNIS:** `XGBoost` `71.5%` accuracy (`0.553` macro-F1), `MLP` `69.5%`, `RandomForest` `69.4%`
* **Abalone (Regression):** `MLP` `RMSE 2.118` (`R² 0.586`), `KNN` `RMSE 2.189` (`R² 0.557`), `Linear` `RMSE 2.201` (`R² 0.553`)

### 2. Impact of Feature Decrement
* **Single-Feature Removal (`Electricity`, `nswprice`):** Drops accuracy by **39.0 pts** (`XGBoost`), **22.4 pts** (`RandomForest`), **14.4 pts** (`SVM`), and **7.2 pts** (`NaiveBayes`).
* **Fixed-Ratio Removal (`MiniBooNE`, 30% removed):** Removing high-importance features drops `RandomForest` by **41.3 pts** and `XGBoost` by **41.1 pts**, compared to **5.3 pts** and **10.8 pts** for random removal.

### 3. Mitigation & Calibration Results
* **Feature-Masked Training (`MiniBooNE`, 30% high-importance removed):** Importance-weighted masking reduces accuracy drop from `40.5 → 2.7 pts` (`XGBoost`) and `28.8 → 1.7 pts` (`MLP`); uniform masking reduces `RandomForest` drop from `41.3 → 8.6 pts`.
* **Lightweight Adaptation (`MiniBooNE`):** `Partial refit + re-calibration` reaches `0.872` accuracy for `RandomForest` (**95%** of the gap recovered vs. `0.892` full retrain), while `Static + re-calibration` alone recovers **65%** (`RandomForest`) and **73%** (`XGBoost`).
* **Calibration Under Shift (`MiniBooNE`, top-10 removed):** ECE degrades from `0.045 → 0.208` (`RandomForest`), `0.029 → 0.305` (`XGBoost`), and `0.015 → 0.228` (`LogisticRegression`); recalibration restores ECE to `0.015`, `0.048`, and `0.071`, respectively.
* **GA v2 Robust Subset Selection (`MiniBooNE`):** Achieves `0.907` clean accuracy and retains `0.876`, `0.873`, and `0.867` under top-5, top-10, and top-15 global feature loss (vs. `0.815`, `0.551`, and `0.516` using all 50 features).

---

## Key Takeaways (What We Get from This Experimentation)

1. **Which features are lost matters more than how many:** Under fixed-ratio removal, losing high-importance features degrades models far more severely than losing random features, and importance scores predict accuracy drop substantially better than raw feature-loss count (`R² = 0.79 vs. 0.13` on Electricity; `0.60 vs. 0.41` on MiniBooNE; `0.57 vs. 0.28` on JANNIS).
2. **Label-free shift monitoring is viable:** Unsupervised cluster-reassignment signals track real accuracy degradation (`Spearman 0.77` on MiniBooNE, `0.60` on JANNIS), providing an early-warning indicator when deployment labels are unavailable.
3. **Training-time masking prevents catastrophic drops:** Importance-weighted feature masking during training cuts 30% high-importance feature-loss drops from `40.5 → 2.7 pts` (`XGBoost`) and `28.8 → 1.7 pts` (`MLP`) on MiniBooNE—eliminating the need for emergency retraining.
4. **Lightweight adaptation & recalibration replace most full retraining:** `Partial refit + re-calibration` recovers **95%** of full-retrain performance (`RandomForest` on MiniBooNE), and even `Static + re-calibration` alone recovers **65%–73%** of the accuracy gap while fixing severe probability miscalibration (`ECE` restored from `0.208–0.305` down to `0.015–0.048`).
5. **Redundancy-aware subset selection (GA v2) builds inherent fault tolerance:** Optimizing feature subsets against external-loss fitness yields models that degrade gracefully (`0.907 → 0.867`) even when the top-15 global features fail.

---

## Repository Structure

```text
├── 11-oct-new/                              # Final experiment & assignment notebooks
├── 21-oct/revised_paper/revised_paper/
│   ├── scripts/                             # Figure/table generation & claim verification scripts
│   ├── results/                             # CSV & JSON experiment outputs
│   └── figures/                             # Generated plots (.png / .pdf)
├── feature_shift_final_project_specification.md
├── integrated_syllabus_project_paper_roadmap.md
├── .gitignore
└── README.md
```

---

## Reproducing Results

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Mayur-e/Feature-Shift.git
   cd Feature-Shift
   ```
2. **Run notebooks:** Start with `11-oct-new/Assignment_1_Data_Cleaning_EDA.ipynb` to download and preprocess the datasets locally, then run `Assignment_2`–`Assignment_6` and `Final_C1`–`Final_C6` (or `11-oct-new/feature_shift_project_colab_final.ipynb`).
3. **Regenerate plots:**
   ```bash
   python 21-oct/revised_paper/revised_paper/scripts/gen_figs.py
   ```
