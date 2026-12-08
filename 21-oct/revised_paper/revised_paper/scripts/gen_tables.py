import numpy as np, pandas as pd, os
R = 'results/'; T = 'tables/'; os.makedirs(T, exist_ok=True)
def w(name, rows, spec, header, extra=''):
    s = '\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n' % (spec, header)
    for r in rows: s += (r if r.startswith('\\midrule') else r + ' \\\\') + '\n'
    s += '\\bottomrule\n\\end{tabular}\n' + extra; open(T + name + '.tex', 'w').write(s)
f1 = lambda x, d=1: f'{x:.{d}f}'.replace('-', '$-$') if abs(round(x, d)) > 0 else f'{0:.{d}f}'
def a(x, d=3): return f'{x:.{d}f}'.lstrip('0') if 0 <= x < 1 else f'{x:.{d}f}'

# clean F1/AUC (A4)
c = pd.read_csv(R + 'a4_clean_metrics.csv'); M = ['LogisticRegression', 'NaiveBayes', 'SVM', 'DecisionTree', 'Bagging', 'RandomForest', 'AdaBoost', 'XGBoost', 'SoftVoting(LR+RF+XGB)']
nm = {'LogisticRegression': 'Logistic Regression', 'NaiveBayes': 'Naive Bayes', 'SVM': 'SVM (RBF)$^{a}$', 'DecisionTree': 'Decision Tree', 'Bagging': 'Bagging', 'RandomForest': 'Random Forest', 'AdaBoost': 'AdaBoost', 'XGBoost': 'XGBoost', 'SoftVoting(LR+RF+XGB)': 'Soft voting'}
rows = []
for m in M:
    r = [nm[m]]
    for ds in ['Electricity', 'MiniBooNE', 'JANNIS']:
        q = c[(c.dataset == ds) & (c.model == m)].iloc[0]; r.append(f'{a(q.f1)} / {a(q.auc)}')
    rows.append(' & '.join(r))
w('clean_f1_auc', rows, 'lccc', 'Model & Electricity & MiniBooNE & JANNIS')

# fixed-ratio A4: RF/XGB acc drop high/random/low
f = pd.read_csv(R + 'a4_fixed_ratio_metrics.csv'); rows = []
for ds in ['MiniBooNE', 'JANNIS']:
    for mdl, n in [('RandomForest', 'Random Forest'), ('XGBoost', 'XGBoost'), ('LogisticRegression', 'Logistic Regression$^{b}$')]:
        r = [ds, n]
        for ra in [0.1, 0.2, 0.3]:
            q = f[(f.dataset == ds) & (f.model == mdl) & (f.ratio == ra)].set_index('group').d_accuracy * 100
            r.append('/'.join(f1(q[g]) for g in ['high', 'random', 'low']))
        rows.append(' & '.join(r))
w('fixed_a4', rows, 'llccc', 'Dataset & Model & 10\\% & 20\\% & 30\\%')

# full fixed ratio (C1) at 20%
s = pd.read_csv(R + 'c1_fixed_ratio_summary.csv'); mo = ['LogisticRegression', 'NaiveBayes', 'KNN', 'SVM', 'DecisionTree', 'RandomForest', 'XGBoost', 'MLP']
nm2 = {'LogisticRegression': 'Logistic Regression', 'NaiveBayes': 'Naive Bayes', 'KNN': 'KNN ($k$=15)', 'SVM': 'SVM (RBF)', 'DecisionTree': 'Decision Tree', 'RandomForest': 'Random Forest', 'XGBoost': 'XGBoost', 'MLP': 'MLP'}
rows = []
for m in mo:
    r = [nm2[m]]
    for ds in ['MiniBooNE', 'JANNIS']:
        q = s[(s.dataset == ds) & (s.model == m) & (s.ratio == 0.2)].set_index('group')['mean']; r.append('/'.join(f1(q[g]) for g in ['high', 'random', 'low']))
    rows.append(' & '.join(r))
w('fixedfull_20', rows, 'lcc', 'Model & MiniBooNE & JANNIS')
rk = pd.read_csv(R + 'c1_ranking_methods.csv'); rows = []
for _, r in rk.iterrows(): rows.append(' & '.join([r.dataset, nm2[r.model], f1(r.impurity), '--' if pd.isna(r.shap) else f1(r.shap), f1(r.permutation), f1(r.random)]))
w('rankings', rows, 'llcccc', 'Dataset & Model & Impurity & SHAP & Permutation & Random')

# predictability
ps = pd.read_csv(R + 'a4_prediction_summary.csv'); ps = ps[ps.target == 'd_accuracy']; rows = []
for _, r in ps.iterrows(): rows.append(f'{r.dataset} & {int(r.n_subsets)} & {r.R2_count:.2f} & {r.R2_importance:.2f} & {r.R2_both:.2f}')
w('predict', rows, 'lcccc', 'Dataset & Subsets & Count & Importance & Both')

# recalibration (300 labels)
rc = pd.read_csv(R + 'a4_threshold_recalibration.csv'); rc = rc[rc.n_cal == 300]; rows = []
for ds in ['MiniBooNE', 'Electricity']:
    for m, n in [('LogisticRegression', 'LR'), ('RandomForest', 'RF'), ('XGBoost', 'XGBoost')]:
        q = rc[(rc.dataset == ds) & (rc.model == m)].iloc[0]; rows.append(f'{ds} & {n} & {a(q.acc_clean)} & {a(q.acc_removed_t05)} & {a(q.acc_recalibrated)} & {a(q.acc_oracle_threshold)}')
w('recal', rows, 'llcccc', 'Data & Model & Clean & Removed & Recal. & Best')

# masked training
mt = pd.read_csv(R + 'c3_masked_training.csv'); rows = []
for ds in ['MiniBooNE', 'JANNIS']:
    for m, n in [('RandomForest', 'Random Forest'), ('XGBoost', 'XGBoost'), ('MLP', 'MLP')]:
        q = mt[(mt.dataset == ds) & (mt.model == m)].set_index('training')
        rows.append(f"{ds} & {n} & {a(q.loc['standard', 'clean'], 2)} & " + ' / '.join(f1(q.loc[t, 'high30']) for t in ['standard', 'masked-uniform', 'masked-importance']))
w('masked', rows, 'llcc', 'Dataset & Model & Clean (std.) & Top-30\\% drop: std. / uniform / imp.-wtd.')

# adaptation
ad = pd.read_csv(R + 'c4_lightweight_adaptation.csv'); cols = [('MiniBooNE', 'RandomForest', 'MB-RF'), ('MiniBooNE', 'XGBoost', 'MB-XGB'), ('JANNIS', 'RandomForest', 'JAN-RF'), ('Electricity', 'RandomForest', 'Elec-RF')]
rows = []
for st in ['Static', 'Static + re-calibration', 'Partial refit', 'Partial refit + re-calibration', 'Full retrain']:
    r = [st.replace('re-calibration', 're-cal.')]
    for ds, m, _ in cols:
        q = ad[(ad.dataset == ds) & (ad.model == m) & (ad.strategy == st)]; r.append('--' if q.empty else a(q.accuracy.iloc[0]))
    rows.append(' & '.join(r))
rows.append('\\midrule')
for lbl, fn in [('Partial-refit cost (rel.)', lambda q: a(q.rel_cost.iloc[0], 2)), ('Full-retrain time (s)', lambda q: f'{q.seconds.iloc[0]:.1f}')]:
    st = 'Partial refit' if 'Partial' in lbl else 'Full retrain'; r = [lbl]
    for ds, m, _ in cols: r.append(fn(ad[(ad.dataset == ds) & (ad.model == m) & (ad.strategy == st)]))
    rows.append(' & '.join(r))
w('adapt', rows, 'lcccc', 'Strategy & ' + ' & '.join(c[2] for c in cols))

# calibration
cl = pd.read_csv(R + 'c6_calibration.csv'); rows = []
for ds, scen in [('MiniBooNE', 'top-10 removed'), ('Electricity', 'top-2 removed'), ('JANNIS', 'top-11 removed')]:
    for m, n in [('LogisticRegression', 'LR'), ('RandomForest', 'RF'), ('XGBoost', 'XGB')]:
        g = cl[(cl.dataset == ds) & (cl.model == m)]; cl0 = g[(g.scenario == 'clean') & (g.stage == 'as-is')].iloc[0]; rm = g[(g.scenario == scen) & (g.stage == 'as-is')].iloc[0]; rc_ = g[(g.scenario == scen) & (g.stage == 'recalibrated')].iloc[0]
        rows.append(f'{ds} ({scen.split()[0].replace("top-", "top ")}) & {n} & {a(cl0.accuracy)}/{a(rm.accuracy)} & {a(cl0.ECE)}/{a(rm.ECE)}/{a(rc_.ECE)} & {a(cl0.Brier)}/{a(rm.Brier)}')
w('calibration', rows, 'llccc', 'Data (removed) & Model & Acc. (clean/rem.) & ECE (clean/rem./recal.) & Brier (clean/rem.)')

# RL
pol = pd.read_csv(R + 'a6_policy_comparison.csv').rename(columns={'Unnamed: 0': 'policy'}); rows = []
for _, r in pol.iterrows(): rows.append(f'{r.policy} & {r.discounted_return:.2f} $\\pm$ {r.se:.2f} & {a(r.mean_accuracy)} & {a(r.mean_cost)} & {r.retrains:.1f}')
w('rl', rows, 'lcccc', 'Policy & Return $\\pm$ s.e. & Mean acc. & Mean cost & Retrains/ep.')

# GA v1 and v2
g1 = pd.read_csv(R + 'a6_ga_final_evaluation.csv'); rows = []
n1 = ['GA-evolved', 'Top-$k$ by importance', '\\texttt{SelectKBest}', 'Random (mean of 3)', 'All 50 features']
for i, (_, r) in enumerate(g1.iterrows()): rows.append(f'{n1[i]} & {int(r.n_features)} & {a(r.clean)} & {a(r.own_top20pct_lost)} & {a(r.global_top10_lost)} & {a(r.random_20pct_lost)} & {a(r.worst_single)}')
w('ga_v1', rows, 'lcccccc', 'Subset & $|S|$ & Clean & Own-20\\% & G-10 & Rand-20\\% & Worst 1')
g2 = pd.read_csv(R + 'c5_ga_v2_final_evaluation.csv'); rows = []
for i, (_, r) in enumerate(g2.iterrows()): rows.append(f'{n1[i].replace("GA-evolved", "GA v2")} & {int(r.n_features)} & {a(r.clean)} & {a(r.own_top20)} & {a(r.global_top5_lost)} & {a(r.global_top10_lost)} & {a(r.global_top15_lost)} & {a(r.worst_single)}')
w('ga_v2', rows, 'lccccccc', 'Subset & $|S|$ & Clean & Own-20\\% & G-5 & G-10 & G-15 & Worst 1')

# row-level clustering table
rm = pd.read_csv(R + 'a5_row_kmeans_metrics.csv'); wd = pd.read_csv(R + 'a5_row_kmeans_vs_ward.csv'); rows = []
for ds in ['Electricity', 'MiniBooNE', 'JANNIS']:
    q = rm[(rm.dataset == ds) & (rm.k == 5)].iloc[0]; v = wd[wd.dataset == ds].iloc[0]
    rows.append(f'{ds} & {q.inertia:,.0f} & {q.silhouette:.3f} & {q.davies_bouldin:.3f} & {v.sil_kmeans:.3f} / {v.sil_ward:.3f} & {v.dbi_kmeans:.3f} / {v.dbi_ward:.3f} & {v.ARI_kmeans_vs_ward:.2f}'.replace(',', '{,}'))
w('row_cluster', rows, 'lccccccc'.replace('lccccccc', 'lcccccc'), 'Dataset & Inertia & Sil. & DB & Sil. (KM / Ward) & DB (KM / Ward) & ARI')

# vulnerability scores (A5 protocol and C2 protocol)
va = pd.read_csv(R + 'a5_vulnerability_spearman.csv', index_col=0); vc = pd.read_csv(R + 'c2_vulnerability_spearman.csv'); rows = []
for ds in ['Electricity', 'MiniBooNE', 'JANNIS']: rows.append(f'A5 & {ds} & single & {va.loc[ds, "importance"]:.2f} & {va.loc[ds, "V"]:.2f} & -- & --')
rows.append('\\midrule')
for ds in ['Electricity', 'MiniBooNE', 'JANNIS']:
    for t in ['single_drop', 'stress_drop']:
        q = vc[(vc.dataset == ds) & (vc.target == t)].iloc[0]; rows.append(f'C2 & {ds} & {t.split("_")[0]} & {q.importance:.2f} & {q.V_corr:.2f} & {q.V_R2:.2f} & {q.V_MI:.2f}'.replace('-', '$-$') if False else f'C2 & {ds} & {t.split("_")[0]} & {q.importance:.2f} & {q.V_corr:.2f} & {q.V_R2:.2f} & {q.V_MI:.2f}')
rows = [r.replace(' -0.', ' $-$0.').replace('& -0.', '& $-$0.') for r in rows]
w('vulnerability', rows, 'llcccccc'.replace('cccccc', 'ccccc')[:8], 'Protocol & Dataset & Target & Imp. & $V_{corr}$ & $V_{R^2}$ & $V_{MI}$')
print(open(T + 'vulnerability.tex').read())
for fn in sorted(os.listdir(T)): print('wrote', fn)
