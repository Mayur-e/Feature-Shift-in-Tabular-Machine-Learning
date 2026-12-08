import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R = 'results/'; O = 'figs_new/'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5, 'axes.linewidth': 0.6, 'lines.linewidth': 1.1, 'lines.markersize': 3.5,
                     'axes.grid': True, 'grid.linewidth': 0.3, 'grid.alpha': 0.5, 'figure.dpi': 150, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
                     'pdf.fonttype': 42, 'mathtext.fontset': 'stix'})
GC = {'high': '#B03A2E', 'random': '#7F8C8D', 'low': '#1E8449'}
DC = {'Electricity': '#1F77B4', 'MiniBooNE': '#E67E22', 'JANNIS': '#8E44AD'}
W2, W1 = 7.1, 3.45
def save(fig, name): fig.savefig(O + name + '.pdf'); plt.close(fig); print('saved', name)
def lab(ax, s): ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight='bold', ha='right')

# ---- F-single: Electricity single-feature removal heatmaps (Assignment 4)
s = pd.read_csv(R + 'a4_single_removal_metrics.csv'); e = s[(s.dataset == 'Electricity') & (s.removed != '(none)')]
order = ['LogisticRegression', 'NaiveBayes', 'SVM', 'DecisionTree', 'Bagging', 'RandomForest', 'AdaBoost', 'XGBoost', 'SoftVoting(LR+RF+XGB)']
short = {'LogisticRegression': 'LR', 'NaiveBayes': 'NB', 'SVM': 'SVM', 'DecisionTree': 'DT', 'Bagging': 'Bagging', 'RandomForest': 'RF', 'AdaBoost': 'AdaBoost', 'XGBoost': 'XGB', 'SoftVoting(LR+RF+XGB)': 'Voting'}
feats = list(e.groupby('removed').d_accuracy.mean().sort_values(ascending=False).index)
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55))
for ax, col, t in zip(axes, ['d_accuracy', 'd_auc'], ['Accuracy drop (points)', 'AUC-ROC drop (points)']):
    P = e.pivot(index='model', columns='removed', values=col).loc[order, feats] * 100
    im = ax.imshow(P.values, cmap='Reds', vmin=0, vmax=max(40, P.values.max()), aspect='auto')
    ax.set_xticks(range(len(feats))); ax.set_xticklabels(feats, rotation=35, ha='right'); ax.set_yticks(range(len(order))); ax.set_yticklabels([short[m] for m in order]); ax.grid(False)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]): ax.text(j, i, f'{int(round(P.values[i, j])) + 0:d}', ha='center', va='center', fontsize=5.8, color='white' if P.values[i, j] > 22 else 'black')
    ax.set_title(t); plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
lab(axes[0], '(a)'); lab(axes[1], '(b)'); fig.tight_layout(); save(fig, 'f_electricity_single_removal')

# ---- F-fixed-ratio (Assignment 4: RF & XGBoost)
f = pd.read_csv(R + 'a4_fixed_ratio_metrics.csv')
fig, axes = plt.subplots(1, 4, figsize=(W2, 2.0), sharex=True)
for ax, (ds, met, t) in zip(axes, [('MiniBooNE', 'd_accuracy', 'accuracy'), ('MiniBooNE', 'd_auc', 'AUC-ROC'), ('JANNIS', 'd_accuracy', 'accuracy'), ('JANNIS', 'd_auc', 'macro AUC-ROC')]):
    for mdl, ls, mk in [('RandomForest', '-', 'o'), ('XGBoost', '--', 's')]:
        for g in ['high', 'random', 'low']:
            q = f[(f.dataset == ds) & (f.model == mdl) & (f.group == g)].sort_values('ratio'); ax.plot(q.ratio * 100, q[met] * 100, ls=ls, marker=mk, color=GC[g])
    ax.set_title(f'{ds}: {t}'); ax.set_xticks([10, 20, 30]); ax.set_xlabel('features removed (%)')
axes[0].set_ylabel('drop (points)')
h = [Line2D([], [], color=GC[g], label=g) for g in GC] + [Line2D([], [], color='k', ls='-', marker='o', label='RF'), Line2D([], [], color='k', ls='--', marker='s', label='XGBoost')]
fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.07)); fig.tight_layout(); save(fig, 'f_fixed_ratio_a4')

# ---- F-all-models (C1): 20% removal, mean +- s.d. over 3 seeds
c = pd.read_csv(R + 'c1_fixed_ratio_summary.csv'); mo = ['LogisticRegression', 'NaiveBayes', 'KNN', 'SVM', 'DecisionTree', 'RandomForest', 'XGBoost', 'MLP']
sh2 = {'LogisticRegression': 'LR', 'NaiveBayes': 'NB', 'KNN': 'KNN', 'SVM': 'SVM', 'DecisionTree': 'DT', 'RandomForest': 'RF', 'XGBoost': 'XGB', 'MLP': 'MLP'}
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True); x = np.arange(len(mo)); w = 0.27
for ax, ds in zip(axes, ['MiniBooNE', 'JANNIS']):
    q = c[(c.dataset == ds) & (c.ratio == 0.2)]
    for i, g in enumerate(['high', 'random', 'low']):
        r = q[q.group == g].set_index('model').loc[mo]; ax.bar(x + (i - 1) * w, r['mean'], w, yerr=r['std'], color=GC[g], label=g, error_kw={'lw': 0.6, 'capsize': 1.5})
    ax.set_xticks(x); ax.set_xticklabels([sh2[m] for m in mo]); ax.set_title(f'{ds}'); ax.axhline(0, color='k', lw=0.5)
axes[0].set_ylabel('accuracy drop (points)'); axes[0].legend(title='removed group', ncol=3, loc='upper center'); lab(axes[0], '(a)'); lab(axes[1], '(b)'); fig.tight_layout(); save(fig, 'f_fixed_ratio_all_models')

# ---- F-importance vs drop (Assignment 4, Part D)
p = pd.read_csv(R + 'a4_prediction_samples.csv'); ps = pd.read_csv(R + 'a4_prediction_summary.csv'); ps = ps[ps.target == 'd_accuracy'].set_index('dataset')
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.2)); vmax = p['count'].max()
for ax, ds in zip(axes, ['Electricity', 'MiniBooNE', 'JANNIS']):
    q = p[p.dataset == ds]; sc = ax.scatter(q.imp_sum, q.d_accuracy * 100, c=q['count'], cmap='viridis', s=9, vmin=1, vmax=vmax, linewidths=0)
    ax.set_title(f"{ds}  ($R^2_{{imp}}$={ps.loc[ds, 'R2_importance']:.2f}, $R^2_{{count}}$={ps.loc[ds, 'R2_count']:.2f})"); ax.set_xlabel('summed importance of removed features')
axes[0].set_ylabel('accuracy drop (points)'); cb = fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.01); cb.set_label('# removed', fontsize=7); save(fig, 'f_importance_vs_drop')

# ---- clustering curves
def elbow_k(ks, inertia):
    x = np.array(ks, float); y = np.array(inertia, float); x = (x - x.min()) / (x.max() - x.min()); y = (y - y.min()) / (y.max() - y.min())
    d = np.abs((y[-1] - y[0]) * x - (x[-1] - x[0]) * y + x[-1] * y[0] - y[-1] * x[0]); return ks[int(np.argmax(d))]
def curves(csv, name):
    m = pd.read_csv(R + csv); fig, axes = plt.subplots(1, 3, figsize=(W2, 2.0)); sel = {}
    for ds in ['Electricity', 'MiniBooNE', 'JANNIS']:
        q = m[m.dataset == ds].sort_values('k'); ks = list(q.k); ke = elbow_k(ks, q.inertia); ksil = int(q.k[q.silhouette.idxmax()]); kdb = int(q.k[q.davies_bouldin.idxmin()]); sel[ds] = (ke, ksil, kdb)
        for ax, col, kk in zip(axes, ['inertia', 'silhouette', 'davies_bouldin'], [ke, ksil, kdb]):
            y = q[col] / q[col].iloc[0] if col == 'inertia' else q[col]; ax.plot(q.k, y, marker='o', color=DC[ds], label=ds)
            ax.plot([kk], [y[q.k == kk].iloc[0]], marker='o', mfc='none', mec='k', ms=7, mew=1.0, ls='none')
    for ax, t in zip(axes, ['Inertia (relative to $k$=2)', 'Silhouette score (higher is better)', 'Davies–Bouldin index (lower is better)']): ax.set_title(t); ax.set_xlabel('number of clusters $k$')
    axes[0].legend(); lab(axes[0], '(a)'); lab(axes[1], '(b)'); lab(axes[2], '(c)'); fig.tight_layout(); save(fig, name); return sel
sel_f = curves('a5_feature_kmeans_metrics.csv', 'f_feature_cluster_curves'); sel_r = curves('a5_row_kmeans_metrics.csv', 'f_row_cluster_curves')
json.dump({'feature': sel_f, 'row': sel_r}, open('results/_selected_k.json', 'w')); print(sel_f, sel_r)

# ---- regimes + label-free (Assignment 5)
sg = pd.read_csv(R + 'a5_segment_profiles.csv'); lf = pd.read_csv(R + 'a5_label_free_signal.csv')
fig, axes = plt.subplots(2, 3, figsize=(W2, 4.2), constrained_layout=True)
for j, ds in enumerate(['Electricity', 'MiniBooNE', 'JANNIS']):
    q = sg[sg.dataset == ds]; x = np.arange(len(q)); ax = axes[0, j]
    ax.bar(x - 0.2, q.drop_top1_pts, 0.4, color='#2C7FB8', label='top-1 feature removed'); ax.bar(x + 0.2, q.drop_top20pct_pts, 0.4, color='#B03A2E', label='top-20% removed')
    ax.set_xticks(x); ax.set_xticklabels([f'R{c}\n({s:.0f}%)' for c, s in zip(q.cluster, q.share_pct)]); ax.set_title(f'{ds}: damage by regime'); ax.set_xlabel('regime (share of rows)')
    ax = axes[1, j]; g = lf[lf.dataset == ds]; sc = ax.scatter(g.reassign_rate * 100, g.acc_drop_pts, c=g.k_removed, cmap='viridis', s=9, linewidths=0)
    ax.set_xlabel('rows changing cluster (%)'); ax.set_title(ds)
axes[0, 0].set_ylabel('accuracy drop (points)'); axes[1, 0].set_ylabel('accuracy drop (points)'); axes[0, 0].legend(loc='upper left', fontsize=5.8)
cb = fig.colorbar(sc, ax=axes[1, :], fraction=0.02, pad=0.01); cb.set_label('# features removed', fontsize=7)
for ax, t in zip([axes[0, 0], axes[1, 0]], ['(a–c)', '(d–f)']): ax.text(-0.17, 1.12, t, transform=ax.transAxes, fontsize=8, fontweight='bold')
save(fig, 'f_regimes_label_free')

# ---- group removal (Assignment 5)
g = pd.read_csv(R + 'a5_group_removal.csv'); fig, axes = plt.subplots(1, 3, figsize=(W2, 2.1), sharey=False)
for ax, ds in zip(axes, ['Electricity', 'MiniBooNE', 'JANNIS']):
    q = g[g.dataset == ds].reset_index(drop=True); x = np.arange(len(q)); w = 0.27
    ax.bar(x - w, q.worst_single_member_pts, w, color='#2C7FB8', label='worst single member'); ax.bar(x, q.whole_group_pts, w, color='#B03A2E', label='whole group'); ax.bar(x + w, q.random_same_size_pts, w, color='#7F8C8D', label='random, same size')
    ax.set_xticks(x); ax.set_xticklabels([f'g{int(r.group)}\n(n={int(r["size"])})' for _, r in q.iterrows()]); ax.set_title(ds)
axes[0].set_ylabel('accuracy drop (points)'); axes[0].legend(fontsize=5.8); fig.tight_layout(); save(fig, 'f_group_removal')

# ---- RL + GA (curves re-captured from the original configuration)
cj = 'results/a6_curves.json'
if os.path.exists(cj):
    J = json.load(open(cj)); pol = pd.read_csv(R + 'a6_policy_comparison.csv').rename(columns={'Unnamed: 0': 'policy'})
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3), gridspec_kw={'width_ratios': [1, 1.15]})
    for key, lb, col in [('curve_q', 'Q-learning', '#B03A2E'), ('curve_s', 'SARSA', '#2C7FB8')]: axes[0].plot(pd.Series(J[key]).rolling(200, min_periods=1).mean(), label=lb, color=col)
    axes[0].axhline(pol[pol.policy.str.startswith('Retrain')].discounted_return.iloc[0], color='k', ls='--', lw=0.8, label='best fixed policy'); axes[0].set_xlabel('training episode'); axes[0].set_ylabel('discounted return (200-episode mean)'); axes[0].legend(); axes[0].set_title('Training curves (incl. exploration)')
    pn = pol.sort_values('discounted_return'); axes[1].barh(range(len(pn)), pn.discounted_return, xerr=pn.se, color=['#B03A2E' if 'tabular' in n else '#7F8C8D' for n in pn.policy], error_kw={'lw': 0.7, 'capsize': 1.5})
    axes[1].set_yticks(range(len(pn))); axes[1].set_yticklabels(pn.policy, fontsize=6.3); axes[1].set_xlim(12.3, 13.0); axes[1].set_xlabel('discounted return (mean ± s.e., 300 episodes)'); axes[1].set_title('Policy comparison')
    lab(axes[0], '(a)'); lab(axes[1], '(b)'); fig.tight_layout(); save(fig, 'f_rl_policies')
    ga = pd.read_csv(R + 'a6_ga_final_evaluation.csv'); fig, axes = plt.subplots(1, 3, figsize=(W2, 2.25), gridspec_kw={'width_ratios': [1, 1, 1.3]})
    axes[0].plot([h[0] for h in J['ga_hist']], marker='o', label='best'); axes[0].plot([h[1] for h in J['ga_hist']], marker='s', label='population mean'); axes[0].set_xlabel('generation'); axes[0].set_ylabel('fitness'); axes[0].set_title('GA convergence'); axes[0].legend()
    for k, lb, col in [('trace_ga', 'GA', '#B03A2E'), ('trace_hc', 'hill climbing', '#2C7FB8'), ('trace_rs', 'random search', '#7F8C8D')]: axes[1].plot(J[k], label=lb, color=col)
    axes[1].set_xlabel('unique fitness evaluations'); axes[1].set_ylabel('best fitness so far'); axes[1].set_title('Search efficiency'); axes[1].legend()
    cols = ['clean', 'own_top20pct_lost', 'global_top10_lost', 'worst_single']; nm = ['GA', 'Top-k', 'SelectKBest', 'Random', 'All 50']; x = np.arange(len(cols)); w = 0.16
    for i, (_, r) in enumerate(ga.iterrows()): axes[2].bar(x + (i - 2) * w, [r[c] for c in cols], w, label=nm[i])
    axes[2].set_xticks(x); axes[2].set_xticklabels(['clean', 'own top-20%\nlost', 'global top-10\nlost', 'worst\nsingle']); axes[2].set_ylim(0.4, 1.0); axes[2].set_ylabel('held-out accuracy'); axes[2].set_title('Held-out robustness'); axes[2].legend(ncol=2, fontsize=5.6, loc='upper right')
    for a, t in zip(axes, ['(a)', '(b)', '(c)']): lab(a, t)
    fig.tight_layout(); save(fig, 'f_ga_v1')
else: print('a6_curves.json missing: RL/GA figures skipped')

# ---- feature selection / PCA comparison (Assignment 2 re-run, protocol P2)
a2 = pd.read_csv(R + 'a2_classification_results.csv'); a2['rep'] = a2.feature_set.map(lambda s: 'PCA-90%' if s.startswith('PCA') else s)
mo2 = ['LogisticRegression', 'NaiveBayes', 'KNN', 'SVM', 'DecisionTree', 'RandomForest', 'XGBoost', 'MLP']
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.2), sharey=False); x = np.arange(len(mo2)); w = 0.27
for ax, ds, ttl in zip(axes, ['Electricity', 'MiniBooNE', 'JANNIS'], ['Electricity', 'MiniBooNE', 'JANNIS']):
    q = a2[a2.dataset == ds]
    for i, (rp, col, lb) in enumerate([('All Features', '#34495E', 'all features'), ('SelectKBest-8', '#E67E22', 'SelectKBest-8'), ('PCA-90%', '#16A085', 'PCA (90% var.)')]):
        r = q[q.rep == rp].set_index('model').loc[mo2]; ax.bar(x + (i - 1) * w, r.accuracy, w, color=col, label=lb)
    ax.set_xticks(x); ax.set_xticklabels([sh2[m] for m in mo2]); ax.set_title(ttl); ax.set_ylim(0.45 if ds == 'JANNIS' else 0.7, 1.0)
axes[0].set_ylabel('test accuracy'); axes[0].legend(ncol=1, loc='lower left', fontsize=5.8)
for a, t in zip(axes, ['(a)', '(b)', '(c)']): lab(a, t)
fig.tight_layout(); save(fig, 'f_feature_selection')

# ---- combined clustering curves: (a-c) feature profiles, (d-f) rows
def curves_ax(csv, axes):
    m = pd.read_csv(R + csv)
    for ds in ['Electricity', 'MiniBooNE', 'JANNIS']:
        q = m[m.dataset == ds].sort_values('k'); ks = list(q.k); ke = elbow_k(ks, q.inertia); ksil = int(q.k[q.silhouette.idxmax()]); kdb = int(q.k[q.davies_bouldin.idxmin()])
        for ax, col, kk in zip(axes, ['inertia', 'silhouette', 'davies_bouldin'], [ke, ksil, kdb]):
            y = q[col] / q[col].iloc[0] if col == 'inertia' else q[col]; ax.plot(q.k, y, marker='o', color=DC[ds], label=ds)
            ax.plot([kk], [y[q.k == kk].iloc[0]], marker='o', mfc='none', mec='k', ms=7, mew=1.0, ls='none')
fig, axes = plt.subplots(2, 3, figsize=(W2, 3.7), constrained_layout=True)
curves_ax('a5_feature_kmeans_metrics.csv', axes[0]); curves_ax('a5_row_kmeans_metrics.csv', axes[1])
for j, t in enumerate(['Inertia (relative to $k$=2)', 'Silhouette score (higher is better)', 'Davies–Bouldin index (lower is better)']):
    axes[0, j].set_title(t); axes[1, j].set_xlabel('number of clusters $k$')
axes[0, 0].set_ylabel('feature profiles'); axes[1, 0].set_ylabel('rows (10,000 sampled)'); axes[0, 0].legend()
for ax, t in zip(axes.ravel(), ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']): lab(ax, t)
save(fig, 'f_cluster_curves')
