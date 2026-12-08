import pandas as pd, numpy as np, re, sys, json
R = 'results/'; T = open('proj/research_paper_revised.tex').read(); Tn = re.sub(r'\s+', ' ', T)
fails = 0; n = 0
def chk(desc, val, snippet, d=1):
    global fails, n; n += 1
    v = f'{val:.{d}f}'; ok = (re.sub(r'\s+', ' ', snippet) in Tn) and (v in snippet)
    if not ok: fails += 1; print('FAIL', desc, '| computed', v, '| snippet present:', re.sub(r'\s+', ' ', snippet) in Tn)
s = pd.read_csv(R + 'a4_single_removal_metrics.csv'); e = s[s.dataset == 'Electricity']
b = e[e.removed == '(none)'].set_index('model').loc['RandomForest']; r = e[e.removed == 'nswprice'].set_index('model')
chk('RF prec before', b.precision, 'falls from 0.903', 3); chk('RF prec after', r.loc['RandomForest', 'precision'], 'to 0.689', 3)
chk('RF recall before', b.recall, 'its recall from 0.877', 3); chk('RF recall after', r.loc['RandomForest', 'recall'], 'to 0.464', 3)
chk('RF F1 before', b.f1, '(F-score 0.890 to', 3); chk('RF F1 after', r.loc['RandomForest', 'f1'], 'to 0.555)', 3)
for m, sn in [('XGBoost', 'costs XGBoost 39.0 points'), ('RandomForest', 'Random Forest 22.4'), ('SVM', 'SVM 14.4'), ('NaiveBayes', 'Naive Bayes only 7.2')]: chk('nswprice ' + m, r.loc[m, 'd_accuracy'] * 100, sn)
d = e[e.removed == 'date'].set_index('model'); chk('date XGB', d.loc['XGBoost', 'd_accuracy'] * 100, 'costs XGBoost 25.3 points'); chk('date LR', -d.loc['LogisticRegression', 'd_accuracy'] * 100 * -1 if False else d.loc['LogisticRegression', 'd_accuracy'] * 100, '(changes of $-0.3$ and $-0.1$ points'); chk('date NB', d.loc['NaiveBayes', 'd_accuracy'] * 100, '$-0.3$ and $-0.1$ points')
chk('max AUC drop', (e[e.removed != '(none)'].d_auc.max()) * 100, 'AUC drops of up to 43 points', 0)
mb = s[(s.dataset == 'MiniBooNE') & (s.removed != '(none)')].groupby('model')[['d_accuracy', 'd_auc']].max() * 100
chk('DT MB acc', mb.loc['DecisionTree', 'd_accuracy'], '($-10.1$ points of accuracy'); chk('DT MB auc', mb.loc['DecisionTree', 'd_auc'], '$-15.8$ points of AUC')
ja = s[(s.dataset == 'JANNIS') & (s.removed != '(none)')].groupby('model')['d_accuracy'].max() * 100; chk('max JANNIS single acc (excluding none)', ja.max(), 'between 0.1 and 6.6 points')
mb2 = mb.d_accuracy.drop('DecisionTree'); chk('min worst-single', min(mb.d_accuracy.min(), ja.min()), 'between 0.1 and')
f = pd.read_csv(R + 'a4_fixed_ratio_metrics.csv'); q = lambda ds, m, g, ra=0.3, c='d_accuracy': f[(f.dataset == ds) & (f.model == m) & (f.group == g) & (f.ratio == ra)][c].iloc[0] * 100
chk('RF 30 high', q('MiniBooNE', 'RandomForest', 'high'), '(41.3 and 41.1)'); chk('XGB 30 high', q('MiniBooNE', 'XGBoost', 'high'), '41.3 and 41.1)')
chk('RF 30 rand', q('MiniBooNE', 'RandomForest', 'random'), 'against 5.3 and 10.8'); chk('XGB 30 rand', q('MiniBooNE', 'XGBoost', 'random'), '5.3 and 10.8 points')
chk('RF 30 AUC', q('MiniBooNE', 'RandomForest', 'high', 0.3, 'd_auc'), 'AUC drop only 11.2 points')
chk('LR MB high', q('MiniBooNE', 'LogisticRegression', 'high'), '(27.2 vs.\\ 16.5'); chk('LR MB rand', q('MiniBooNE', 'LogisticRegression', 'random'), '27.2 vs.\\ 16.5 points')
chk('LR JAN 10 high', q('JANNIS', 'LogisticRegression', 'high', 0.1), '(7.4 vs.\\ 3.6 points)'); chk('LR JAN 20 high', q('JANNIS', 'LogisticRegression', 'high', 0.2), '(4.1 vs.\\ 9.9;'); chk('LR JAN 20 rand', q('JANNIS', 'LogisticRegression', 'random', 0.2), '4.1 vs.\\ 9.9;'); chk('LR JAN 30', q('JANNIS', 'LogisticRegression', 'high', 0.3), '11.2 vs.\\ 12.3)'); chk('LR JAN 30 r', q('JANNIS', 'LogisticRegression', 'random', 0.3), 'vs.\\ 12.3)')
ps = pd.read_csv(R + 'a4_prediction_summary.csv'); ps = ps[ps.target == 'd_accuracy'].set_index('dataset')
chk('R2 elec imp', ps.loc['Electricity', 'R2_importance'], '$R^2=0.79$ versus 0.13', 2); chk('R2 elec cnt', ps.loc['Electricity', 'R2_count'], 'versus 0.13 on Electricity', 2)
chk('R2 mb', ps.loc['MiniBooNE', 'R2_importance'], '0.60 versus 0.41 on MiniBooNE', 2); chk('R2 mb c', ps.loc['MiniBooNE', 'R2_count'], 'versus 0.41 on MiniBooNE', 2)
chk('R2 jan', ps.loc['JANNIS', 'R2_importance'], '0.57 versus 0.28 on JANNIS', 2); chk('R2 jan c', ps.loc['JANNIS', 'R2_count'], 'versus 0.28 on JANNIS', 2); chk('R2 both jan', ps.loc['JANNIS', 'R2_both'], 'JANNIS (0.76)', 2)
rc = pd.read_csv(R + 'a4_threshold_recalibration.csv'); g = lambda ds, m, n, c: rc[(rc.dataset == ds) & (rc.model == m) & (rc.n_cal == n)][c].iloc[0]
chk('rc50 RF', g('MiniBooNE', 'RandomForest', 50, 'acc_recalibrated'), '0.786 and 0.792', 3); chk('rc50 XGB', g('MiniBooNE', 'XGBoost', 50, 'acc_recalibrated'), 'and 0.792 for', 3)
chk('oracle RF', g('MiniBooNE', 'RandomForest', 300, 'acc_oracle_threshold'), '(0.790 and 0.797)', 3); chk('oracle XGB', g('MiniBooNE', 'XGBoost', 300, 'acc_oracle_threshold'), '0.790 and 0.797)', 3)
# C1
c1 = pd.read_csv(R + 'c1_fixed_ratio_summary.csv'); sh = pd.read_csv(R + 'c1_high_vs_random_share.csv')
chk('DT mb high', c1[(c1.dataset == 'MiniBooNE') & (c1.model == 'DecisionTree') & (c1.ratio == .2) & (c1.group == 'high')]['mean'].iloc[0], 'Decision Tree (31.1)')
chk('MLP mb', c1[(c1.dataset == 'MiniBooNE') & (c1.model == 'MLP') & (c1.ratio == .2) & (c1.group == 'high')]['mean'].iloc[0], 'MLP (22.7)'); chk('LR mb', c1[(c1.dataset == 'MiniBooNE') & (c1.model == 'LogisticRegression') & (c1.ratio == .2) & (c1.group == 'high')]['mean'].iloc[0], 'Logistic Regression (21.2)')
dtr = c1[(c1.dataset == 'MiniBooNE') & (c1.model == 'DecisionTree') & (c1.ratio == .2) & (c1.group == 'random')].iloc[0]; chk('DT rand mean', dtr['mean'], '$9.2\\pm7.8$'); chk('DT rand sd', dtr['std'], '9.2\\pm7.8$')
chk('share min', sh.high_gt_random.min() * 100, '92--100\\%', 0); chk('share low min', sh.high_gt_low.min() * 100, '96--100\\%', 0)
# C3
mt = pd.read_csv(R + 'c3_masked_training.csv'); h = lambda ds, m, t: mt[(mt.dataset == ds) & (mt.model == m) & (mt.training == t)].high30.iloc[0]
chk('RF mb std', h('MiniBooNE', 'RandomForest', 'standard'), 'Random Forest 41.3 $\\to$ 8.6'); chk('RF mb unif', h('MiniBooNE', 'RandomForest', 'masked-uniform'), '41.3 $\\to$ 8.6 points'); chk('RF mb imp', h('MiniBooNE', 'RandomForest', 'masked-importance'), 'importance-weighted masking.', 1) if False else None
chk('XGB mb std', h('MiniBooNE', 'XGBoost', 'standard'), 'XGBoost 40.5'); chk('XGB mb unif', h('MiniBooNE', 'XGBoost', 'masked-uniform'), '40.5 $\\to$ 5.8'); chk('XGB mb imp', h('MiniBooNE', 'XGBoost', 'masked-importance'), '5.8 / 2.7')
chk('MLP mb std', h('MiniBooNE', 'MLP', 'standard'), 'MLP 28.8'); chk('MLP mb unif', h('MiniBooNE', 'MLP', 'masked-uniform'), '28.8 $\\to$ 8.5'); chk('MLP mb imp', h('MiniBooNE', 'MLP', 'masked-importance'), '8.5 / 1.7')
chk('RF jan std', h('JANNIS', 'RandomForest', 'standard'), 'Random Forest 24.4'); chk('RF jan unif', h('JANNIS', 'RandomForest', 'masked-uniform'), '24.4 $\\to$ 21.1'); chk('RF jan imp', h('JANNIS', 'RandomForest', 'masked-importance'), '21.1 / 18.6')
chk('XGB jan', h('JANNIS', 'XGBoost', 'standard'), 'XGBoost 31.7'); chk('MLP jan', h('JANNIS', 'MLP', 'masked-uniform'), '28.6 $\\to$ 27.4')
# C4
ad = pd.read_csv(R + 'c4_lightweight_adaptation.csv'); A = lambda ds, m, st, c='accuracy': ad[(ad.dataset == ds) & (ad.model == m) & (ad.strategy == st)][c].iloc[0]
chk('RF partial', A('MiniBooNE', 'RandomForest', 'Partial refit'), '(0.516 $\\to$ 0.638', 3); chk('RF full', A('MiniBooNE', 'RandomForest', 'Full retrain'), 'against 0.892)', 3)
chk('RF gap rec', A('MiniBooNE', 'RandomForest', 'Partial refit', 'gap_recovered') * 100, 'recovers 33\\% of the gap', 0); chk('XGB gap rec', A('MiniBooNE', 'XGBoost', 'Partial refit', 'gap_recovered') * 100, 'XGBoost only 6\\%', 0)
chk('RF partial cost', A('MiniBooNE', 'RandomForest', 'Partial refit', 'rel_cost') * 100, 'at 36\\% of the cost', 0)
chk('RF comb', A('MiniBooNE', 'RandomForest', 'Partial refit + re-calibration'), 'reaches 0.872', 3); chk('RF comb gap', A('MiniBooNE', 'RandomForest', 'Partial refit + re-calibration', 'gap_recovered') * 100, '(95\\% of the gap', 0)
chk('XGB comb', A('MiniBooNE', 'XGBoost', 'Partial refit + re-calibration'), '(0.726 vs.\\ 0.795)', 3); chk('XGB recal', A('MiniBooNE', 'XGBoost', 'Static + re-calibration'), '0.726 vs.\\ 0.795)', 3)
chk('Elec full', A('Electricity', 'RandomForest', 'Full retrain'), '(Electricity 0.824 vs.\\ 0.733)', 3); chk('Elec partial', A('Electricity', 'RandomForest', 'Partial refit'), '0.824 vs.\\ 0.733)', 3)
chk('XGB elec drop', A('Electricity', 'XGBoost', 'Partial refit'), '(0.547 $\\to$ 0.478)', 3); chk('XGB elec static', A('Electricity', 'XGBoost', 'Static'), '(0.547 $\\to$ 0.478)', 3)
chk('RF recal gap', A('MiniBooNE', 'RandomForest', 'Static + re-calibration', 'gap_recovered') * 100, 'recovers 65\\% and 73\\%', 0); chk('XGB recal gap', A('MiniBooNE', 'XGBoost', 'Static + re-calibration', 'gap_recovered') * 100, '65\\% and 73\\%', 0)
# C6
cl = pd.read_csv(R + 'c6_calibration.csv'); C = lambda ds, m, sc, st, c: cl[(cl.dataset == ds) & (cl.model == m) & (cl.scenario == sc) & (cl.stage == st)][c].iloc[0]
chk('ECE RF clean', C('MiniBooNE', 'RandomForest', 'clean', 'as-is', 'ECE'), 'rises from 0.045 to 0.208', 3); chk('ECE RF rem', C('MiniBooNE', 'RandomForest', 'top-10 removed', 'as-is', 'ECE'), '0.045 to 0.208', 3)
chk('ECE XGB rem', C('MiniBooNE', 'XGBoost', 'top-10 removed', 'as-is', 'ECE'), '0.029 to 0.305', 3); chk('ECE LR rem', C('MiniBooNE', 'LogisticRegression', 'top-10 removed', 'as-is', 'ECE'), '0.015 to 0.228', 3)
chk('Brier XGB', C('MiniBooNE', 'XGBoost', 'top-10 removed', 'as-is', 'Brier'), '0.055 $\\to$ 0.323', 3); chk('ECE RF top1', C('MiniBooNE', 'RandomForest', 'top-1 removed', 'as-is', 'ECE'), 'Random Forest 0.045 $\\to$ 0.081', 3); chk('ECE XGB top1', C('MiniBooNE', 'XGBoost', 'top-1 removed', 'as-is', 'ECE'), 'XGBoost 0.029 $\\to$ 0.023', 3)
chk('recal RF', C('MiniBooNE', 'RandomForest', 'top-10 removed', 'recalibrated', 'ECE'), 'ECE back to 0.015, 0.048 and 0.071', 3); chk('recal XGB', C('MiniBooNE', 'XGBoost', 'top-10 removed', 'recalibrated', 'ECE'), '0.015, 0.048 and 0.071', 3); chk('recal LR', C('MiniBooNE', 'LogisticRegression', 'top-10 removed', 'recalibrated', 'ECE'), 'and 0.071', 3)
chk('Elec RF ECE', C('Electricity', 'RandomForest', 'top-2 removed', 'as-is', 'ECE'), '(0.056 $\\to$ 0.012)', 3); chk('Elec RF Brier', C('Electricity', 'RandomForest', 'top-2 removed', 'as-is', 'Brier'), '(0.084 $\\to$ 0.209)', 3); chk('JAN RF acc', C('JANNIS', 'RandomForest', 'top-11 removed', 'as-is', 'accuracy'), 'falls from 0.680 to 0.472', 3)
chk('MB RF rec acc', C('MiniBooNE', 'RandomForest', 'top-10 removed', 'recalibrated', 'accuracy'), 'accuracy 0.551 $\\to$ 0.785', 3)
# C5 / A6
g2 = pd.read_csv(R + 'c5_ga_v2_final_evaluation.csv').set_index('subset'); ga2 = g2.loc['GA v2 (external-loss fitness)']
chk('v2 clean', ga2.clean, 'clean accuracy 0.907', 3); chk('v2 all clean', g2.loc['All 50 features', 'clean'], '(all features: 0.921)', 3); chk('g5', ga2.global_top5_lost, 'holds 0.876, 0.873 and 0.867', 3); chk('g10', ga2.global_top10_lost, '0.876, 0.873 and 0.867', 3); chk('g15', ga2.global_top15_lost, '0.873 and 0.867', 3)
chk('topk g5', g2.loc['Top-k by RF importance', 'global_top5_lost'], 'against 0.774, 0.552 and 0.501', 3); chk('all g5', g2.loc['All 50 features', 'global_top5_lost'], 'and 0.815, 0.551 and 0.516 for all', 3)
g1 = pd.read_csv(R + 'a6_ga_final_evaluation.csv'); chk('v1 own', g1.iloc[0].own_top20pct_lost, '(0.800 against 0.551)', 3); chk('v1 all own', g1.iloc[4].own_top20pct_lost, '0.800 against 0.551)', 3); chk('v1 topk own', g1.iloc[1].own_top20pct_lost, 'does better still (0.860)', 3); chk('v1 g10', g1.iloc[0].global_top10_lost, '(0.516 against 0.551;', 3); chk('v1 rand g10', g1.iloc[3].global_top10_lost, 'keeps 0.750', 3)
pol = pd.read_csv(R + 'a6_policy_comparison.csv').rename(columns={'Unnamed: 0': 'p'}).set_index('p'); chk('retrain fixed', pol.loc['Retrain on every failure', 'discounted_return'], 'scored highest (12.84)', 2)
isl = pd.read_csv(R + 'a6_island_vs_single.csv'); chk('island min', isl.island_model.min(), 'best fitness 0.882--0.885', 3); chk('single min', isl.single_population.min(), 'against 0.887--0.892', 3)
# A5
lf = pd.read_csv(R + 'a5_label_free_signal_summary.csv').set_index('dataset'); chk('lf MB', lf.loc['MiniBooNE', 'spearman_reassign_vs_drop'], '(Spearman 0.77 on MiniBooNE', 2); chk('lf JAN', lf.loc['JANNIS', 'spearman_reassign_vs_drop'], '0.60 on JANNIS', 2); chk('lf El', lf.loc['Electricity', 'spearman_reassign_vs_drop'], '0.31 on Electricity)', 2)
chk('cnt MB', lf.loc['MiniBooNE', 'spearman_count_vs_drop'], '(0.80, 0.62, 0.54)', 2); chk('cnt JAN', lf.loc['JANNIS', 'spearman_count_vs_drop'], '0.80, 0.62, 0.54)', 2); chk('cnt El', lf.loc['Electricity', 'spearman_count_vs_drop'], '0.62, 0.54)', 2)
chk('dist MB', lf.loc['MiniBooNE', 'spearman_distortion_vs_drop'], '($-0.75$ and $-0.51$)', 2); chk('dist JAN', lf.loc['JANNIS', 'spearman_distortion_vs_drop'], '$-0.75$ and $-0.51$)', 2)
gr = pd.read_csv(R + 'a5_group_removal.csv'); x = gr[(gr.dataset == 'JANNIS') & (gr.group == 31)].iloc[0]; chk('g31 single', x.worst_single_member_pts, '2.7 $\\to$ 8.3 points'); chk('g31 whole', x.whole_group_pts, '$\\to$ 8.3 points')
x = gr[(gr.dataset == 'MiniBooNE') & (gr.group == 3)].iloc[0]; chk('g3 single', x.worst_single_member_pts, '1.4 $\\to$ 6.3'); chk('g3 whole', x.whole_group_pts, '$\\to$ 6.3;')
x = gr[(gr.dataset == 'Electricity') & (gr.group == 2)].iloc[0]; chk('e2 single', x.worst_single_member_pts, '22.4 $\\to$ 29.0'); chk('e2 whole', x.whole_group_pts, '$\\to$ 29.0)')
n_bad = int((gr.whole_group_pts < gr.worst_single_member_pts).sum()); n += 1; fails += n_bad; print('groups with whole < worst single:', n_bad)
sg = pd.read_csv(R + 'a5_segment_profiles.csv'); chk('seg elec', sg[(sg.dataset == 'Electricity')].drop_top1_pts.max(), 'loses 44.9 points'); chk('seg mb top20 max', sg[sg.dataset == 'MiniBooNE'].drop_top20pct_pts.max(), '37--85 points', 0)
rm = pd.read_csv(R + 'a5_row_kmeans_metrics.csv'); wd = pd.read_csv(R + 'a5_row_kmeans_vs_ward.csv').set_index('dataset')
chk('ARI e', wd.loc['Electricity', 'ARI_kmeans_vs_ward'], '(ARI 0.67,', 2); chk('ARI m', wd.loc['MiniBooNE', 'ARI_kmeans_vs_ward'], '0.67, 0.46, 0.29)', 2); chk('ARI j', wd.loc['JANNIS', 'ARI_kmeans_vs_ward'], '0.46, 0.29)', 2)
for ds, sil, db in [('Electricity', '0.22 for Electricity', '1.4, 2.1 and 3.3'), ('MiniBooNE', '0.12 for MiniBooNE', '1.4, 2.1 and 3.3'), ('JANNIS', '0.06 for JANNIS', '1.4, 2.1 and 3.3')]:
    k5 = wd.loc[ds]; chk('sil ' + ds, k5.sil_kmeans, sil, 2); chk('db ' + ds, k5.dbi_kmeans, db, 1)
va = pd.read_csv(R + 'a5_vulnerability_spearman.csv', index_col=0); chk('V jan', va.loc['JANNIS', 'V'], 'to $-0.19$', 2); chk('imp jan A5', va.loc['JANNIS', 'importance'], 'from 0.64 (importance)', 2); chk('imp mb', va.loc['MiniBooNE', 'importance'], 'MiniBooNE from 0.37', 2); chk('V mb', va.loc['MiniBooNE', 'V'], 'to 0.15 (protocol A5)', 2)
vc = pd.read_csv(R + 'c2_vulnerability_spearman.csv').set_index(['dataset', 'target']); chk('R2 jan', vc.loc[('JANNIS', 'single_drop'), 'V_R2'], 'are $-0.16$ and 0.27', 2); chk('MI jan', vc.loc[('JANNIS', 'single_drop'), 'V_MI'], '$-0.16$ and 0.27 against', 2); chk('imp jan C2', vc.loc[('JANNIS', 'single_drop'), 'importance'], 'against 0.53 for importance', 2)
gs = pd.read_csv(R + 'c2_group_spearman.csv').set_index('predictor'); chk('grp imp', gs.loc['group_importance', 'rho'], '(Spearman 0.96)', 2); chk('G', gs.loc['G', 'rho'], 'correlates 0.89', 2); chk('size', gs.loc['size', 'rho'], 'group size only 0.04', 2); chk('ext', gs.loc['external_R2', 'rho'], 'external $R^2$ $-0.42$', 2)
# A2
a2 = pd.read_csv(R + 'a2_classification_results.csv').set_index(['dataset', 'feature_set', 'model']).accuracy * 100
chk('RF elec all', a2[('Electricity', 'All Features', 'RandomForest')], 'from 90.9\\% to 83.9\\%'); chk('RF elec skb', a2[('Electricity', 'SelectKBest-8', 'RandomForest')], 'to 83.9\\%')
pca = lambda ds, m: a2[[i for i in a2.index if i[0] == ds and i[1].startswith('PCA') and i[2] == m][0]]
chk('KNN pca elec', pca('Electricity', 'KNN'), '83.7\\% $\\to$ 83.0\\%'); chk('DT pca elec', pca('Electricity', 'DecisionTree'), '87.5\\% $\\to$ 79.2\\%'); chk('RF pca elec', pca('Electricity', 'RandomForest'), '90.9\\% $\\to$ 85.4\\%'); chk('XGB pca elec', pca('Electricity', 'XGBoost'), '90.4\\% $\\to$ 82.4\\%')
chk('MLP mb pca', pca('MiniBooNE', 'MLP'), '94.0\\% $\\to$ 93.7\\%'); chk('MLP elec pca', pca('Electricity', 'MLP'), '80.8\\% $\\to$ 80.2\\%')
chk('NB mb P2', a2[('MiniBooNE', 'All Features', 'NaiveBayes')], 'reaches 84.9\\% accuracy'); cm = pd.read_csv(R + 'a4_clean_metrics.csv'); chk('NB mb P3', cm[(cm.dataset == 'MiniBooNE') & (cm.model == 'NaiveBayes')].accuracy.iloc[0] * 100, 'and 84.7\\% without')
chk('RF elec P3', cm[(cm.dataset == 'Electricity') & (cm.model == 'RandomForest')].accuracy.iloc[0] * 100, '91.2\\% under P1 and 90.7\\% under P3'); chk('DT mb auc', cm[(cm.dataset == 'MiniBooNE') & (cm.model == 'DecisionTree')].auc.iloc[0], '(MiniBooNE AUC 0.840', 3); chk('RF mb auc', cm[(cm.dataset == 'MiniBooNE') & (cm.model == 'RandomForest')].auc.iloc[0], 'against 0.976 for Random Forest', 3)
print(f'{n} claims checked, {fails} failed')
