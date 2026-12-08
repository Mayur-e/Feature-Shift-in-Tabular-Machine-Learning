import re
s = open('proj/research_paper_revised.tex').read()
# section map: label -> (number string) via order
sec_of = {}
cur = ''
for m in re.finditer(r'\\(section|subsection|subsubsection)\*?\{([^}]+)\}\s*(?:\\label\{([^}]+)\})?|\\begin\{(table\*?|figure\*?)\}', s):
    if m.group(1): cur = m.group(3) or cur
    else: sec_of[m.start()] = cur
info = {  # label: (assignment, action, source of values, old identifier)
 'tab:related': ('--', 'Keep (Table I, row text updated)', 'Paper (literature comparison)', 'Table I'),
 'tab:datasets': ('A1', 'Revise: add target/class shares, correct Abalone rows 4,178 -> 4,177; now referenced', 'Assignment 1 notebook output (shapes); class shares from datasets_treated.pkl', 'Table II (unreferenced)'),
 'fig:corr': ('A1', 'Move/merge: old Figs. 1 and 2 combined into one two-panel figure in Datasets', 'Original EDA images (recovered from earlier PDF)', 'Figs. 1, 2'),
 'tab:protocols': ('A1-A6', 'Add: protocol labels P1-P4 so results from different configurations are not conflated', 'Notebook configurations (seeds, splits, caps)', 'new'),
 'tab:baselines': ('A2/main', 'Revise: MiniBooNE LR 87.2->87.1, RF 93.2->93.1 (saved output); KNN row kept, flagged UNVERIFIED in source', 'Main-notebook outputs (cells 65-68)', 'Table III'),
 'tab:clean_f1_auc': ('A4', 'Keep, regenerated from CSV', 'results/a4_clean_metrics.csv', 'Table VIII (v2)'),
 'tab:expA': ('A1/main', 'Revise: 1.8->1.9 and 2.7->2.8 (rounding of 1.87 and 2.76); moved to Section V-B', 'Main-notebook output (single-feature removal)', 'Table VII'),
 'fig:single_heat': ('A4', 'Add (new graph)', 'results/a4_single_removal_metrics.csv', 'new'),
 'fig:shap': ('A1/main', 'Move: now after its introducing paragraph in V-B', 'Original SHAP image', 'Fig. 5'),
 'tab:fixed_a4': ('A4', 'Revise: regenerated, LR row added, protocol label', 'results/a4_fixed_ratio_metrics.csv', 'Table IX (v2)'),
 'fig:fixed_a4': ('A4', 'Replace: new 4-panel accuracy/AUC figure (old figure was never referenced)', 'results/a4_fixed_ratio_metrics.csv', 'fig:fixed_ratio'),
 'tab:fixedfull_20': ('C1', 'Keep, regenerated from CSV', 'results/c1_fixed_ratio_summary.csv', 'Table X (v2)'),
 'fig:fixed_all': ('C1', 'Add (new graph, real 3-seed s.d. error bars)', 'results/c1_fixed_ratio_summary.csv', 'new'),
 'tab:rankings': ('C1', 'Keep, regenerated', 'results/c1_ranking_methods.csv', 'Table XI (v2)'),
 'tab:predict': ('A4', 'Keep, regenerated', 'results/a4_prediction_summary.csv', 'Table XIV (v2)'),
 'fig:imp_drop': ('A4', 'Add (new graph)', 'results/a4_prediction_samples.csv, a4_prediction_summary.csv', 'new'),
 'tab:masked': ('C3', 'Keep, regenerated', 'results/c3_masked_training.csv', 'Table XIII (v2)'),
 'tab:recal': ('A4', 'Keep, regenerated', 'results/a4_threshold_recalibration.csv', 'Table XV (v2)'),
 'tab:adapt': ('C4', 'Keep, regenerated', 'results/c4_lightweight_adaptation.csv', 'Table (v2)'),
 'fig:fs': ('A2', 'Add (grouped bars of the feature-selection / PCA comparison)', 'Assignment 2 re-run: results/a2_classification_results.csv', 'new'),
 'fig:pca': ('A1/main', 'Move into V-G1', 'Original PCA image; values re-verified from raw TabFSBench export', 'Fig. 3'),
 'tab:featclust': ('A5', 'Add', 'results/a5_feature_cluster_agreement.csv + notebook printouts', 'new'),
 'fig:clustercurves': ('A5', 'Add: real inertia/silhouette/DB curves, feature level (a-c) and row level (d-f)', 'results/a5_feature_kmeans_metrics.csv, a5_row_kmeans_metrics.csv', 'new'),
 'tab:vuln': ('A5/C2', 'Merge: old A5 and C2 vulnerability tables in one table with protocol blocks', 'results/a5_vulnerability_spearman.csv, c2_vulnerability_spearman.csv', 'Table XII (v2)'),
 'fig:group': ('A5', 'Add', 'results/a5_group_removal.csv', 'new'),
 'tab:rowclust': ('A5', 'Add: inertia, silhouette, DB at k=5 and Ward comparison, both samples labelled', 'results/a5_row_kmeans_metrics.csv, a5_row_kmeans_vs_ward.csv', 'new'),
 'fig:regimes': ('A5', 'Add: regime vulnerability and label-free reassignment signal', 'results/a5_segment_profiles.csv, a5_label_free_signal.csv', 'new'),
 'tab:rl': ('A6', 'Keep, regenerated', 'results/a6_policy_comparison.csv', 'Table (v2)'),
 'fig:rl': ('A6', 'Add: training curves re-captured by re-running the original configuration (reproduces CSV to 1e-15)', 'results/a6_curves.json, a6_policy_comparison.csv', 'new'),
 'tab:ga': ('A6', 'Keep, regenerated', 'results/a6_ga_final_evaluation.csv', 'Table (v2)'),
 'fig:ga': ('A6', 'Add: GA convergence, search efficiency, held-out robustness', 'results/a6_curves.json, a6_ga_final_evaluation.csv', 'new'),
 'tab:ga2': ('C5', 'Keep, regenerated', 'results/c5_ga_v2_final_evaluation.csv', 'Table (v2)'),
 'tab:cal': ('C6', 'Keep, regenerated', 'results/c6_calibration.csv', 'Table (v2)'),
 'tab:regression': ('A3/main', 'Keep, moved to secondary results (values verified)', 'Main-notebook output cells 71/89', 'Table IV'),
 'fig:abalone': ('A3/main', 'Keep, moved to secondary results', 'Original diagnostics image', 'Fig. 4'),
 'tab:regularization_cv': ('A3', 'Keep (values re-verified by re-running Assignment 3)', 'results/a3_abalone_regularization.csv', 'Table V'),
 'tab:regularization_clf': ('A3', 'Keep (values re-verified by re-running Assignment 3)', 'results/a3_classification_regularization.csv', 'Table VI'),
}
rows = []; nt = nf = 0
for m in re.finditer(r'\\begin\{(table\*?|figure\*?)\}', s):
    kind = m.group(1); end = s.index('\\end{' + kind + '}', m.start()); blk = s[m.start():end]
    lab = re.search(r'\\label\{([^}]+)\}', blk).group(1); cap = re.search(r'\\caption\{(.*?)\}\s*\\label', blk, re.S).group(1)
    cap = re.sub(r'\s+', ' ', re.sub(r'\\[a-zA-Z]+\{?|[{}$\\]', '', cap))[:70]
    if kind.startswith('t'): nt += 1; num = f'Table {nt}'
    else: nf += 1; num = f'Fig. {nf}'
    a = info.get(lab, ('?', '?', '?', '?'))
    # section
    prev = [x for x in re.finditer(r'\\(?:sub)*section\*?\{[^}]+\}\s*\\label\{([^}]+)\}', s[:m.start()])]
    rows.append(f"| {num} | `{lab}` | {a[3]} | {a[0]} | `{prev[-1].group(1) if prev else ''}` | {a[1]} | {a[2]} |")
open('inventory_rows.md', 'w').write('\n'.join(rows)); print(len(rows), 'rows; tables', nt, 'figs', nf)
