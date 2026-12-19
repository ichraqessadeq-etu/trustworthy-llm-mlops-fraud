"""Extra statistics for the Bon View paper from the Colab run of 19 Dec. 2026.
Usage: py -3.13 analyze_colab_run.py <run_dir>   (writes <run_dir>/paper_stats.json and prints tables)"""
import sys, json, re
import numpy as np, pandas as pd
from scipy import stats

D = sys.argv[1]
OUT = {}

def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(c - h, 3), round(c + h, 3))

# ---------- Q1 ----------
F = pd.read_csv(f'{D}/q1_features.csv')
F = F[F.model != 'gpt-4o (ICITRI run)']
F['leak'] = F.verdict.isin(['REJECT_TARGET', 'REJECT_LOOKAHEAD'])
F['ran'] = F.verdict != 'EXEC_ERROR'
src = F.expr.fillna('')
CANON = set(['Time', 'Amount', 'Class'] + [f'V{i}' for i in range(1, 29)])
def invented_cols(e):
    cols = set(re.findall(r"\[\s*['\"]([^'\"]+)['\"]\s*\]", e))
    return [c for c in cols if c not in CANON]
F['target_attempt'] = src.str.contains(r"['\"]Class['\"]")
rows = []
for m, g in F.groupby('model'):
    n = len(g); k = int(g.leak.sum()); r = g[g.ran]; kr = int(r.leak.sum())
    err = g[g.verdict == 'EXEC_ERROR']
    rows.append({'model': m, 'n_features': n,
                 'accepted': int((g.verdict == 'ACCEPT').sum()),
                 'leak_rate': round(k / n, 3), 'leak_ci': wilson(k, n),
                 'leak_rate_among_executable': round(kr / len(r), 3) if len(r) else np.nan,
                 'leak_exec_ci': wilson(kr, len(r)),
                 'target': int((g.verdict == 'REJECT_TARGET').sum()),
                 'lookahead': int((g.verdict == 'REJECT_LOOKAHEAD').sum()),
                 'target_attempt_any': int(g.target_attempt.sum()),
                 'exec_error': len(err), 'err_rate_ci': wilson(len(err), n),
                 'err_KeyError': int((err.error == 'KeyError').sum()),
                 'err_other': int((err.error != 'KeyError').sum()),
                 })
Q1 = pd.DataFrame(rows).set_index('model')
print(Q1.to_string())
# chi-square across models on leak among executable features
ct = np.array([[int(g[g.ran].leak.sum()), int((~g[g.ran].leak).sum())] for _, g in F.groupby('model')])
chi2, p, dof, _ = stats.chi2_contingency(ct)
OUT['q1_chi2_leak_exec'] = {'chi2': round(chi2, 2), 'dof': int(dof), 'p': float(p)}
ct2 = np.array([[int((g.verdict == 'EXEC_ERROR').sum()), int((g.verdict != 'EXEC_ERROR').sum())] for _, g in F.groupby('model')])
chi2b, pb, dofb, _ = stats.chi2_contingency(ct2)
OUT['q1_chi2_error'] = {'chi2': round(chi2b, 2), 'dof': int(dofb), 'p': float(pb)}
# pooled open-weight vs gpt-4o
ow = F[F.model.isin(['llama3.1:8b', 'qwen3.5:9b', 'gemma4:12b', 'mistral:7b'])]
OUT['q1_pooled_open_weight_leak'] = {'k': int(ow.leak.sum()), 'n': len(ow), 'rate': round(ow.leak.mean(), 3), 'ci': wilson(int(ow.leak.sum()), len(ow))}
inv = F[F.error == 'KeyError'].expr.map(invented_cols)
OUT['q1_invented_column_names'] = pd.Series([c for l in inv for c in l]).value_counts().head(12).to_dict()
G = pd.read_csv(f'{D}/q1_generations.csv')
G = G[G.model != 'gpt-4o (ICITRI run)'].dropna(subset=['auprc_unguarded'])
G['infl'] = G.auprc_unguarded - G.auprc_baseline
G['gain'] = G.auprc_guarded - G.auprc_baseline
OUT['q1_eval_gens'] = {'n': len(G), 'max_abs_inflation': round(G.infl.abs().max(), 4),
                       'gain_min': round(G.gain.min(), 4), 'gain_max': round(G.gain.max(), 4)}
OUT['q1_table'] = json.loads(Q1.to_json(orient='index'))

# ---------- Q2 ----------
A = pd.read_csv(f'{D}/q2_answers.csv')
rows = []
for (m, c), g in A.groupby(['model', 'condition']):
    ans = g[g.qtype != 'unanswerable']; un = g[g.qtype == 'unanswerable']
    k = int(g.correct.sum() + (un.abstained).sum()) if 'correct' in g else 0
    rows.append({'model': m, 'condition': c,
                 'answerable_acc': round(ans.correct.mean(), 3), 'answerable_ci': wilson(int(ans.correct.sum()), len(ans)),
                 'unans_halluc': int((~un.abstained.astype(bool)).sum()), 'n_unans': len(un),
                 'wrong_nonabstained_answerable': int(((~ans.correct.astype(bool)) & (~ans.abstained.astype(bool))).sum()),
                 'abstained_answerable': int(ans.abstained.astype(bool).sum())})
Q2 = pd.DataFrame(rows)
print(Q2.to_string())
OUT['q2_table'] = Q2.to_dict(orient='records')
# McNemar full_history vs rag_top5 per model on answerable
mc = {}
for m, g in A[A.qtype != 'unanswerable'].groupby('model'):
    a = g[g.condition == 'full_history'].set_index('qid').correct.astype(bool)
    b = g[g.condition == 'rag_top5'].set_index('qid').correct.astype(bool)
    b01 = int((a & ~b).sum()); b10 = int((~a & b).sum())
    mc[m] = {'full_only': b01, 'rag_only': b10, 'p_exact': float(stats.binomtest(min(b01, b10), b01 + b10).pvalue) if b01 + b10 else 1.0}
OUT['q2_mcnemar_full_vs_rag'] = mc
print(json.dumps(mc, indent=1))

# ---------- Q3 ----------
M = pd.read_csv(f'{D}/q3_judge_metrics.csv')
OUT['q3_metrics'] = M.to_dict(orient='records')
R = pd.read_csv(f'{D}/q3_raw_scores.csv')
mod = R.groupby(['judge', 'variant', 'module']).score.mean().unstack()
OUT['q3_judge_mean_by_module'] = json.loads(mod.round(2).to_json(orient='index'))
C = pd.read_csv(f'{D}/costs.csv')
OUT['costs'] = C.to_dict(orient='records')
json.dump(OUT, open(f'{D}/paper_stats.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in OUT.items() if k.startswith('q1_') and k != 'q1_table'}, indent=1, default=str))
print(mod.round(2).to_string())
