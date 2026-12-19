# -*- coding: utf-8 -*-
"""
RQ1 - Leakage-aware evaluation of LLM-generated features (fraud detection).

No LLM call: the 10 features proposed by GPT-4o in the ICITRI 2026 study are
re-implemented in pandas, together with the leaky variants an LLM can produce.

1. Leakage guard: three automatic tests applied to every candidate feature
   T1 target-permutation : the feature must not change when the label is shuffled
   T2 prefix (causality)  : values on past rows must not change when future rows are appended
   T3 univariate alarm    : a single feature must not predict the label almost perfectly
2. Temporal split (day 1 -> day 2) and random stratified split, 5 seeds.
3. AUPRC with bootstrap 95% CI and paired bootstrap CI of the difference.
4. SHAP (TreeExplainer) on the augmented model.

Usage:  py -3.13 -I code/rq1_leakage_guard.py   (from ICITRI_EXTENSION_BONVIEW)
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
SEEDS = [42, 7, 123, 2024, 31415]
N_BOOT = 1000

df = pd.read_parquet(ROOT / "data" / "creditcard_openml1597.pq")
df["Class"] = df["Class"].astype(int)
df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
BASE = [c for c in df.columns if c != "Class"]

# ---------------------------------------------------------------- features
def fit_params(tr):
    return {"amount_mean": tr["Amount"].mean(), "amount_std": tr["Amount"].std() + 1e-9,
            "amount_qbins": np.quantile(tr["Amount"], [0.25, 0.5, 0.75])}

def _rolling_count(times, window=3600):
    out = np.empty(len(times), dtype=np.int32); s = 0
    for i in range(len(times)):
        while times[i] - times[s] > window: s += 1
        out[i] = i - s + 1
    return out

def _rolling_sum(times, values, window=3600):
    cs = np.concatenate([[0], np.cumsum(values)]); out = np.empty(len(times)); s = 0
    for i in range(len(times)):
        while times[i] - times[s] > window: s += 1
        out[i] = cs[i + 1] - cs[s]
    return out

# The 10 GPT-4o features (ICITRI 2026), leakage-safe re-implementation
SAFE = {
    "f_hour":            lambda d, p: (d["Time"] % 86400) // 3600,
    "f_day":             lambda d, p: (d["Time"] // 86400).astype(int),
    "f_amount_log":      lambda d, p: np.log1p(d["Amount"]),
    "f_amount_to_mean":  lambda d, p: d["Amount"] / (p["amount_mean"] + 1e-9),
    "f_amount_z":        lambda d, p: (d["Amount"] - p["amount_mean"]) / p["amount_std"],
    "f_consec_dt":       lambda d, p: d["Time"].diff().fillna(0),
    "f_high_freq":       lambda d, p: (d["Time"].diff().fillna(0) < 1.0).astype(int),
    "f_amount_quartile": lambda d, p: pd.Series(np.digitize(d["Amount"], p["amount_qbins"]), index=d.index),
    "f_rolling_1h":      lambda d, p: pd.Series(_rolling_count(d["Time"].values), index=d.index),
    "f_v1v2":            lambda d, p: d["V1"] * d["V2"],
}
# Leaky variants of the kind an LLM produces
LEAKY = {
    # as originally proposed by GPT-4o: a "rolling transaction count" built on the label
    "L_rolling_fraud_1h": lambda d, p: pd.Series(_rolling_sum(d["Time"].values, d["Class"].values), index=d.index),
    # look-ahead: time to the NEXT transaction
    "L_time_to_next":     lambda d, p: (d["Time"].shift(-1) - d["Time"]).fillna(0),
    # look-ahead: z-score with statistics of whatever data is passed (train + future)
    "L_amount_z_global":  lambda d, p: (d["Amount"] - d["Amount"].mean()) / (d["Amount"].std() + 1e-9),
    # target encoding computed in-sample: fraud rate of each exact amount (classic LLM shortcut)
    "L_fraud_rate_by_amount": lambda d, p: d.groupby("Amount")["Class"].transform("mean"),
}
ALL = {**SAFE, **LEAKY}

# ---------------------------------------------------------------- guard
def guard(name, fn, train, p, rng):
    v = np.asarray(fn(train, p), dtype=float)
    # T1 target permutation
    perm = train.copy(); perm["Class"] = rng.permutation(perm["Class"].values)
    t1 = not np.allclose(v, np.asarray(fn(perm, p), dtype=float), equal_nan=True)
    # T2 future-perturbation (causality): perturb the rows after a cut point (later
    # timestamps, rescaled values); feature values on earlier rows must not move.
    t2 = False
    for frac in (0.3, 0.5, 0.7, 0.9):
        k = int(frac * len(train)); fut = train.copy()
        num = [c for c in fut.columns if c not in ("Class", "Time")]
        fut.iloc[k:, fut.columns.get_indexer(num)] *= rng.uniform(0.5, 1.5, size=(len(fut) - k, len(num)))
        fut.iloc[k:, fut.columns.get_loc("Time")] += 977.0
        w = np.asarray(fn(fut, p), dtype=float)
        if not np.allclose(w[:k], v[:k], equal_nan=True): t2 = True; break
    # T3 univariate alarm (train only)
    y = train["Class"].values
    auprc = max(average_precision_score(y, v), average_precision_score(y, -v))
    t3 = auprc > 0.5
    return {"feature": name, "T1_target": bool(t1), "T2_lookahead": bool(t2),
            "T3_univariate_auprc": round(float(auprc), 4), "T3_alarm": bool(t3),
            "verdict": "REJECT" if (t1 or t2) else ("REVIEW" if t3 else "ACCEPT")}

# ---------------------------------------------------------------- eval
def fit_predict(tr, te, cols, seed):
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1)
    clf.fit(tr[cols].values, tr["Class"].values)
    return clf, clf.predict_proba(te[cols].values)[:, 1]

def metrics(y, s):
    pr = (s >= 0.5).astype(int)
    return {"AUPRC": average_precision_score(y, s), "F1": f1_score(y, pr, zero_division=0),
            "precision": precision_score(y, pr, zero_division=0), "recall": recall_score(y, pr, zero_division=0)}

def boot_ci(y, s_a, s_b=None, seed=0):
    rng = np.random.default_rng(seed); n = len(y); a, dlt = [], []
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(N_BOOT):  # stratified resampling keeps the fraud count fixed
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        a.append(average_precision_score(y[idx], s_a[idx]))
        if s_b is not None: dlt.append(average_precision_score(y[idx], s_b[idx]) - a[-1])
    r = {"ci_a": np.percentile(a, [2.5, 97.5]).round(4).tolist()}
    if s_b is not None:
        r["delta_ci"] = np.percentile(dlt, [2.5, 97.5]).round(4).tolist()
        r["p_delta_le_0"] = float(np.mean(np.array(dlt) <= 0))
    return r

def build(tr, te, feats):
    p = fit_params(tr); tr, te = tr.copy(), te.copy()
    for n in feats:
        tr[n] = np.asarray(ALL[n](tr, p), dtype=float)
        te[n] = np.asarray(ALL[n](te, p), dtype=float)
    return tr, te

GUARD_ONLY = "--guard-only" in sys.argv
t0 = time.time(); res = {"dataset": {"n": len(df), "frauds": int(df["Class"].sum())}}
train_t = df[df["Time"] < 86400]; test_t = df[df["Time"] >= 86400]

# 1) guard
rng = np.random.default_rng(0); p = fit_params(train_t)
res["guard"] = [guard(n, f, train_t, p, rng) for n, f in ALL.items()]
print(pd.DataFrame(res["guard"]).to_string(index=False)); print(f"[{time.time()-t0:.0f}s] guard done")

# 2) what an unguarded pipeline would report (leaky features included), temporal split, seed 42
tr, te = build(train_t, test_t, list(ALL))
_, s_leak = fit_predict(tr, te, BASE + list(ALL), 42)
res["unguarded_temporal_seed42"] = metrics(te["Class"].values, s_leak)
print("unguarded:", res["unguarded_temporal_seed42"])
_, s_safe = fit_predict(tr, te, BASE + list(SAFE), 42)
res["guarded_temporal_seed42"] = metrics(te["Class"].values, s_safe)
print("guarded:", res["guarded_temporal_seed42"])
if GUARD_ONLY:
    old = json.loads((OUT / "rq1_results.json").read_text(encoding="utf-8")) if (OUT / "rq1_results.json").exists() else {}
    old.update({k: res[k] for k in ("guard", "unguarded_temporal_seed42", "guarded_temporal_seed42")})
    (OUT / "rq1_results.json").write_text(json.dumps(old, indent=2, default=float), encoding="utf-8")
    print("guard-only: saved"); sys.exit(0)

# 3) baseline vs +10 safe LLM features, temporal and random splits, 5 seeds
splits = {"temporal": (train_t, test_t)}
tr_r, te_r = train_test_split(df, test_size=0.5, stratify=df["Class"], random_state=0)
splits["random"] = (tr_r.sort_values("Time"), te_r.sort_values("Time"))
res["runs"] = []
for sname, (trs, tes) in splits.items():
    tr, te = build(trs, tes, list(SAFE)); y = te["Class"].values
    for seed in SEEDS:
        _, sa = fit_predict(tr, te, BASE, seed)
        clf_b, sb = fit_predict(tr, te, BASE + list(SAFE), seed)
        row = {"split": sname, "seed": seed,
               "base": metrics(y, sa), "llm": metrics(y, sb), **boot_ci(y, sa, sb, seed)}
        res["runs"].append(row)
        print(f"[{time.time()-t0:.0f}s] {sname} seed {seed}: base {row['base']['AUPRC']:.4f}  "
              f"+LLM {row['llm']['AUPRC']:.4f}  delta CI {row['delta_ci']}")
        if sname == "temporal" and seed == 42:
            import shap
            pos = np.where(y == 1)[0]; neg = np.random.default_rng(0).choice(np.where(y == 0)[0], 1500, replace=False)
            X = te.iloc[np.concatenate([pos, neg])][BASE + list(SAFE)]
            sv = shap.TreeExplainer(clf_b).shap_values(X.values, check_additivity=False)
            sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
            imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
            res["shap_mean_abs"] = imp.round(5).to_dict()
            res["shap_rank_llm_features"] = {f: int(list(imp.index).index(f)) + 1 for f in SAFE}
            res["shap_share_llm_features"] = float(imp[list(SAFE)].sum() / imp.sum())
            print("SHAP top 10:", imp.head(10).round(4).to_dict())

# 4) summary
summ = {}
for sname in splits:
    rr = [r for r in res["runs"] if r["split"] == sname]
    summ[sname] = {k: {"mean": float(np.mean([r[k]["AUPRC"] for r in rr])),
                       "std": float(np.std([r[k]["AUPRC"] for r in rr]))} for k in ["base", "llm"]}
res["summary_auprc"] = summ
res["runtime_s"] = round(time.time() - t0)
(OUT / "rq1_results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
print(json.dumps(summ, indent=2)); print("saved", OUT / "rq1_results.json")
