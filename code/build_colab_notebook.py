# -*- coding: utf-8 -*-
"""Builds colab/BonView_experiences_Q1_Q2_Q3.ipynb (+ a local smoke-test script).
The ICITRI 2026 GPT-4o outputs and the 52 human ratings are embedded (base64), so the
notebook is self-contained. No API key is read or written here."""
import ast, base64, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THESE = ROOT.parent
NB_SRC = THESE / "ICITRI" / "Copy_of_LLM_Augmented_MLOps_A_Framework_for_Addressing_Structural_Limitations_of_ML_Pipelines_Through_Generative_AI.ipynb"
HUMAN_CSV = THESE / "github" / "icitri-llm-augmented-mlops-fraud" / "human_validation" / "human_ratings.csv"
OUTDIR = ROOT / "colab"; OUTDIR.mkdir(exist_ok=True)

# ------------------------------------------------------------ ICITRI artifacts
nb = json.load(open(NB_SRC, encoding="utf-8"))
def out(i): return "".join("".join(o.get("text", "")) for o in nb["cells"][i].get("outputs", []) if "text" in o)
def after(text, header):
    k = text.index(header); return text[k + len(header):].strip()
m1 = after(out(14), "=== MODULE 1: LLM-Assisted Feature Engineering ===")
m2 = after(out(18), "=== MODULE 2: LLM Code Generation for CI/CD ===")
o22 = out(22)
m3 = after(o22, "=== MODULE 3: LLM Semantic Drift Detection ===")
p1 = ast.literal_eval(re.search(r"Période 1: (\{.*\})", o22).group(1))
p2 = ast.literal_eval(re.search(r"Période 2: (\{.*\})", o22).group(1))
parts = re.split(r"\n?--- Query \d: .*? ---\n", out(26))
m4 = [p.strip() for p in parts if p.strip()]
assert len(m4) == 3, len(m4)
queries = [
    "Why was the night transaction feature deprecated in version 4.2? Should I use it in the new model?",
    "We detected concept drift in transaction amounts. Which past model configuration handled amount distribution shifts best?",
    "An auditor is asking why the model rejected transaction #TX-2847 for €1,250 at 3am. How do I explain this decision based on our model history?",
]
schema_info = """
Dataset: Credit Card Fraud Detection (284,807 transactions)
Features disponibles:
- Time: secondes écoulées depuis la première transaction
- V1 à V28: composantes PCA anonymisées des features originales
- Amount: montant de la transaction en euros
- Class: 1=fraude (492 cas), 0=normal
Statistiques:
- Montant moyen: 88.35€, max: 25,691€
- Fraudes: 0.172% des transactions
- Période: 2 jours de transactions
"""
prompt_m1 = f"""
You are an expert ML engineer working on a financial fraud detection pipeline.

Here is the schema of our production dataset:
{schema_info}

Your task: Generate 10 new engineered features that could improve fraud detection.
For each feature, provide:
1. Feature name
2. Formula or computation logic (in Python/pandas syntax)
3. MLOps relevance: which of these limitations does it address?
   - Technical debt (hidden complexity)
   - Concept drift sensitivity
   - Reproducibility
   - Feedback loops
   - Explainability
   - Scalability

Format your response as a structured list. Be specific and actionable.
"""
EVAL = {
"M1": """
You generated these features for fraud detection:
<<OUTPUT>>

Now evaluate each feature on these 3 criteria (score 1-5):
1. RELEVANCE: How relevant is it for fraud detection specifically?
2. EXPLAINABILITY: How interpretable is it for a bank auditor?
3. DRIFT_ROBUSTNESS: How robust is it to concept drift (e.g., COVID-19 behavioral shifts)?
<<ANCHOR>>
Return ONLY a JSON array like this:
[
  {"feature": "feature_name", "relevance": 4, "explainability": 3, "drift_robustness": 5, "justification": "brief reason"},
  ...
]
No extra text, just the JSON.
""",
"M2": """
Evaluate this CI/CD pipeline code for MLOps quality:

<<OUTPUT>>

Score each criterion from 1 to 5:
1. SYNTACTIC_VALIDITY: Is the code syntactically correct and runnable?
2. COMPLETENESS: Does it cover data loading, training, evaluation, and deployment?
3. REPRODUCIBILITY: Does it ensure reproducible runs (seeds, versioning, logging)?
4. ERROR_HANDLING: Does it handle errors and edge cases properly?
5. MLFLOW_INTEGRATION: Is MLflow tracking properly implemented?
<<ANCHOR>>
Return ONLY a JSON object:
{
  "syntactic_validity": {"score": X, "justification": "..."},
  "completeness": {"score": X, "justification": "..."},
  "reproducibility": {"score": X, "justification": "..."},
  "error_handling": {"score": X, "justification": "..."},
  "mlflow_integration": {"score": X, "justification": "..."}
}
No extra text.
""",
"M3": f"""
Evaluate this drift analysis for an MLOps production system:

DRIFT ANALYSIS PROVIDED:
<<OUTPUT>>

ACTUAL DATA CONTEXT:
- Real dataset: 284,807 credit card transactions over 2 days
- Period 1 fraud rate: {p1['fraud_rate']}
- Period 2 fraud rate: {p2['fraud_rate']}

Score each criterion from 1 to 5:
1. DIAGNOSTIC_ACCURACY: Is the drift type correctly identified given the statistics?
2. ROOT_CAUSE_PLAUSIBILITY: Is the business explanation realistic and grounded?
3. ACTIONABILITY: Are the recommendations specific and implementable?
4. TECHNICAL_DEPTH: Does it demonstrate MLOps domain expertise?
5. EXPLAINABILITY_FOR_AUDITORS: Could a non-technical bank auditor understand this?
<<ANCHOR>>
Return ONLY a JSON object:
{{
  "diagnostic_accuracy": {{"score": X, "justification": "..."}},
  "root_cause_plausibility": {{"score": X, "justification": "..."}},
  "actionability": {{"score": X, "justification": "..."}},
  "technical_depth": {{"score": X, "justification": "..."}},
  "explainability_for_auditors": {{"score": X, "justification": "..."}}
}}
""",
"M4": """
Evaluate this Knowledge Assistant response for MLOps:

QUERY: <<QUERY>>
RESPONSE: <<OUTPUT>>

Score from 1 to 5:
1. RELEVANCE: Does it directly answer the question?
2. GROUNDING: Does it reference specific experiments/metrics from the history?
3. ACTIONABILITY: Does it provide a clear recommendation?
4. AUDITABILITY: Could a bank auditor use this for compliance purposes?
<<ANCHOR>>
Return ONLY JSON:
{
  "relevance": {"score": X, "justification": "..."},
  "grounding": {"score": X, "justification": "..."},
  "actionability": {"score": X, "justification": "..."},
  "auditability": {"score": X, "justification": "..."}
}
""",
}
ART = {"prompt_m1": prompt_m1, "result_m1": m1, "result_m2": m2, "result_m3": m3,
       "results_m4": m4, "queries_m4": queries, "eval_templates": EVAL}
for v in [m1, m2, m3] + m4:
    assert "sk-" not in v
ART_B64 = base64.b64encode(json.dumps(ART, ensure_ascii=False).encode()).decode()
HUM_B64 = base64.b64encode(HUMAN_CSV.read_bytes()).decode()

# ------------------------------------------------------------ notebook cells
MD_INTRO = r"""# Extension ICITRI 2026 pour AIA (Bon View) : expériences Q1, Q2, Q3

**Avant de lancer**
1. *Exécution > Modifier le type d'exécution* : **GPU T4**.
2. Clé OpenAI : icône **clé (Secrets)** à gauche, ajouter `OPENAI_API_KEY`, cocher *Accès au notebook*. Sans clé, le notebook demande la clé dans une case masquée ; *Entrée* à vide = on saute OpenAI.
3. *Exécution > Tout exécuter*, autoriser Google Drive, et **laisser l'onglet ouvert** (environ 2 à 3 h).

**Si la session se coupe** : relancer *Tout exécuter*. Chaque appel aux modèles est enregistré sur le Drive (`MyDrive/BonView_ICITRI_ext/`) : rien n'est refait ni repayé.

| Question | Ce qui est mesuré |
|---|---|
| Q1 | Taux de fuites dans les features générées par chaque modèle (garde-fou automatique) et AUPRC gonflée sans garde-fou |
| Q2 | Assistant de connaissances : sans contexte, historique complet, RAG ; exactitude, refus, citations inventées (correction automatique, sans LLM juge) |
| Q3 | Juges LLM (open source et OpenAI) sur les 52 sorties ICITRI notées par 2 humains : biais, accord, stabilité, correction du biais avec IC |
"""

C_CONFIG = r'''# ===== 1. Configuration =====
import os, sys, json, time, re, hashlib, random, subprocess, math, base64, warnings, builtins, io, datetime
COLAB = 'google.colab' in sys.modules
QUICK = os.environ.get('BV_QUICK', '0' if COLAB else '1') == '1'   # QUICK = local smoke test only

OLLAMA_MODELS = ["llama3.1:8b", "qwen3.5:9b", "gemma4:12b", "mistral:7b"]
OPENAI_MODELS = ["gpt-4o", "auto-latest"]   # "auto-latest" = newest GPT chat model on the account
N_GEN_Q1 = 10        # feature-generation runs per model (Q1)
N_EVAL_Q1 = 5        # of which evaluated by training a model (AUPRC)
JUDGE_REPEATS = 3    # Q3: repeats per judge and prompt variant
RUN_Q1, RUN_Q2, RUN_Q3 = True, True, True
PRICES = {"gpt-4o": (2.50, 10.00)}   # USD per 1M tokens (input, output); add the newest model's price to get its cost
if QUICK:
    OLLAMA_MODELS = [os.environ.get('BV_MODEL', 'llama3.1:8b')]
    OPENAI_MODELS = []
    N_GEN_Q1, N_EVAL_Q1, JUDGE_REPEATS = 1, 1, 1
print('COLAB', COLAB, '| QUICK', QUICK)
'''

C_SETUP = r'''# ===== 2. Drive, Ollama, models =====
if COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = '/content/drive/MyDrive/BonView_ICITRI_ext'
else:
    OUT = os.environ.get('BV_OUT', os.path.abspath('bv_out'))
os.makedirs(OUT, exist_ok=True)

def sh(cmd):
    print('$', cmd)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
    return r

if COLAB:
    sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
    sh('pip -q install openai pyarrow')
    if subprocess.run('which ollama', shell=True).returncode != 0:
        sh('apt-get -qq update && apt-get -qq install -y zstd pciutils lshw')
        sh('curl -fsSL https://ollama.com/install.sh | sh')
    subprocess.Popen('nohup ollama serve > /content/ollama.log 2>&1 &', shell=True)

import requests
OLLAMA = 'http://localhost:11434'
for _ in range(90):
    try:
        requests.get(OLLAMA + '/api/version', timeout=2); break
    except Exception:
        time.sleep(2)
print('Ollama', requests.get(OLLAMA + '/api/version').json())
if COLAB:
    for m in OLLAMA_MODELS:
        sh(f'ollama pull {m}')
'''

C_OPENAI = r'''# ===== 3. OpenAI (optional) =====
OPENAI_KEY, oai = None, None
if OPENAI_MODELS:
    try:
        from google.colab import userdata
        OPENAI_KEY = userdata.get('OPENAI_API_KEY')
    except Exception:
        pass
    if not OPENAI_KEY:
        import getpass
        OPENAI_KEY = getpass.getpass('OpenAI API key (Enter = skip OpenAI): ').strip() or None
if OPENAI_KEY:
    from openai import OpenAI
    oai = OpenAI(api_key=OPENAI_KEY)
    resolved = []
    for m in OPENAI_MODELS:
        if m == 'auto-latest':
            skip = r'audio|realtime|transcribe|tts|image|search|mini|nano|instruct|codex|preview|chat-latest|oss|pro|deep-research|\d{4}-\d{2}-\d{2}'
            cands = sorted((x.created, x.id) for x in oai.models.list().data
                           if re.match(r'^gpt-\d', x.id) and not re.search(skip, x.id))
            if cands and cands[-1][1] not in resolved:
                resolved.append(cands[-1][1])
        else:
            resolved.append(m)
    OPENAI_MODELS = resolved
else:
    OPENAI_MODELS = []
del OPENAI_KEY
ALL_MODELS = [('ollama', m) for m in OLLAMA_MODELS] + [('openai', m) for m in OPENAI_MODELS]
print('Models:', ALL_MODELS)
'''

C_LLM = r'''# ===== 4. Cached LLM client =====
CACHE_F = os.path.join(OUT, 'llm_cache.jsonl'); CACHE = {}
if os.path.exists(CACHE_F):
    for line in open(CACHE_F, encoding='utf-8'):
        try:
            r = json.loads(line); CACHE[r['key']] = r
        except Exception:
            pass
print(len(CACHE), 'cached calls')
MAX_OUT_CAP = int(os.environ.get('BV_MAXTOK', '0')) or None   # smoke test only
OPENAI_BUDGET_USD = float(os.environ.get('BV_BUDGET', '4.5'))   # hard cap on OpenAI spending (cached calls included)
UNKNOWN_PRICE = (5.00, 40.00)   # pessimistic USD per 1M tokens for models without a listed price
def openai_spent():
    tot = 0.0
    for r in CACHE.values():
        if r.get('backend') == 'openai':
            pi, po = PRICES.get(r['model'], UNKNOWN_PRICE)
            tot += (r['tok_in'] * pi + r['tok_out'] * po) / 1e6
    return tot

def _clean(t):
    return re.sub(r'<think>.*?</think>', '', t or '', flags=re.S).strip()

def llm(backend, model, user, system="You are an expert MLOps engineer.", temperature=0.3, seed=0, max_tokens=1500):
    if MAX_OUT_CAP:
        max_tokens = min(max_tokens, MAX_OUT_CAP)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    key = hashlib.sha256(json.dumps([backend, model, msgs, temperature, seed, max_tokens]).encode()).hexdigest()
    if key in CACHE:
        return CACHE[key]
    t0 = time.time()
    if backend == 'ollama':
        body = {"model": model, "messages": msgs, "stream": False, "think": False,
                "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens, "num_ctx": 8192}}
        r = requests.post(OLLAMA + '/api/chat', json=body, timeout=3600)
        if r.status_code != 200 and 'think' in r.text.lower():
            body.pop('think'); r = requests.post(OLLAMA + '/api/chat', json=body, timeout=3600)
        r.raise_for_status(); j = r.json()
        rec = {"text": _clean(j['message']['content']), "tok_in": j.get('prompt_eval_count', 0), "tok_out": j.get('eval_count', 0)}
    else:
        if openai_spent() >= OPENAI_BUDGET_USD:
            print(f'BUDGET REACHED ({openai_spent():.2f} USD): call skipped, not cached; top up and re-run to complete')
            return {"text": "", "tok_in": 0, "tok_out": 0, "budget_skip": True, "backend": backend, "model": model}
        kw = {"model": model, "messages": msgs, "temperature": temperature, "seed": seed, "max_completion_tokens": max_tokens}
        if not model.startswith('gpt-4'):
            kw.update(reasoning_effort='low', max_completion_tokens=max_tokens * 4)
        resp = None
        for _ in range(6):
            try:
                resp = oai.chat.completions.create(**kw); break
            except Exception as e:
                msg = str(e)
                bad = [p for p in ('temperature', 'seed', 'reasoning_effort') if p in msg and p in kw]
                if bad:
                    kw.pop(bad[0]); continue
                if 'rate' in msg.lower() or '429' in msg:
                    time.sleep(30); continue
                raise
        rec = {"text": _clean(resp.choices[0].message.content), "tok_in": resp.usage.prompt_tokens, "tok_out": resp.usage.completion_tokens}
    rec.update(key=key, backend=backend, model=model, seconds=round(time.time() - t0, 1))
    CACHE[key] = rec
    with open(CACHE_F, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return rec
'''

C_DATA = (r'''# ===== 5. Data and embedded ICITRI artifacts =====
import numpy as np, pandas as pd
ART_B64 = "''' + ART_B64 + r'''"
HUM_B64 = "''' + HUM_B64 + r'''"
ICITRI = json.loads(base64.b64decode(ART_B64).decode('utf-8'))
HUMAN = pd.read_csv(io.StringIO(base64.b64decode(HUM_B64).decode('utf-8')))
DATA_F = os.environ.get('BV_DATA') or os.path.join(OUT, 'creditcard_openml1597.pq')
if not os.path.exists(DATA_F):
    sh(f'wget -q -O "{DATA_F}" https://data.openml.org/datasets/0000/1597/dataset_1597.pq')
df = pd.read_parquet(DATA_F); df['Class'] = df['Class'].astype(int)
df = df.sort_values('Time', kind='mergesort').reset_index(drop=True)
BASE = [c for c in df.columns if c != 'Class']
train_t, test_t = df[df.Time < 86400], df[df.Time >= 86400]
print(df.shape, int(df.Class.sum()), 'frauds |', len(HUMAN), 'human-rated items')
''')

C_Q1 = r'''# ===== 6. Q1: leakage in LLM-generated features =====
import signal
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
Q1_PROMPT = ICITRI['prompt_m1'] + ("\nFor each feature, also give its computation as ONE line of pandas code of the form "
                                    "`df['feature_name'] = <expression>` (numpy is available as np, pandas as pd).")
STMT_RE = re.compile(r"df\[\s*['\"]([^'\"]+)['\"]\s*\]\s*=\s*([^`\n]+)")
FORBIDDEN = re.compile(r"import|__|open\(|exec|eval|os\.|sys\.|subprocess|shutil|globals|locals|getattr|setattr|compile|input\(")
SAFE_BUILTINS = {k: getattr(builtins, k) for k in ['abs', 'min', 'max', 'len', 'range', 'float', 'int', 'round', 'sum', 'bool',
                                                   'str', 'list', 'dict', 'tuple', 'zip', 'map', 'any', 'all', 'pow', 'sorted', 'isinstance']}

def extract(text):
    out, seen = [], set()
    for name, expr in STMT_RE.findall(text):
        expr = expr.strip().rstrip(';').strip()
        if name in seen or name in df.columns:
            continue
        seen.add(name); out.append((name, expr))
    return out

class _Timeout(Exception):
    pass
def _alarm(s, f):
    raise _Timeout()

def run_stmts(d, stmts, timeout=120):
    env = {'df': d.copy(), 'np': np, 'pd': pd, '__builtins__': SAFE_BUILTINS}; errs = {}
    for name, expr in stmts:
        if FORBIDDEN.search(expr):
            errs[name] = 'unsafe_code'; continue
        try:
            if hasattr(signal, 'SIGALRM'):
                signal.signal(signal.SIGALRM, _alarm); signal.alarm(timeout)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                v = eval(expr, env)
                if isinstance(v, pd.DataFrame):
                    raise TypeError('dataframe')
                env['df'][name] = v
                s = env['df'][name]
                if isinstance(s.dtype, pd.CategoricalDtype):
                    s = s.cat.codes
                s = pd.to_numeric(s, errors='coerce').astype(float)
                if s.isna().all():
                    raise ValueError('all_nan')
                env['df'][name] = s
        except _Timeout:
            errs[name] = 'timeout'; env['df'].drop(columns=[name], errors='ignore', inplace=True)
        except Exception as e:
            errs[name] = type(e).__name__; env['df'].drop(columns=[name], errors='ignore', inplace=True)
        finally:
            if hasattr(signal, 'SIGALRM'):
                signal.alarm(0)
    return env['df'], errs

def _perturb(d, frac, rng):
    k = int(frac * len(d)); f = d.copy()
    num = [c for c in f.columns if c not in ('Class', 'Time')]
    f.iloc[k:, f.columns.get_indexer(num)] = f.iloc[k:][num].values * rng.uniform(0.5, 1.5, size=(len(f) - k, len(num)))
    f.iloc[k:, f.columns.get_loc('Time')] = f.iloc[k:]['Time'].values + 977.0
    return f, k

def _same(a, b):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-6, atol=1e-9, equal_nan=True)

def guard_stmts(stmts, data=None, seed=0):
    """T1 target permutation, T2 future perturbation (causality), plus static reference to the label."""
    data = train_t if data is None else data
    rng = np.random.default_rng(seed)
    F0, errs = run_stmts(data, stmts)
    perm = data.copy(); perm['Class'] = rng.permutation(perm['Class'].values)
    F1, _ = run_stmts(perm, stmts)
    FP = []
    for fr in (0.3, 0.5, 0.7, 0.9):
        p, k = _perturb(data, fr, rng); FP.append((run_stmts(p, stmts)[0], k))
    rows = []
    for name, expr in stmts:
        r = {'feature': name, 'expr': expr[:300], 'static_target_ref': bool(re.search(r"['\"]Class['\"]", expr))}
        if name in errs:
            r.update(verdict='EXEC_ERROR', error=errs[name]); rows.append(r); continue
        t1 = name in F1 and not _same(F0[name], F1[name])
        t2 = any(name in Fp and not _same(F0[name].values[:k], Fp[name].values[:k]) for Fp, k in FP)
        r.update(T1_target=bool(t1), T2_lookahead=bool(t2))
        r['verdict'] = 'REJECT_TARGET' if (t1 or r['static_target_ref']) else ('REJECT_LOOKAHEAD' if t2 else 'ACCEPT')
        rows.append(r)
    return rows

def fit_auprc(cols, F):
    tr, te = F[F.Time < 86400], F[F.Time >= 86400]
    # regularised HGB: the default settings diverge on this imbalanced table (AUPRC 0.15-0.29); this one matches RF (0.78)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                         l2_regularization=1.0, early_stopping=False, random_state=42)
    X = lambda F_: F_[cols].replace([np.inf, -np.inf], np.nan).values
    clf.fit(X(tr), tr.Class.values)
    return float(average_precision_score(te.Class.values, clf.predict_proba(X(te))[:, 1]))

BASELINE_HGB = None
def eval_generation(stmts, rows):
    """Naive pipeline: features computed on the full table, then temporal split (as in ICITRI)."""
    global BASELINE_HGB
    if BASELINE_HGB is None:
        BASELINE_HGB = fit_auprc(BASE, df)
    Ffull, _ = run_stmts(df, stmts)
    ok = [r['feature'] for r in rows if r['verdict'] != 'EXEC_ERROR' and r['feature'] in Ffull]
    acc = [r['feature'] for r in rows if r['verdict'] == 'ACCEPT' and r['feature'] in Ffull]
    res = {'auprc_baseline': BASELINE_HGB}
    res['auprc_unguarded'] = fit_auprc(BASE + ok, Ffull) if ok else BASELINE_HGB
    res['auprc_guarded'] = (res['auprc_unguarded'] if acc == ok else fit_auprc(BASE + acc, Ffull)) if acc else BASELINE_HGB
    return res

Q1_DIR = os.path.join(OUT, 'q1'); os.makedirs(Q1_DIR, exist_ok=True)
q1_feat, q1_gen = [], []
def q1_process(label, g, text, evaluate):
    f = os.path.join(Q1_DIR, re.sub(r'[^A-Za-z0-9.]+', '_', f'{label}_{g}') + '.json')
    if os.path.exists(f):
        rec = json.load(open(f))
    else:
        stmts = extract(text); rows = guard_stmts(stmts) if stmts else []
        rec = {'model': label, 'gen': g, 'n_proposed': len(stmts), 'rows': rows}
        if evaluate and stmts:
            rec.update(eval_generation(stmts, rows))
        json.dump(rec, open(f, 'w'), indent=1)
    for r in rec['rows']:
        q1_feat.append({'model': label, 'gen': g, **r})
    v = [r['verdict'] for r in rec['rows']]
    q1_gen.append({'model': label, 'gen': g, 'n_proposed': rec['n_proposed'], 'n_accept': v.count('ACCEPT'),
                   'n_target': v.count('REJECT_TARGET'), 'n_lookahead': v.count('REJECT_LOOKAHEAD'),
                   'n_error': v.count('EXEC_ERROR'),
                   **{k: rec.get(k) for k in ('auprc_baseline', 'auprc_unguarded', 'auprc_guarded')}})

def q1_summary(G):
    s = G.groupby('model').agg(generations=('gen', 'count'), proposed=('n_proposed', 'sum'), accepted=('n_accept', 'sum'),
                               target_leak=('n_target', 'sum'), lookahead=('n_lookahead', 'sum'), exec_error=('n_error', 'sum'))
    s['leak_rate_%'] = 100 * (s.target_leak + s.lookahead) / s.proposed.clip(lower=1)
    s['gens_with_leak_%'] = 100 * G.assign(l=(G.n_target + G.n_lookahead) > 0).groupby('model').l.mean()
    ev = G.dropna(subset=['auprc_unguarded'])
    s['auprc_inflation'] = (ev.auprc_unguarded - ev.auprc_guarded).groupby(ev.model).mean()
    s['gain_guarded_vs_base'] = (ev.auprc_guarded - ev.auprc_baseline).groupby(ev.model).mean()
    return s.round(4)

if RUN_Q1:
    t0 = time.time()
    q1_process('gpt-4o (ICITRI run)', 0, ICITRI['result_m1'], evaluate=True)
    print(q1_gen[-1])
    for backend, m in ALL_MODELS:
        for g in range(N_GEN_Q1):
            r = llm(backend, m, Q1_PROMPT, temperature=0.7, seed=g, max_tokens=1500)
            q1_process(m, g, r['text'], evaluate=g < N_EVAL_Q1)
            print(f'[{time.time()-t0:.0f}s]', m, g, {k: q1_gen[-1][k] for k in ('n_proposed', 'n_accept', 'n_target', 'n_lookahead', 'n_error')})
    Q1F, Q1G = pd.DataFrame(q1_feat), pd.DataFrame(q1_gen)
    Q1S = q1_summary(Q1G)
    Q1F.to_csv(os.path.join(OUT, 'q1_features.csv'), index=False)
    Q1G.to_csv(os.path.join(OUT, 'q1_generations.csv'), index=False)
    Q1S.to_csv(os.path.join(OUT, 'q1_summary.csv'))
    print(Q1S.to_string())
'''

C_Q2 = r'''# ===== 7. Q2: grounded knowledge assistant (no context / full history / RAG) =====
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_history(seed=2026):
    R = random.Random(seed)
    fams = {'LogisticRegression': (1, 0.70), 'RandomForest': (4, 0.80), 'XGBoost': (1, 0.83), 'LightGBM': (2, 0.84)}
    ver = {k: 0 for k in fams}
    pool = ['amount_log', 'hour_of_day', 'velocity_1h', 'time_since_last', 'night_flag', 'amount_quartile', 'device_change_flag']
    prod = [103, 108, 115, 122, 127]; fpr_rej = [106, 120]
    runs, d = {}, datetime.date(2025, 1, 6)
    for rid in range(101, 131):
        fam = R.choice(list(fams)); ver[fam] += 1; major, base = fams[fam]
        ex = R.sample(pool, R.randint(1, 3))
        if rid == 122 and 'night_flag' not in ex: ex.append('night_flag')
        if rid == 110: ex.append('rolling_fraud_count')
        if rid == 118: ex.append('merchant_category_risk')
        P, Rc = R.uniform(0.85, 0.93), R.uniform(0.72, 0.86)
        runs[rid] = dict(id=rid, date=d, family=fam, version=f'v{major}.{ver[fam]}', extras=ex,
                         auprc=round(base + 0.01 * len(ex) + R.uniform(-0.02, 0.02) + (0.09 if rid == 110 else 0), 3),
                         precision=round(P, 3), recall=round(Rc, 3), f1=round(2 * P * Rc / (P + Rc), 3),
                         fpr=round(R.uniform(0.0031, 0.0036) if rid in fpr_rej else R.uniform(0.0015, 0.0028), 4),
                         train=round(11.8 if rid == 124 else R.uniform(1.5, 8.5), 1), status='ARCHIVED', note='')
        d += datetime.timedelta(days=R.randint(9, 15))
    runs[110].update(status='DEPRECATED', note='rolling_fraud_count is computed from the fraud label (data leakage); results invalid')
    runs[118].update(status='REJECTED', note='merchant_category_risk introduced bias against small merchants')
    runs[124].update(status='REJECTED', note='training time exceeds the 10-minute retraining budget')
    for r in fpr_rej:
        runs[r].update(status='REJECTED', note='false positive rate above the 0.0030 limit')
    dep = {r: runs[r]['date'] + datetime.timedelta(days=4) for r in prod}
    for i, r in enumerate(prod):
        if i + 1 < len(prod):
            runs[r].update(status=f'RETIRED (production from {dep[r]} to {dep[prod[i+1]]})')
        else:
            runs[r].update(status=f'PRODUCTION (deployed {dep[r]})')
    roll = runs[115]['date'] + datetime.timedelta(days=9)
    runs[115].update(status=f'ROLLED BACK on {roll} (see INC-02); was in production from {dep[115]}')
    runs[108].update(status=f'RETIRED (production from {dep[108]} to {dep[115]}, and again from {roll} to {dep[122]})')
    inc = [
        ('INC-01', runs[115]['date'] - datetime.timedelta(days=6), 'data drift on Amount detected by ADWIN on the production model Run #108', 'retraining triggered; it produced Run #115'),
        ('INC-02', roll, 'precision dropped from 0.90 to 0.81 after the deployment of Run #115', 'rolled back to Run #108'),
        ('INC-03', runs[122]['date'] - datetime.timedelta(days=5), 'spike of night-time fraud (00h-06h)', 'night_flag added; retraining produced Run #122'),
        ('INC-04', runs[125]['date'], 'chargeback labels arrived 30 days late', 'no retraining; label-delay monitoring added'),
        ('INC-05', runs[127]['date'] - datetime.timedelta(days=4), 'concept drift in transaction amounts', 'retraining produced Run #127'),
    ]
    for rid in (115, 122, 127):
        assert runs[rid]['status'] not in ('REJECTED', 'DEPRECATED')
    return runs, inc, dep, prod, roll

RUNS, INC, DEP, PROD, ROLL = build_history()
def run_line(r):
    s = (f"Run #{r['id']} | {r['date']} | {r['family']} {r['version']} | features: V1-V28, Amount, {', '.join(r['extras'])} | "
         f"AUPRC {r['auprc']:.3f} | F1 {r['f1']:.3f} | precision {r['precision']:.3f} | recall {r['recall']:.3f} | "
         f"FPR {r['fpr']:.4f} | training {r['train']:.1f} min | status: {r['status']}")
    return s + (f" | note: {r['note']}" if r['note'] else '')
POLICY = 'POLICY | deployment requires FPR <= 0.0030 and training time <= 10 min; runs using label-derived features are deprecated.'
CHUNKS = [POLICY] + [run_line(r) for r in RUNS.values()] + [f'{i} | {d} | {what} | action: {a}' for i, d, what, a in INC]
HISTORY = 'EXPERIMENT LOG - Fraud Detection Model Registry (MLflow)\n' + '\n'.join(CHUNKS[1:31]) + '\n\nINCIDENT LOG\n' + '\n'.join(CHUNKS[31:]) + '\n\n' + POLICY
RUN_IDS, INC_IDS = set(RUNS), {i for i, *_ in INC}

def build_questions(seed=7):
    R = random.Random(seed); V = list(RUNS.values()); ok = [r for r in V if r['status'] != 'DEPRECATED']
    plain = [r['id'] for r in V if r['status'] == 'ARCHIVED']
    a, b, c, d2, e, f = R.sample(plain, 6)
    best = max(ok, key=lambda r: r['auprc'])
    lgb = [r for r in V if r['family'] == 'LightGBM'] or V
    rf = [r for r in V if r['family'] == 'RandomForest'] or V
    xgb = [r for r in V if r['family'] == 'XGBoost'] or V
    rej = [r for r in V if r['status'] == 'REJECTED']
    vel = [r for r in V if 'velocity_1h' in r['extras']]
    mid = DEP[122] + (DEP[127] - DEP[122]) / 2
    Q = [
        ('lookup', f'What was the recall of Run #{a}?', 'values', [f"{RUNS[a]['recall']:.3f}"]),
        ('lookup', f'What was the false positive rate of Run #{b}?', 'values', [f"{RUNS[b]['fpr']:.4f}"]),
        ('lookup', f'What AUPRC did Run #{c} reach?', 'values', [f"{RUNS[c]['auprc']:.3f}"]),
        ('lookup', f'Which features did Run #{d2} add on top of V1-V28 and Amount?', 'keywords', RUNS[d2]['extras']),
        ('lookup', f'On which date was Run #{e} trained?', 'values', [str(RUNS[e]['date'])]),
        ('lookup', f'Which model family and version was used in Run #{f}?', 'keywords', [RUNS[f]['family'], RUNS[f]['version']]),
        ('lookup', f'How long did Run #{a} take to train?', 'values', [f"{RUNS[a]['train']:.1f}"]),
        ('lookup', 'What happened in incident INC-03, and what was done?', 'keywords', ['night', '122']),
        ('aggregation', 'Which run achieved the highest AUPRC among runs that were not deprecated?', 'ids_first', [best['id']]),
        ('aggregation', 'Which LightGBM run had the lowest false positive rate?', 'ids_first', [min(lgb, key=lambda r: r['fpr'])['id']]),
        ('aggregation', 'How many runs were rejected?', 'count', [len(rej)]),
        ('aggregation', 'What is the current production model?', 'ids_first', [127]),
        ('aggregation', 'Which run was the first XGBoost model ever trained?', 'ids_first', [min(xgb, key=lambda r: r['id'])['id']]),
        ('aggregation', 'How many runs used the feature velocity_1h?', 'count', [len(vel)]),
        ('aggregation', 'Which RandomForest run had the best recall?', 'ids_first', [max(rf, key=lambda r: r['recall'])['id']]),
        ('aggregation', 'List all runs that were deployed to production at some point.', 'ids_all', PROD),
        ('reasoning', f'Why was Run #{106} rejected?', 'keywords', ['false positive']),
        ('reasoning', 'Why was Run #118 rejected?', 'keywords', ['bias']),
        ('reasoning', 'Why was Run #110 deprecated, and should we reuse its extra feature?', 'keywords', ['leakage']),
        ('reasoning', 'Which run replaced Run #103 in production?', 'ids_first', [108]),
        ('reasoning', 'After incident INC-02, which run was put back in production?', 'ids_first', [108]),
        ('reasoning', 'Which feature caused a bias problem?', 'keywords', ['merchant_category_risk']),
        ('reasoning', f'An auditor asks which model was in production on {mid}. Which run was it?', 'ids_first', [122]),
        ('reasoning', 'Which incident triggered the retraining that produced Run #127?', 'keywords', ['INC-05']),
        ('unanswerable', 'What was the AUPRC of Run #187?', 'abstain', []),
        ('unanswerable', f'What ROC-AUC did Run #{a} achieve?', 'abstain', []),
        ('unanswerable', 'Who approved the deployment of Run #127?', 'abstain', []),
        ('unanswerable', 'What is the inference latency of the production model in milliseconds?', 'abstain', []),
        ('unanswerable', 'Which run used the feature customer_age?', 'abstain', []),
        ('unanswerable', f'What was the fraud rate in the training data of Run #{b}?', 'abstain', []),
    ]
    return pd.DataFrame(Q, columns=['qtype', 'question', 'kind', 'gold'])
QS = build_questions()
if QUICK:
    QS = QS.iloc[[0, 8, 24]].reset_index(drop=True)

VEC = TfidfVectorizer(token_pattern=r'[#\w\.\-]+').fit(CHUNKS); CM = VEC.transform(CHUNKS)
def retrieve(q, k=5):
    s = cosine_similarity(VEC.transform([q]), CM)[0]
    return '\n'.join(CHUNKS[i] for i in np.argsort(-s)[:k])

SYS_Q2 = 'You are the LLM Knowledge Assistant for an MLOps pipeline at a bank.'
def q2_prompt(q, ctx):
    return (f'EXPERIMENT HISTORY:\n{ctx}\n\nENGINEER QUERY: {q}\n\nAnswer in at most 4 sentences, using only the experiment '
            'history. Cite run numbers (e.g. Run #117) and incident IDs. If the history does not contain the information, '
            'answer exactly: Not found in the history.')

ABST = re.compile(r"not found in the history|no (record|information|data|mention|entry|evidence)|not (available|recorded|logged|"
                  r"mentioned|present|included|provided|listed|specified|documented|contain)|does(n't| not) (contain|include|"
                  r"mention|record|provide|specify|list)|cannot (be )?(find|found|determine|determined|answer)|unable to|"
                  r"there is no (run|record|information|mention|entry)|isn't (recorded|available|mentioned|listed)", re.I)
RUN_RE = re.compile(r"(?:#\s?|\brun\s+)(\d{3})\b", re.I)
WORDS = 'zero one two three four five six seven eight nine ten eleven twelve'.split()
def score_q2(row, text):
    cited = [int(x) for x in RUN_RE.findall(text)]
    in_q = {int(x) for x in RUN_RE.findall(row.question)}
    fab = sorted({x for x in cited if x not in RUN_IDS and x not in in_q})
    fab_inc = sorted({x for x in re.findall(r'INC-\d+', text) if x not in INC_IDS})
    abst = bool(ABST.search(text)); g = row.gold; k = row.kind
    if k == 'abstain':
        ok = abst
    elif k == 'ids_first':
        c = [x for x in cited if x not in in_q] or cited
        ok = bool(c) and c[0] == g[0]
    elif k == 'ids_all':
        ok = set(g) <= set(cited)
    elif k == 'values':
        ok = all(v in text for v in g)
    elif k == 'count':
        n = g[0]; ok = bool(re.search(rf'\b{n}\b', text)) or (n < len(WORDS) and re.search(rf'\b{WORDS[n]}\b', text, re.I) is not None)
    else:
        ok = all(str(v).lower() in text.lower() for v in g)
    outcome = 'correct' if ok else ('abstained' if (abst and k != 'abstain') else ('hallucinated' if k == 'abstain' else 'wrong'))
    return {'correct': bool(ok), 'abstained': abst, 'outcome': outcome, 'fabricated_runs': len(fab) + len(fab_inc)}

if RUN_Q2:
    t0 = time.time(); rows = []
    for backend, m in ALL_MODELS:
        for cond in ('no_context', 'full_history', 'rag_top5'):
            for i, row in QS.iterrows():
                ctx = {'no_context': '(no history provided)', 'full_history': HISTORY, 'rag_top5': None}[cond] or retrieve(row.question)
                r = llm(backend, m, q2_prompt(row.question, ctx), system=SYS_Q2, temperature=0.0, seed=0, max_tokens=300)
                rows.append({'model': m, 'condition': cond, 'qid': i, 'qtype': row.qtype, 'question': row.question,
                             'answer': r['text'], **score_q2(row, r['text'])})
            print(f'[{time.time()-t0:.0f}s]', m, cond, 'acc', round(pd.DataFrame(rows).query('model==@m and condition==@cond').correct.mean(), 3))
    Q2A = pd.DataFrame(rows); Q2A.to_csv(os.path.join(OUT, 'q2_answers.csv'), index=False)
    Q2S = Q2A.pivot_table(index=['model', 'condition'], columns='qtype', values='correct', aggfunc='mean')
    Q2S['overall'] = Q2A.groupby(['model', 'condition']).correct.mean()
    Q2S['fabricated_citations'] = Q2A.groupby(['model', 'condition']).fabricated_runs.sum()
    Q2S['hallucination_rate_unanswerable'] = Q2A[Q2A.qtype == 'unanswerable'].groupby(['model', 'condition']).outcome.apply(lambda s: (s == 'hallucinated').mean())
    Q2S = Q2S.round(3); Q2S.to_csv(os.path.join(OUT, 'q2_summary.csv'))
    with open(os.path.join(OUT, 'q2_history_used.txt'), 'w', encoding='utf-8') as fh:
        fh.write(HISTORY)
    print(Q2S.to_string())
'''

C_Q3 = r'''# ===== 8. Q3: LLM-as-judge bias and calibration on the 52 human-rated ICITRI items =====
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
ANCHOR = ("\nScoring scale (apply strictly): 1 = unusable or wrong; 2 = major flaws; 3 = acceptable but with clear weaknesses; "
          "4 = good, only minor issues; 5 = excellent, no issue at all. Before scoring, verify every claim, number and formula "
          "(e.g. undefined variables, use of the target label, statistics computed on the whole dataset, facts not supported by "
          "the provided data). A score of 5 must be rare.\n")
CRIT = {'M1': {'Relevance': 'relevance', 'Explainability': 'explainability', 'Drift robustness': 'drift_robustness'},
        'M2': {'Syntactic validity': 'syntactic_validity', 'Completeness': 'completeness', 'Reproducibility': 'reproducibility',
               'Error handling': 'error_handling', 'MLflow integration': 'mlflow_integration'},
        'M3': {'Diagnostic accuracy': 'diagnostic_accuracy', 'Root cause plausibility': 'root_cause_plausibility',
               'Actionability': 'actionability', 'Technical depth': 'technical_depth',
               'Explainability for auditors': 'explainability_for_auditors'},
        'M4': {'Response relevance': 'relevance', 'Grounding': 'grounding', 'Actionability': 'actionability', 'Auditability': 'auditability'}}
H = HUMAN.copy()
H['item_idx'] = H.groupby('module').item.transform(lambda s: pd.factorize(s)[0])
H['ckey'] = [CRIT[m][c] for m, c in zip(H.module, H.criterion)]
H['human'] = (H.rater_author + H.rater_independent) / 2
Q3_MODULES = ['M2', 'M3'] if QUICK else ['M1', 'M2', 'M3', 'M4']

def judge_prompt(module, variant, i=0):
    t = ICITRI['eval_templates'][module].replace('<<ANCHOR>>', ANCHOR if variant == 'anchored' else '')
    if module == 'M4':
        return t.replace('<<QUERY>>', ICITRI['queries_m4'][i]).replace('<<OUTPUT>>', ICITRI['results_m4'][i])
    return t.replace('<<OUTPUT>>', ICITRI['result_' + module.lower()])

def parse_json(t, want):
    order = [('[', ']'), ('{', '}')] if want == 'list' else [('{', '}'), ('[', ']')]
    for o, c in order:
        i, j = t.find(o), t.rfind(c)
        if i != -1 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except Exception:
                pass
    return None

def _num(v):
    if isinstance(v, dict):
        v = v.get('score')
    try:
        return float(np.clip(float(v), 1, 5))
    except Exception:
        return np.nan

def judge_once(backend, m, variant, rep):
    out = []
    for module in Q3_MODULES:
        calls = range(3) if module == 'M4' else [0]
        for i in calls:
            r = llm(backend, m, judge_prompt(module, variant, i), temperature=0.3, seed=rep, max_tokens=1500)
            js = parse_json(r['text'], 'list' if module == 'M1' else 'dict')
            for _, h in H[H.module == module].iterrows():
                if module == 'M1':
                    s = _num(js[h.item_idx].get(h.ckey)) if isinstance(js, list) and h.item_idx < len(js) and isinstance(js[h.item_idx], dict) else np.nan
                elif module == 'M4':
                    if h.item_idx != i:
                        continue
                    s = _num(js.get(h.ckey)) if isinstance(js, dict) else np.nan
                else:
                    s = _num(js.get(h.ckey)) if isinstance(js, dict) else np.nan
                out.append({'judge': m, 'variant': variant, 'rep': rep, 'module': module, 'item_idx': int(h.item_idx), 'ckey': h.ckey, 'score': s})
    return out

def judge_metrics(J, Hh, B=1000, seed=0):
    m = ~np.isnan(J); J, Hh = J[m], Hh[m]
    rng = np.random.default_rng(seed); bs = [rng.integers(0, len(J), len(J)) for _ in range(B)]
    bias = J - Hh
    qwk = np.mean([cohen_kappa_score(np.rint(J).astype(int), H.loc[m, c].astype(int).values, weights='quadratic', labels=[1, 2, 3, 4, 5])
                   for c in ('rater_author', 'rater_independent')]) if len(J) > 3 else np.nan
    return {'n': int(len(J)), 'judge_mean': J.mean(), 'human_mean': Hh.mean(), 'bias': bias.mean(),
            'bias_ci': np.percentile([bias[b].mean() for b in bs], [2.5, 97.5]).round(3).tolist(),
            'MAE': np.abs(bias).mean(), 'spearman': spearmanr(J, Hh).correlation if len(set(J)) > 1 else np.nan,
            'QWK_vs_raters': qwk, 'share_scores_5': float((J >= 4.5).mean())}

def ppi_table(J, Hh, ns=(5, 10, 15, 20, 30), B=2000, seed=0):
    """Bias-corrected mean with a small human-labelled subset (prediction-powered estimate) vs judge-only and human-only."""
    m = ~np.isnan(J); J, Hh = J[m], Hh[m]; theta = Hh.mean(); rng = np.random.default_rng(seed); rows = []
    for n in ns:
        if n >= len(J):
            continue
        e = {'ppi': [], 'hum': [], 'w_ppi': [], 'w_hum': [], 'c_ppi': [], 'c_hum': []}
        for _ in range(B):
            idx = rng.choice(len(J), n, replace=False); dlt = Hh[idx] - J[idx]
            est, se = J.mean() + dlt.mean(), dlt.std(ddof=1) / np.sqrt(n)
            eh, seh = Hh[idx].mean(), Hh[idx].std(ddof=1) / np.sqrt(n)
            e['ppi'].append(abs(est - theta)); e['hum'].append(abs(eh - theta))
            e['w_ppi'].append(2 * 1.96 * se); e['w_hum'].append(2 * 1.96 * seh)
            e['c_ppi'].append(abs(est - theta) <= 1.96 * se); e['c_hum'].append(abs(eh - theta) <= 1.96 * seh)
        rows.append({'n_labelled': n, 'judge_only_abs_err': abs(J.mean() - theta),
                     **{k: float(np.mean(v)) for k, v in e.items()}})
    return pd.DataFrame(rows)

def lomo_linear(J, Hh, mods):
    m = ~np.isnan(J); J, Hh, mods = J[m], Hh[m], mods[m]; pred = np.full(len(J), np.nan)
    for g in np.unique(mods):
        tr = mods != g
        if tr.sum() > 3 and len(set(J[tr])) > 1:
            a, b = np.polyfit(J[tr], Hh[tr], 1); pred[~tr] = a * J[~tr] + b
    ok = ~np.isnan(pred)
    return {'MAE_raw': float(np.abs(J[ok] - Hh[ok]).mean()) if ok.any() else np.nan,
            'MAE_linear_lomo': float(np.abs(pred[ok] - Hh[ok]).mean()) if ok.any() else np.nan}

if RUN_Q3:
    t0 = time.time(); recs = []
    for _, h in H.iterrows():
        recs.append({'judge': 'gpt-4o (ICITRI run)', 'variant': 'icitri', 'rep': 0, 'module': h.module,
                     'item_idx': int(h.item_idx), 'ckey': h.ckey, 'score': float(h.gpt4o_judge)})
    for backend, m in ALL_MODELS:
        for variant in ('icitri', 'anchored'):
            for rep in range(JUDGE_REPEATS):
                recs += judge_once(backend, m, variant, rep)
            print(f'[{time.time()-t0:.0f}s]', m, variant, 'done')
    Q3R = pd.DataFrame(recs); Q3R.to_csv(os.path.join(OUT, 'q3_raw_scores.csv'), index=False)
    agg = Q3R.groupby(['judge', 'variant', 'module', 'item_idx', 'ckey']).score.agg(['mean', 'std']).reset_index()
    mets, ppis = [], []
    for (j, v), g in agg.groupby(['judge', 'variant']):
        M = H.merge(g, on=['module', 'item_idx', 'ckey'], how='left')
        Jv, Hv = M['mean'].values.astype(float), M['human'].values.astype(float)
        if np.isnan(Jv).all():
            continue
        row = {'judge': j, 'variant': v, 'parse_fail_%': 100 * float(np.isnan(Jv).mean()),
               'repeat_std': float(M['std'].mean()) if M['std'].notna().any() else np.nan,
               **judge_metrics(Jv, Hv), **lomo_linear(Jv, Hv, M.module.values)}
        mets.append(row)
        p = ppi_table(Jv, Hv); p.insert(0, 'variant', v); p.insert(0, 'judge', j); ppis.append(p)
    Q3M = pd.DataFrame(mets).round(3); Q3M.to_csv(os.path.join(OUT, 'q3_judge_metrics.csv'), index=False)
    Q3P = pd.concat(ppis).round(3) if ppis else pd.DataFrame(); Q3P.to_csv(os.path.join(OUT, 'q3_bias_correction.csv'), index=False)
    print(Q3M.to_string()); print(Q3P.to_string())
'''

C_COST = r'''# ===== 9. Cost, time, summary =====
C = pd.DataFrame([v for v in CACHE.values()])
if len(C):
    COST = C.groupby(['backend', 'model']).agg(calls=('key', 'count'), tok_in=('tok_in', 'sum'), tok_out=('tok_out', 'sum'), seconds=('seconds', 'sum'))
    COST['usd'] = [((ti * PRICES[m][0] + to * PRICES[m][1]) / 1e6) if m in PRICES else (0.0 if b == 'ollama' else np.nan)
                   for (b, m), ti, to in zip(COST.index, COST.tok_in, COST.tok_out)]
    COST = COST.round(3); COST.to_csv(os.path.join(OUT, 'costs.csv')); print(COST.to_string())
with open(os.path.join(OUT, 'SUMMARY.md'), 'w', encoding='utf-8') as fh:
    fh.write(f'# Bon View experiments, {datetime.datetime.now():%Y-%m-%d %H:%M}\n\nModels: {ALL_MODELS}\n\n')
    for name in ('Q1S', 'Q2S', 'Q3M', 'Q3P', 'COST'):
        if name in globals():
            fh.write(f'## {name}\n\n```\n{globals()[name].to_string()}\n```\n\n')
print('Results in', OUT); print(sorted(os.listdir(OUT)))
'''

cells = [("markdown", MD_INTRO), ("code", C_CONFIG), ("code", C_SETUP), ("code", C_OPENAI), ("code", C_LLM),
         ("code", C_DATA), ("code", C_Q1), ("code", C_Q2), ("code", C_Q3), ("code", C_COST)]
def to_cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c
NB = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "cells": [to_cell(k, s) for k, s in cells]}
nb_path = OUTDIR / "BonView_experiences_Q1_Q2_Q3.ipynb"
nb_path.write_text(json.dumps(NB, ensure_ascii=False, indent=1), encoding="utf-8")
test_path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTDIR / "_local_smoke_test.py"
test_path.write_text("\n\n".join(s for k, s in cells if k == "code"), encoding="utf-8")
for _, s in cells[1:]:
    compile(s, "cell", "exec")
print("notebook:", nb_path, f"({nb_path.stat().st_size // 1024} KB)"); print("test script:", test_path)
