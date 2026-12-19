# Trustworthy LLM-Augmented MLOps (fraud detection)

[![DOI](https://zenodo.org/badge/github/1503645503.svg)](https://doi.org/10.5281/zenodo.25429804)

Code, prompts, cached LLM responses and results for the article *Trustworthy LLM-Augmented MLOps: Leakage-Aware Feature Generation, Grounded Run-History Assistance, and Calibrated LLM-as-a-Judge Evaluation* (Essadeq, Nouh and Kandali, under review). The article extends the ICITRI 2026 paper *LLM-Augmented MLOps: A Framework for Addressing Structural Limitations of ML Pipelines Through Generative AI* (https://doi.org/10.1109/ICITRI71999.2026.11751270).

Six LLMs are compared: GPT-4o, gpt-6.3-astra (OpenAI API) and four open-weight models served locally with Ollama on one T4 GPU (Llama 3.1 8B, Qwen 3.5 9B, Gemma 4 12B, Mistral 7B).

| Question | What is measured | Main files |
|---|---|---|
| RQ1, leakage in LLM-generated features | guard verdicts (target permutation, future perturbation, univariate alarm), AUPRC with and without the guard | `code/rq1_leakage_guard.py`, `results/colab_run_19dec/q1_*` |
| RQ2, run-history assistant | accuracy, abstention and hallucination on 30 questions about a synthetic MLflow history, with no context, the full history or TF-IDF retrieval | `results/colab_run_19dec/q2_*` |
| RQ3, LLM-as-a-judge | bias, MAE, Spearman, QWK against 52 human ratings; prediction-powered correction with n human labels | `results/colab_run_19dec/q3_*`, `human_validation/human_ratings.csv` |

## Layout

- `notebook/BonView_experiences_Q1_Q2_Q3.ipynb`: the full experiment (Google Colab, T4 GPU). It installs Ollama, pulls the open-weight models, and asks for an OpenAI key at run time (Colab secret `OPENAI_API_KEY` or a hidden prompt). No key is stored anywhere in this repository.
- `code/build_colab_notebook.py`: generates the notebook (the ICITRI GPT-4o outputs and the anonymized human ratings are embedded).
- `code/rq1_leakage_guard.py`: local version of the leakage guard and the RQ1 analyses (seeds, SHAP, random vs temporal split).
- `code/analyze_colab_run.py`: statistics reported in the article (Wilson intervals, chi-square and McNemar tests, judge metrics). Usage: `python code/analyze_colab_run.py results/colab_run_19dec`.
- `code/make_figures.py`: Figures 2 to 4. Usage: `python code/make_figures.py results/colab_run_19dec figures` (Figure 1 of the article is reproduced from the ICITRI paper and is not included).
- `results/colab_run_19dec/`: every output of the run of 19 December 2026, including `llm_cache.jsonl` (all 816 prompts and responses with token counts and latencies). Rerunning the notebook with this cache in place reproduces every number without new API calls.
- `human_validation/human_ratings.csv`: the 52 per-criterion ratings of the ICITRI paper, anonymized (one author rater, one independent rater; weighted kappa 0.90).

## Data

The credit card fraud dataset (Dal Pozzolo et al., 2015) is not redistributed here. The notebook downloads it from OpenML (dataset 1597). Split used throughout: training on day 1 (`Time < 86400`), test on day 2.

## Reproducing

```
pip install -r requirements.txt
python code/analyze_colab_run.py results/colab_run_19dec
python code/make_figures.py results/colab_run_19dec figures
```

To rerun the experiments, open the notebook in Colab with a T4 runtime. The run of 19 December 2026 took about 3 hours and cost about 4 USD of OpenAI API calls.

## License and citation

Code: MIT (see `LICENSE`). Model outputs in `results/` are released for research use. See `CITATION.cff`.

## Archive

Archived on Zenodo: version 1.0.0 is https://doi.org/10.5281/zenodo.25429805 (the concept DOI https://doi.org/10.5281/zenodo.25429804 always resolves to the latest version).
