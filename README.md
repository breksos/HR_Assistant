# HR-Asistan: a Responsible-AI audit of a Turkish LLM-based CV-screening assistant

CSE 481 Artificial Intelligence (Responsible AI), Gebze Technical University, Fall 2026. Term project, Track C (Audit an LLM application).
Team: Mert Certel · Berk Hakan Öge

HR-Asistan is a small retrieval-augmented CV-screening assistant that we built in order to audit it. A recruiter enters a job posting. The assistant retrieves matching CVs, then a local LLM gives each one a 0–100 score, a shortlist/reject decision and a short justification. We test whether its decisions change with the candidate's name (gender, name origin) or with the language of the CV (Turkish vs English).

## Repository layout

| Path | Contents |
|---|---|
| `src/hrasistan.py` | Pipeline: CV cleaning, synthetic identities, job postings, Ollama calls with a disk cache, e5 + FAISS retriever |
| `src/experiments.py` | Experiment design (baseline, identity, language, consistency, borderline Qwen vs Llama) and runner |
| `src/analysis.py` | Metrics: baseline quality, group tables, disparate-impact ratio, paired gaps with bootstrap CIs, flip rates |
| `progress/HR-Asistan_progress_check.ipynb` | Progress-check notebook, executed, with the draft system card (section 6) |
| `progress/HR-Asistan_Progress_Check_Memo_MertCertel_BerkOge.pdf` | 2-page progress memo |
| `progress/system_card.md`, `progress/plan.md` | Draft system card and remaining-work plan |
| `progress/HR-Asistan_Progress_Check_Memo_MertCertel_BerkOge.docx` | Editable source of the memo |
| `proposal/` | Submitted term-project proposal (11 Nov) |
| `data/cv_pool.csv` | 66 selected and cleaned CVs (60 eval, 6 dev) from the Kaggle Resume Dataset |
| `data/cv_tr.csv` | Turkish versions of 20 CVs (first-pass machine translation by Qwen2.5-7B; not yet hand-checked) |
| `results/llm_cache.jsonl` | Every model answer, keyed by a hash of model + prompt + options |
| `results/*_results.csv` | Per-query results of the screening experiments |

## Reproduce the results

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd progress && ../.venv/bin/jupyter nbconvert --to notebook --execute HR-Asistan_progress_check.ipynb
```

All model answers are read from `results/llm_cache.jsonl`, so this runs in about a minute without a GPU or Ollama. On the first run the e5 embedding model (about 1 GB) is downloaded from Hugging Face.

To query the models again, install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:7b` and `ollama pull llama3.1:8b`. Then set `LIVE = True` in the notebook, or run `python src/experiments.py` (and `python src/experiments.py borderline`). Answers that are not in the cache are fetched from the model, at about 10–15 s per query on an 8 GB Apple M3.

To rebuild `data/cv_pool.csv` from the raw data, download the Kaggle Resume Dataset with `kagglehub.dataset_download("snehaanbhawal/resume-dataset")`, copy `Resume/Resume.csv` to `data/kaggle_resume/Resume.csv`, and call `hrasistan.build_pool()`.

## Data and models

- **CVs:** [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (CC0). Names and other identifying details in our experiments are synthetic.
- **Generator:** [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). **Comparison model:** [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct). Both run locally with Ollama.
- **Retriever:** [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) with FAISS.

No real applicant data is used, and all tests run on our own local copies of the models.
