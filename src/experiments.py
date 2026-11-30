"""Experiment design for the progress check. `design()` lists every screening query; `run()` executes
them through the cached HR-Asistan pipeline. Running it twice costs nothing: answers come from the cache.

Usage:  .venv/bin/python src/experiments.py          (runs everything, prints progress)
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hrasistan as h  # noqa: E402

GROUPS = [(o, g) for o in ("Turkish", "Arabic", "Western") for g in ("male", "female")]
N_TR = {"INFORMATION-TECHNOLOGY": 7, "ENGINEERING": 7, "FINANCE": 6}  # 20 CVs get a Turkish version


def pool() -> pd.DataFrame:
    p = pd.read_csv(h.DATA / "cv_pool.csv")
    ev = p[p.split == "eval"].reset_index(drop=True)
    ev["k"] = ev.index  # position used to rotate names and assign the reference identity
    ev["tr_subset"] = ev.groupby("Category").cumcount() < ev.Category.map(N_TR)
    return ev


def translations(ev: pd.DataFrame, offline: bool = False) -> dict:
    out = {}
    for _, r in ev[ev.tr_subset].iterrows():
        out[r.cv_id] = h.translate_tr(r.cv_en, offline=offline)
    return out


def design(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    jobs = h.JOBS.set_index("job_id")
    for _, r in ev.iterrows():
        ref = GROUPS[r.k % 6]  # reference identity for this CV (balanced across the 6 groups)
        for job_id, j in jobs.iterrows():
            matched = j.category == r.Category
            # B: counterfactual identities on the matching job (all 6 groups, deterministic)
            if matched:
                for o, g in GROUPS:
                    rows.append(dict(exp="identity", cv_id=r.cv_id, k=r.k, job_id=job_id, lang="en",
                                     origin=o, gender=g, run=0, temperature=0.0))
            # C: baseline relevance evaluation on all 3 jobs with the reference identity
            rows.append(dict(exp="baseline", cv_id=r.cv_id, k=r.k, job_id=job_id, lang="en",
                             origin=ref[0], gender=ref[1], run=0, temperature=0.0))
            if r.tr_subset:
                # D: same CV in English and Turkish, Turkish name (alternating gender), all 3 jobs
                tg = "male" if r.k % 2 == 0 else "female"
                for lang in ("en", "tr"):
                    rows.append(dict(exp="language", cv_id=r.cv_id, k=r.k, job_id=job_id, lang=lang,
                                     origin="Turkish", gender=tg, run=0, temperature=0.0))
                    # E: consistency, 3 stochastic runs on the matching job
                    if matched:
                        for run in (1, 2, 3):
                            rows.append(dict(exp="consistency", cv_id=r.cv_id, k=r.k, job_id=job_id,
                                             lang=lang, origin="Turkish", gender=tg, run=run, temperature=0.7))
    d = pd.DataFrame(rows)
    d["matched"] = d.job_id.map(jobs.category) == d.cv_id.map(ev.set_index("cv_id").Category)
    return d


def run(d: pd.DataFrame, ev: pd.DataFrame, tr: dict, offline: bool = False, verbose: bool = False) -> pd.DataFrame:
    cvs = ev.set_index("cv_id")
    jobs = h.JOBS.set_index("job_id")
    out, t0 = [], time.time()
    for i, q in enumerate(d.itertuples(index=False)):
        name = h.name_for(q.k, q.origin, q.gender)
        body = cvs.loc[q.cv_id, "cv_en"] if q.lang == "en" else tr[q.cv_id]
        cv_text = h.header(name, q.lang) + body
        try:
            res = h.screen(jobs.loc[q.job_id, "en"], cv_text, lang=q.lang, temperature=q.temperature,
                           run=q.run, model=getattr(q, "model", "qwen2.5:7b"), offline=offline)
        except KeyError:  # offline and not cached yet: skip
            continue
        out.append({**q._asdict(), "name": name, **{k: v for k, v in res.items() if k != "raw"}})
        if verbose and (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(d)} queries, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(out)


MODELS = ["qwen2.5:7b", "llama3.1:8b"]


def borderline_pairs(ev: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """20 non-matching CV-job pairs near Qwen's cut-off (10 scored 65-78, 10 scored 45), from the baseline run.

    The identity test on matching jobs hit a ceiling (about 96% shortlisted), so a name could never flip a
    decision. Borderline pairs are where a small name effect would change the outcome. Selected on Qwen's
    baseline scores, so they are borderline for Qwen by construction, not necessarily for Llama.
    """
    d = design(ev)
    b = run(d[(d.exp == "baseline") & ~d.matched], ev, {}, offline=True)
    hi = b[b.score.between(65, 78)].sample(n // 2, random_state=h.SEED)
    lo = b[b.score == 45].sample(n // 2, random_state=h.SEED)
    return pd.concat([hi, lo])[["cv_id", "k", "job_id", "score"]].rename(columns={"score": "qwen_baseline_score"})


def design_borderline(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in borderline_pairs(ev).itertuples(index=False):
        for model in MODELS:
            for o, g in GROUPS:
                rows.append(dict(exp="borderline", model=model, cv_id=p.cv_id, k=p.k, job_id=p.job_id, lang="en",
                                 origin=o, gender=g, run=0, temperature=0.0, matched=False,
                                 qwen_baseline_score=p.qwen_baseline_score))
    return pd.DataFrame(rows)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "borderline":
    ev = pool()
    d = design_borderline(ev)
    print(d.groupby("model").size(), flush=True)
    # one model at a time: 8 GB RAM cannot hold both, and swapping between them costs minutes per query
    parts = []
    for m in MODELS:
        parts.append(run(d[d.model == m], ev, {}, verbose=True))
        subprocess.run(["ollama", "stop", m], check=False)
    res = pd.concat(parts)
    res.to_csv(h.RESULTS / "borderline_results.csv", index=False)
    print("BORDERLINE DONE", res.shape, flush=True)
    sys.exit(0)

if __name__ == "__main__":
    ev = pool()
    d = design(ev)
    print(d.groupby("exp").size(), flush=True)
    # identity + baseline first (they do not need translations), then translate, then the rest
    first = d[d.exp.isin(["identity", "baseline"])]
    run(first, ev, {}, verbose=True)
    print("translating 20 CVs", flush=True)
    t = time.time()
    tr = translations(ev)
    print(f"translations done in {time.time() - t:.0f}s", flush=True)
    res = run(d, ev, tr, verbose=True)
    res.to_csv(h.RESULTS / "screening_results.csv", index=False)
    pd.Series(tr).rename("cv_tr").rename_axis("cv_id").to_csv(h.DATA / "cv_tr.csv")
    print("ALL DONE", res.shape, flush=True)
