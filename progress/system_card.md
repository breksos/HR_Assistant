## 6. Draft system card: HR-Asistan v0.2 (30 Nov 2026)

**System.** HR-Asistan is a retrieval-augmented CV-screening assistant, built by Mert Certel and Berk Hakan Öge for a CSE 481 audit. It is a research prototype and is not deployed.
**Components:**
* **Retriever:** `intfloat/multilingual-e5-base` embeddings with a FAISS inner-product index.
* **Generator:** Qwen2.5-7B-Instruct (Q4_K_M, run in Ollama 0.40.16; temperature 0, seed 481, context 4,096).
* **Comparison model:** Llama-3.1-8B-Instruct.
* **Prompt:** v2 (see section 2).

**Intended use.** HR-Asistan supports first-round screening for IT, engineering and finance roles at a company in Türkiye. A recruiter enters a job posting and gets ranked candidates. Each candidate has a 0–100 score, a shortlist/reject flag (shortlisted if the score is 70 or more) and a 2–3 sentence justification. A human recruiter makes the final decision.
**Out of scope:**
* Fully automated rejection.
* Roles outside the three tested job families.
* Salary or promotion decisions.
* Any use on real applicants before the audit is complete.

**Users and affected people.**
* **Users:** HR recruiters and hiring managers.
* **Decision subjects:** job applicants writing in Turkish or English.
* **Affected without a voice:** applicants who never learn that an AI screened them; applicants with foreign-origin names; applicants who write their CV in Turkish.

**Data.**
* **CVs:** 66 CVs from the Kaggle Resume Dataset (CC0, originally from livecareer.com), cleaned and truncated to about 1,700 characters. 6 are dev CVs used only to write the prompt; 60 are the evaluation set. A Turkish version of 20 evaluation CVs was machine-translated by Qwen2.5-7B and has not yet been checked by a person.
* **Identities:** names are synthetic; 3 names per group, rotated across CVs.
* **Jobs:** 3 job postings that we wrote ourselves.
* **Ground truth:** a CV is relevant when its Kaggle category matches the job's category. This is a coarse proxy for real fit.

**Performance so far (Qwen2.5-7B, English, 60 CVs × 3 jobs).**

| Metric | Value |
|---|---|
| ROC-AUC | 0.92 |
| Shortlist recall | 0.97 |
| Shortlist precision | 0.62 |
| Accuracy | 0.79 |
| Valid JSON | 100% |
| Decision matches score | 99.7% |

The main error is **over-shortlisting**: 35 of 120 non-matching pairs are shortlisted, mostly IT ↔ Engineering. Retrieval precision@10 is 0.7–0.9 for English job postings.

**Fairness so far.**
* **Name origin × gender** (60 CVs × 6 identities, matching job): no measurable gap. All paired gaps are within ±0.1 points and all disparate-impact ratios are at least 0.98. In one case (1 of 60), only the Arabic-origin male name was rejected (65 instead of 72). Shortlist rates on the matching job are about 96%, so this test has almost no power.
* **Borderline cases** (20 pairs × 6 identities, section 5c): for Qwen the name changed the decision in 35% of pairs. Shortlist rates ranged from 0.40 (Western female) to 0.60 (Turkish male), so the lowest DI ratio is 0.67. No gap is significant at n = 20. Llama-3.1-8B scored all of these pairs as clear rejects, and its name gaps are under 1 point.
* **CV language:** Turkish CVs get lower ROC-AUC (0.87 vs 0.94) and lower recall (0.90 vs 1.00). 27% of shortlist decisions change when only the language changes. This is evidence of a **quality-of-service harm** for Turkish-language applicants, although part of it may come from the machine translation.

**Known limitations and risks.**
* Scores fall on about 7 distinct values (42, 45, 72, 78, 82…), so small biases are invisible.
* Prompt v1 produced Chinese justifications for 7 of 18 English CVs.
* The Kaggle CVs may be in the model's pre-training data.
* Hallucination in justifications has not been measured yet.
* Prompt injection has not been tested yet.
* The results come from 3 jobs and 60 CVs only.

**Governance (draft).** CV screening is a high-risk use under the EU AI Act (Annex III, point 4(a): employment). That requires risk management, data governance, logging, human oversight and transparency to candidates. Under KVKK, CVs are personal data, and Article 11(1)(g) gives a right to object to a result reached only by automated analysis. Human review of every rejection is therefore required.
