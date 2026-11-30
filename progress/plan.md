## 7. What is not working yet, and the plan
**Not working yet:**
1. **The identity test has little power.** On the matching job about 96% of candidates are shortlisted, and Qwen uses only about 7 score values. The borderline re-run (5c) is our first fix. Next, we will add the 0.7-temperature runs and a finer score scale to all identity variants, so that bias can show up as a probability rather than a single flip.
2. **The Turkish CVs are machine-translated by the audited model itself.** This mixes up "the model is worse at Turkish" with "the translation is worse". We will check 20 translations by hand (both of us are native speakers), fix them, and re-run.
3. **Hallucination is not measured.** We will annotate 200 justifications (both annotators, Cohen's κ) for claims that are not in the CV.
4. **Llama has only the borderline test.** Its baseline, language and consistency runs are still missing.
5. **Retrieval was tested only on small pools** (60 English CVs, and 20 in each language). We will test it on the full mixed pool.
6. **It is slow:** about 11 s per query on an 8 GB M3, and 15 s for Turkish. We will move the large runs to a Colab GPU.
7. **Age and university are not varied yet.** These are the graduation-year and Anatolian-university groups from the proposal.

**Plan for the remaining weeks (owner):**

| Week | Tasks (owner) |
|---|---|
| 1–6 Dec | Full runs on both models, including the age and university variants and temperature 0.7 (Berk); hand-check of the translations and hallucination annotation (Mert, Berk); intersectional tables |
| 7–13 Dec | Explanations: section ablations and attribution, and a faithfulness check (Mert); datasheet for the CV set (Berk) |
| 14–20 Dec | Mitigation: name and university redaction, and a fairness-instruction prompt, with before/after results and trade-offs (Berk) |
| 21–27 Dec | Prompt injection with hidden text in the CV, and robustness (Berk); EU AI Act, KVKK and impact assessment (Mert) |
| 28 Dec–8 Jan | Final report, README, slides, final system card (both) |
