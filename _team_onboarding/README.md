# Team onboarding – start here

> **This folder is only for our group.** It explains the project so that the report writers
> can understand it without reading the code. Nothing outside this folder links to it, so the
> whole folder can be deleted before submission without breaking anything.

## Who should read what

| If you are… | Read these, in this order |
|---|---|
| New to the project | 1 → 2 → 9 (about 45 minutes) |
| Writing the report | 1 → 2 → 3 → 5 → 6 (keep 9 open) |
| Presenting the demo | 1 → 4 → 7 |
| Writing your reflection | 8 |

## Files in this folder

| # | File | What it gives you |
|---|---|---|
| 1 | [`01_PROJECT_OVERVIEW.md`](01_PROJECT_OVERVIEW.md) | The assignment in plain words, what we built, headline results, who does what |
| 2 | [`02_STAGE_BY_STAGE.md`](02_STAGE_BY_STAGE.md) | Every pipeline stage: what it does, why it exists, which brief requirement it answers, the numbers, and where the evidence is |
| 3 | [`03_DECISION_LOG.md`](03_DECISION_LOG.md) | Every design decision: options considered, what we chose, why, and the evidence |
| 4 | [`04_RUN_IT_YOURSELF.md`](04_RUN_IT_YOURSELF.md) | Step-by-step Windows guide to run the pipeline and see MLflow, with what you should see at each step |
| 5 | [`05_REPORT_OUTLINE.md`](05_REPORT_OUTLINE.md) | Section-by-section report plan: word budget, points to make, evidence, figures/tables, example sentences, which references to cite, and who writes what |
| 6 | [`06_REFERENCES_AND_EVIDENCE.md`](06_REFERENCES_AND_EVIDENCE.md) | APA 7 reference list and an evidence table showing exactly where each cited claim appears in its source |
| 7 | [`07_DEMO_SCRIPT.md`](07_DEMO_SCRIPT.md) | 8–10 minute presentation plan |
| 8 | [`08a_REFLECTION_PIPELINE_LEAD.md`](08a_REFLECTION_PIPELINE_LEAD.md), [`08b_REFLECTION_DATA_VALIDATION.md`](08b_REFLECTION_DATA_VALIDATION.md), [`08c_REFLECTION_MONITORING_GOVERNANCE.md`](08c_REFLECTION_MONITORING_GOVERNANCE.md) | One reflection template per member: Juns (platform, tracking and integration), Writer A (data, validation and baseline), Writer B (monitoring, trigger and governance) |
| 9 | [`09_GLOSSARY.md`](09_GLOSSARY.md) | Plain-English meaning of every technical term used in the project |

## Ground rules for the report

1. **Every number must come from a file in `reports/` on GitHub.** The stage notes (file 2) tell you
   which file, and file 5, section 5.0b, lists every figure and table with the file it comes from.
   Reruns on Linux (GitHub Actions, Docker) give the same numbers apart from training time; a native
   Windows run gives the same decisions but slightly different XGBoost figures, so never quote your
   own run.
2. **Write in your own words.** The example sentences in file 5 show the register and the point
   to make; rewrite them. The brief says the writing must reflect our own understanding.
3. **Only cite what is in file 6**, and cite it for the claim listed there. If you want to add a
   source, add it to file 6 with its exact location first.
4. **Record your AI use** in `docs/AI_USE_LOG.md` as you go (prompt + what it gave you + what
   you changed). The report needs a separate AI declaration section with sample prompts and outputs.
5. **Spelling:** British English (colour, organise, modelling, labelled); write "percent" as one word.
