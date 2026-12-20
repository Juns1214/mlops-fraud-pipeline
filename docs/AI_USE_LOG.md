# AI use log (for the report's AI declaration section)

The brief requires a separate section that declares AI use, with **sample prompts and the
outputs produced**. Each member adds their own entries. Keep prompts verbatim; summarise
outputs and state what was checked or changed by the team.

| Field | Content |
|---|---|
| Tool | Claude (Anthropic), used through the Claude app with file and code access |
| Used for | Planning the pipeline structure, drafting code and documentation, debugging library-version conflicts |
| Not used for | AutoML or automatic model search (forbidden by the brief); final wording of the report |
| Verification | Every script was run end to end; 64 automated tests; results cross-checked against the original notebook (RandomForest ROC-AUC 0.8529 reproduced exactly) |

---

## Entries – Chong Jun Wei (platform, tracking and integration)

### 1. Understanding the brief
**Prompt (verbatim):**
> Go through the assignment brief and the script understand it and know what to do, we ahve three ppl in the group i was thinking i do the coding part then they two do the report i've also put some link the in MLOps assignment brief i tihnk some are excatly same for this assignment so you can have a look for each and know what to do but not blindly copy paste lah, and previously i think i have done the same thing for ML final project see if it help …

**Output (summary):** A summary of the brief and the lecturer's script (AutoML banned; AI declaration
needs prompts and outputs), a review of the three sample repositories and the Colab link, a note
that the brief's "simulated transactions" link points to a dataset with a different schema, and
three rounds of questions about the baseline, tools, models, cost framing and retraining policy.
**Team decision:** gpreda notebook as baseline; Kaggle time batches with labelled synthetic
scenarios; DVC + MLflow + Pandera + Evidently + pytest + GitHub Actions + Docker; LR, RF and XGBoost.

### 2. Choosing the baseline notebook
**Prompt (verbatim):**
> where is the gpreda? or check again here see have more suitable one?

**Output (summary):** The dataset's Kaggle Code tab sorted by votes; confirmed gpreda's notebook
is ranked 2nd; read the notebook and listed its weaknesses (random split, raw `Time`, ROC-AUC from
hard predictions, no tracking or monitoring).
**Checked by us:** opened the notebook; the replica reproduces its RandomForest ROC-AUC of 0.8529.

### 3. Building the repository
**Prompt (verbatim):**
> i have download it and put it in "MLOps Final Project" and now i think you can create the repo for me ? also try to commit while you done some part/section of the project …

**Output (summary):** Repository built stage by stage with a commit per step (see `git log`).
Decisions made while building and why:
- champion chosen by validation cost rather than PR-AUC (PR-AUC differences within noise);
- validation slice used as the drift reference after measuring 38–45% natural drift against day-1 data;
- `pandera` upgraded and `pathspec` pinned after version conflicts; `shap` pinned to 0.48.0 so every package installs on Windows with Python 3.13.

### 4. Pushing to GitHub and fixing CI
**Prompt (verbatim):**
> also i think one of the task failed

**Output (summary):** Found two causes of the failing "Full pipeline rerun" job: the OpenML copy of the
data has no `Time` column, and GitHub installed SQLAlchemy 2.1, which MLflow 2.19 cannot use.
Switched the download to the Zenodo record listed in the brief (verified byte-identical to the
Kaggle file by MD5) and pinned SQLAlchemy 2.0.59. All four CI jobs then passed.

### 5. Checking the work against the brief and rubric
**Prompt (verbatim, with a Chinese summary of the brief attached):**
> based on assignment brief see the assignment breakdown below is correct (expect that i will done the code and my frind will do the report)? also so see so far what we need match the assignment brief and the requirement/rubric

**Output (summary):** Confirmed the summary matched the brief, then listed gaps: no justified
imbalance-handling comparison, target drift not shown, and no explanation of why the brief's
simulated dataset was not used.
**Team decision / follow-up:** added a tracked comparison of five imbalance strategies (mild
class weighting kept: best PR-AUC 0.830), a target-drift and cost-per-1,000 figure, and a note
on the simulated dataset.

### 6. Testing the review-cost assumption
**Prompt (verbatim):**
> both and help me to update it for run i can run on my side so less token waste in your site

**Output (summary):** Located a published source for the cost rule (Bahnsen et al., 2013: missed
fraud = transaction amount, each alert = fixed administrative cost, €2.50 main value, €1–€5
tested) and added a `cost_sensitivity` pipeline stage with two tests.
**Team decision / follow-up:** kept €5 as a conservative value; ran the stage locally – the
threshold stays at 0.16 at €1, €2.50 and €5, and only the total cost changes (€4,914–€5,478).

_(add further prompts here)_

---

## Entries – [Writer A] (data, validation and baseline)

_(prompt / output summary / what you changed)_

## Entries – [Writer B] (monitoring, trigger and governance)

_(prompt / output summary / what you changed)_
