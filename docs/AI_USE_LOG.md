# AI use log (for the report's AI declaration section)

The brief requires a separate section that declares AI use, with **sample prompts and the
outputs produced**. Each member adds their own entries. Keep prompts verbatim; summarise
outputs and state what was checked or changed by the team.

| Field | Content |
|---|---|
| Tool | Claude (Anthropic), used through the Claude app with file and code access |
| Used for | Planning the pipeline structure, drafting code and documentation, debugging library-version conflicts |
| Not used for | AutoML or automatic model search (forbidden by the brief); final wording of the report |
| Verification | Every script was run end to end; 54 unit tests; results cross-checked against the original notebook (RandomForest ROC-AUC 0.8529 reproduced exactly) |

---

## Entries – Chong Jun Wei (coding)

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

_(add further prompts here)_

---

## Entries – [Member 2] (report)

_(prompt / output summary / what you changed)_

## Entries – [Member 3] (report)

_(prompt / output summary / what you changed)_
