# Document Intelligence

**How much classification uncertainty should send a document to human review—and does that decision hold up on layouts the model never saw during training?**

This standalone Streamlit project explores the trade-off with 900 fictional invoices, letters, and statements. The guided experiment compares **confidence cutoffs 0.60 and 0.85** on fixed predictions from training-only TF-IDF and logistic regression. Rule-based dates, totals, and reference codes are evaluated separately.

> Synthetic demonstration for Sital Nayee’s **Constellations of Intelligence** portfolio. Fictional documents and educational analysis only; no real document processing, business-impact, or deployment claims.

![Document Intelligence dashboard](assets/screenshots/dashboard.png)


![Analytical workflow](assets/screenshots/02_analytical_workflow.png)

*Analytical workflow: representative analytical results from the application.*
## Start with the guided experiment

1. Launch the populated dashboard and select **Open guided experiment** or **5 · Compare**.
2. Compare automatic coverage, accepted accuracy, overall macro F1, and field exact match at 0.60 and 0.85.
3. Open **3 · Analysis** and select a held-out document. Its plain-text field highlights, extraction detail, class probabilities, confidence marker, and confusion-matrix cell stay coordinated.
4. Inspect the keyword-count baseline and ambiguous-date failures in **4 · Evaluation**.
5. Export filtered held-out results as CSV and reproducible settings as JSON.
6. Use **One-click default scenario** for seed 42, 900 documents, and cutoff 0.60. **Reset everything** also restores the workflow, selections, and filters.

Only **Generate fixed sample** applies a new seed or dataset scale. Changing the cutoff reuses cached predictions and extractions; it never refits the model.

## Reproducible default findings

Settings: **seed 42 · 900 documents · 600 training / 300 held-out test documents · 12 training and six unseen test template families**. The TF-IDF vocabulary contains 585 terms.

| Method | Automatic coverage | Accepted accuracy | Review | Overall macro F1 | Date exact | Total exact | Reference exact | Field macro exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF logistic, cutoff 0.60 | 71.33% | 92.06% | 86 / 300 | 0.917496 | 0.930000 | 1.000000 | 1.000000 | 0.976667 |
| TF-IDF logistic, cutoff 0.85 | 13.67% | 100.00% | 259 / 300 | 0.917496 | 0.930000 | 1.000000 | 1.000000 | 0.976667 |
| Keyword-count baseline | N/A | N/A | N/A | 0.914980 | N/A | N/A | N/A | N/A |

**Reading:** the 0.60 cutoff automatically routes 214 documents and accepts 17 classification errors among them. The 0.85 cutoff accepts only 41 documents, all correctly in this run, but sends 259 to review. Higher selectivity is not automatically better: workload rises sharply, and the small accepted subset hides errors still visible in overall macro F1. Cutoffs do not change predictions or field extraction, so overall and field scores stay fixed.

The test confusion matrix is:

| Actual \ Predicted | Invoice | Letter | Statement |
|---|---:|---:|---:|
| Invoice | 76 | 5 | 19 |
| Letter | 0 | 100 | 0 |
| Statement | 0 | 0 | 100 |

Field exact match includes missing fields as empty normalized values. Date exact match is 92.36% on the 275 rows whose date truth is present and 100% on the 25 missing-date rows. There are **21 ambiguous dates** that the rule deliberately does not guess.

Additional genuine captures: [guided experiment](assets/screenshots/experiment.png) and [mobile dashboard](assets/screenshots/mobile.png).

## Workflow

```mermaid
flowchart LR
    A[Inputs<br/>fixed fictional corpus] --> B[Preparation<br/>disjoint templates + training TF-IDF]
    B --> C[Analysis<br/>plain-text fields + selected probabilities]
    C --> D[Evaluation<br/>confusion + field exact match + baseline]
    D --> E[Compare<br/>0.60 vs 0.85 + exports]
    E -. selected document .-> C
    E -. explicit regeneration only .-> A
```

The preparation view exposes real records, template allocation, missingness, whitespace and currency variation, and the training vocabulary. The analysis view uses `st.code` for document strings: field markers remain plain text, not HTML. Table alternatives accompany the charts.

## Setup

Tested with **Python 3.11**, CPU only. Runtime requires no network access, external keys, remote services, or sibling portfolio projects. Runtime versions are pinned in `requirements.txt`; test and notebook tools are pinned in `requirements-dev.txt`.

### Windows PowerShell

From the folder containing `document-intelligence`:

```powershell
cd document-intelligence
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Stop with `Ctrl+C`.

### Linux or macOS Bash

```bash
cd document-intelligence
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m streamlit run app.py
```

Optional local CSV generation:

```bash
.venv/bin/python data/generate_data.py --seed 42 --documents 900
```

On PowerShell, use `.venv\Scripts\python.exe data/generate_data.py --seed 42 --documents 900`.

## Verification

Run from the project root after installing development requirements.

### PowerShell

```powershell
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
```

### Bash

```bash
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
```

Current verified suite: **86 tests passed**. Coverage includes reproducibility, schemas, balanced classes, template disjointness, currency/date/whitespace variation, missing fields, ambiguous dates, duplicate totals, reference normalization, plain-text annotation, independent baseline and metric calculations, routing monotonicity, chart domains, coordinated selections, filters, reset, CSV/JSON exports, and Streamlit interactions.

### Notebook

`notebooks/exploratory_analysis.ipynb` imports the same local functions as the app. Its first code cell finds the project root whether the fresh kernel starts in the project root or `notebooks/`. Select the virtual environment’s Python 3.11 kernel in a Jupyter-compatible IDE and **Run All**. The notebook contains generation, exploration, an independent baseline calculation, model and field evaluation, interpretation, required edge-case checks, and limitations.

## Directory guide

```text
document-intelligence/
├── app.py                         Five-step Streamlit workflow and caches
├── .streamlit/config.toml         Local server and navy theme
├── data/generate_data.py          Deterministic 18-template fictional corpus
├── src/
│   ├── preprocessing.py           Validation, plain-text highlights, field rules
│   ├── model.py                   TF-IDF, logistic regression, keyword baseline
│   ├── evaluation.py              Routing, class, field, and scenario metrics
│   ├── visualization.py           Confidence, confusion, probability, field charts
│   └── workflow.py                Reset, filters, CSV and JSON exports
├── notebooks/exploratory_analysis.ipynb
├── tests/                         Unit and Streamlit AppTest checks
├── assets/screenshots/            Genuine dashboard, experiment, mobile captures
├── docs/methodology.md            Split, algorithms, metrics, findings, limitations
├── docs/data_dictionary.md        Corpus, extraction, prediction, export fields
├── requirements.txt               Pinned runtime dependencies
├── requirements-dev.txt           Pinned development dependencies
└── pyproject.toml                 Python, pytest, and Ruff configuration
```

## Documents

- [Methodology and metric definitions](docs/methodology.md)
- [Data dictionary](docs/data_dictionary.md)

## Limitations

- Synthetic templates and labels cannot establish accuracy on real documents or business impact.
- Template holdout measures unseen-layout generalization, not temporal drift, new classes, OCR errors, scans, handwriting, or multilingual documents.
- Maximum softmax probability is a routing score, not guaranteed calibrated uncertainty.
- The keyword baseline is transparent but sensitive to vocabulary and distractor phrases.
- Extraction depends on known labels. Unlabeled amounts or dates can be missed; labeled decoys require priority rules.
- Numeric dates with both components at most 12 are ambiguous and intentionally left unnormalized.
- Missing truth and missing extraction both count as an exact match; present-only rates are reported to make this convention visible.
- Accepted accuracy can be unstable when the accepted subset is small. It must be read with coverage, review count, and overall macro F1.

![Guided experiment comparison](assets/screenshots/experiment.png)
