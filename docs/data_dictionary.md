# Data Dictionary

All documents, identifiers, names, organizations, amounts, and labels are fictional. Currency values have no real monetary meaning.

## Generated document table

Returned by `data.generate_data.generate_documents(seed, n_documents)`.

| Field | Type | Units / values | Description |
|---|---|---|---|
| `document_id` | string | `DOC-00001` … | Unique row ID assigned after deterministic shuffling. Not a model feature. |
| `template_family` | string | `invoice_t01` … `statement_t06` | Layout family. Four per class are training-only; two are test-only. Not a model feature. |
| `split` | string | `train` / `test` | Template-disjoint partition. |
| `true_class` | string | `invoice`, `letter`, `statement` | Classification target. Never a text feature. |
| `text` | string | Multiline plain text | Complete fictional document used for display, text features, baseline counts, and extraction. |
| `date_raw` | string | Varied date text or empty | Raw target-date truth before normalization. |
| `date_normalized` | string | `YYYY-MM-DD` or empty | Normalized target-date truth. Evaluation only. |
| `total_raw` | string | Currency-formatted text or empty | Raw target-total truth. |
| `total_normalized` | string | `CUR 0.00` or empty | Normalized target-total truth. Evaluation only. |
| `reference_raw` | string | Class-coded reference or empty | Raw reference truth, sometimes lowercase. |
| `reference_normalized` | string | Uppercase reference or empty | Normalized reference truth. Evaluation only. |
| `date_missing` | Boolean | `True` / `False` | Whether the generator removed target-date content. |
| `total_missing` | Boolean | `True` / `False` | Whether it removed target-total content. |
| `reference_missing` | Boolean | `True` / `False` | Whether it removed reference content. |
| `date_style` | string | `iso`, `long`, `month_first`, `numeric`, `short` | Raw date formatting family. |
| `currency` | string | `USD`, `EUR`, `GBP` | Fictional amount currency. |
| `whitespace_style` | string | `normal`, `double_spaces`, `tab_labels`, `nonbreaking` | Whitespace perturbation applied to the full document. |

### Generation and missingness

Default generation allocates 50 documents to each of 18 class/template combinations. Other dataset scales distribute rows as evenly as possible. Training and test partitions remain template-disjoint.

Dates vary across five styles. Amounts vary across USD/EUR/GBP symbols, codes, suffixes, decimal separators, and thousands separators. Reference codes can be lowercase. Missing target fields use `[not supplied]` in text and empty raw/normalized truth. Due dates, subtotals, taxes, and balance decoys can remain populated when a target is missing.

On test-only families, 22% of rows include cross-class distractor terminology. This creates intentional layout-generalization difficulty without changing truth columns into features.

## Text preparation

| Function / field | Output | Description |
|---|---|---|
| `normalize_model_text()` | string | Collapses all whitespace variants to single ordinary spaces. |
| `classification_text()` | string | Also replaces class-coded reference identifiers with `referencecode` before TF-IDF. Raw display text is unchanged. |
| `document_preview()` | string | Whitespace-normalized preview with bounded length and ellipsis. |
| `TfidfVectorizer` | sparse matrix | Training-only unigram/bigram features; 585 terms in the default run. |

`template_family`, `document_id`, all `*_normalized` truth, all `*_missing` flags, and `true_class` are excluded from the text feature matrix. Only `text` after `classification_text()` and the training target are used for fitting.

## Rule extraction objects

`extract_fields(text)` returns a `FieldExtraction` for `date`, `total`, and `reference`.

| Property | Type / units | Description |
|---|---|---|
| `raw` | string | Exact labeled source substring, including original separators and whitespace. Empty when no label is found. |
| `normalized` | string | Canonical prediction used for exact-match scoring; empty for missing, ambiguous, or invalid values. |
| `status` | string | `extracted`, `missing`, `ambiguous`, or `invalid`. |
| `start` | integer | Zero-based raw-text start offset; `-1` if no labeled value was found. |
| `end` | integer | Exclusive raw-text end offset. |

### Date normalization

| Raw example | Normalized | Status |
|---|---|---|
| `2025-04-15` | `2025-04-15` | `extracted` |
| `15 April 2025` | `2025-04-15` | `extracted` |
| `15/04/2025` | `2025-04-15` | `extracted` |
| `04/15/2025` | `2025-04-15` | `extracted` |
| `03/04/2025` | Empty | `ambiguous`; both month/day interpretations are possible |
| `13/13/2025` | Empty | `invalid` |
| `[not supplied]` | Empty | `missing` |

### Total normalization

| Raw example | Normalized |
|---|---|
| `$1,234.56` | `USD 1234.56` |
| `USD 1234.56` | `USD 1234.56` |
| `1,234.56 USD` | `USD 1234.56` |
| `€1.234,56` | `EUR 1234.56` |
| `£1,234.56` | `GBP 1234.56` |
| `USD 1,234` | `USD 1234.00` |

Labeled target totals take precedence over duplicate subtotal, tax, previous, opening, earlier, and other decoy amounts.

### Reference normalization

Recognized `INV`, `LTR`, and `ST` codes with hyphen or slash separators are uppercased. Example: `ltr/2025/00042` becomes `LTR/2025/00042`.

## Model outputs

`fit_document_model()` returns `DocumentRun`.

| Field | Type | Description |
|---|---|---|
| `vectorizer` | fitted `TfidfVectorizer` | Training-only feature transformer. |
| `classifier` | fitted `LogisticRegression` | Balanced three-class classifier. |
| `test_documents` | DataFrame | Held-out predictions, probabilities, baseline, extraction results, and exact-match flags. |
| `vocabulary_size` | integer | Number of learned TF-IDF terms; 585 by default. |
| `train_documents` | integer | Training rows; 600 by default. |

### Added prediction fields

| Field | Type / units | Description |
|---|---|---|
| `predicted_class` | string | Largest-probability class. |
| `confidence` | float, 0–1 | Maximum class probability used for routing; not guaranteed calibrated. |
| `probability_invoice` | float, 0–1 | Invoice softmax probability. |
| `probability_letter` | float, 0–1 | Letter softmax probability. |
| `probability_statement` | float, 0–1 | Statement softmax probability. |
| `baseline_class` | string | Keyword-count baseline prediction on the same raw text. |
| `class_correct` | Boolean | Whether predicted and true classes match. |
| `extracted_date` | string | Normalized date prediction or empty. |
| `extracted_total` | string | Normalized total prediction or empty. |
| `extracted_reference` | string | Normalized reference prediction or empty. |
| `extracted_*_raw` | string | Raw labeled value used by each rule. |
| `date_status`, `total_status`, `reference_status` | string | Rule status for each field. |
| `date_exact`, `total_exact`, `reference_exact` | Boolean | Exact normalized prediction/truth comparison. |

## Routed outputs

`routed_documents(run, cutoff)` adds:

| Field | Type / values | Description |
|---|---|---|
| `route` | `automatic` / `review` | Automatic if confidence meets the cutoff; otherwise review. |
| `review_reason` | string | Low-confidence and/or ambiguous-date explanation. Field flags do not independently change route. |

## Evaluation fields

| Metric | Definition |
|---|---|
| `automatic_coverage` | Automatic rows divided by all held-out rows. |
| `accepted_accuracy` | Class accuracy among automatic rows only; `N/A` if empty. |
| `overall_macro_f1` | Unweighted mean of class F1 scores over all held-out rows. |
| `accepted` | Number of automatic rows. |
| `review` | Number of review rows. |
| `date_exact`, `total_exact`, `reference_exact` | Mean Boolean exact match over all test rows. |
| `field_macro_exact` | Unweighted mean of the three field rates. |
| `present_support` | Rows with non-empty field truth. |
| `present_only_exact` | Exact match on only present-truth rows. |
| `missing_support` | Rows with empty field truth. |
| `missing_correct` | Exact match on missing-truth rows; empty prediction and truth count as correct. |
| `ambiguous`, `invalid` | Counts of corresponding rule statuses. |
| `precision`, `recall`, `f1`, `support` | Per-class metrics on all test predictions. |

## Application settings

| Setting | Allowed values / default | Meaning |
|---|---|---|
| `seed` | Integer 1–999,999; default 42 | Corpus and logistic-regression seed. Pending until explicit generation for corpus changes. |
| `n_documents` | App: 720, 900, 1080; default 900 | Corpus scale. Generator supports 180–20,000. |
| `confidence_cutoff` | 0.50–0.95, step 0.05; default 0.60 | Decision-only routing threshold. |
| `selected_document` | Held-out document ID | Shared selection for highlights, probabilities, confidence marker, and confusion cell. |
| `result_filter` | Six named filters | Controls export rows. |
| `workflow` | Five named steps; default Inputs | Visible analysis step. |

Export filters are all test documents, current review queue, automatically accepted, misclassified, ambiguous dates, and documents with any missing target field.

## CSV export

`document_intelligence_results.csv` includes document/template IDs, split, true/predicted/baseline classes, confidence, route and reason, class correctness, normalized truth and extraction for every field, statuses, exact flags, and raw multiline `text`. It is UTF-8 with a header and eight decimal places for floats. Empty filters preserve the header.

Document text is data inside a quoted CSV field, not executable content. Spreadsheet users should apply their normal caution to arbitrary text files even though this corpus is fictional and contains no formulas intentionally.

## JSON export

`document_intelligence_settings.json` contains:

- project and fictional-data disclosure
- active seed, scale, cutoff, selected document, and filter
- train/test row counts and sorted template-family lists
- vocabulary size
- split and model descriptions
- confidence, ambiguous-date, field-scoring, and baseline rules

It contains no credentials, personal paths, timestamps, external links, or deployment history.
