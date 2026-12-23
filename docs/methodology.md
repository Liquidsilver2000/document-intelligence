# Methodology

## Decision and scope

The demonstration asks how a confidence cutoff should route fictional documents between automatic processing and human review. Classification and field extraction are separate tasks:

1. Predict `invoice`, `letter`, or `statement` from document text.
2. Extract one labeled date, total, and reference code using deterministic rules.
3. Apply a decision-only confidence threshold to cached class probabilities.

No real documents, customers, payments, or deployments are represented. The fixed test set is used for reporting, not model selection.

## Fictional corpus

`data/generate_data.py` uses `numpy.random.default_rng(seed)`. The default corpus contains 900 documents: 300 invoices, 300 letters, and 300 statements. Each class has six template families with 50 documents per family, for 18 families and 900 rows.

### Template-disjoint split

- Families `t01`–`t04`: training, 200 documents per class and 600 overall.
- Families `t05`–`t06`: held-out test, 100 documents per class and 300 overall.

No template family appears in both partitions. This is stricter than a random row split: the model must generalize to new labels, layouts, phrasing, and document ordering. The split is defined before TF-IDF fitting.

### Content variation

Each document varies independently through:

- ISO, month-name, abbreviated-month, and numeric date formats.
- USD, EUR, and GBP amounts with symbols, suffixes, dot/comma decimal separators, and thousands separators.
- Hyphenated or slash-delimited reference codes; 15% use lowercase raw text.
- Normal spaces, doubled spaces, tab-separated labels, and nonbreaking spaces.
- Missing date, total, and reference probabilities of 7%, 10%, and 6%, represented by `[not supplied]` and empty normalized truth.
- Decoy subtotal, tax, previous, opening, earlier, and other balance amounts.
- Additional non-target due dates and payment deadlines.

On test-only families, 22% of documents receive a short cross-class distractor phrase. Invoice examples can contain statement terminology, letters can mention invoices or statements, and statements can mention invoice billing. The true class still describes the document’s primary layout and labeled fields. This creates visible generalization errors without using truth columns as predictors.

Names and organizations are fictional. No remote links, email addresses, personal records, or external content are generated.

## Text features and classification

`classification_text()` normalizes whitespace and replaces class-coded reference identifiers such as `INV-2025-00001`, `LTR/2025/00002`, or `ST-2025-00003` with a generic `referencecode` token. This prevents a reference prefix from acting as a direct class answer. The raw document remains unchanged for display and field extraction.

`TfidfVectorizer` is fitted **only on the 600 training documents** with:

- lowercase and Unicode accent stripping
- alphabetic word tokens
- word unigrams and bigrams
- `min_df=2`, `max_df=0.97`
- `max_features=8000`
- sublinear term frequency

The default learned vocabulary has 585 terms. Held-out text is transformed with that fixed vocabulary. A balanced multinomial `LogisticRegression` uses `C=2.0`, `max_iter=1200`, and the active random seed. Class probabilities come from softmax; the predicted class is the largest probability and confidence is that maximum probability.

No test labels, normalized field truth, document IDs, or template-family columns are model inputs.

## Keyword baseline

The transparent baseline counts these case-insensitive substrings:

- Invoice: `invoice`, `billing`, `payment`, `subtotal`, `tax`, `charge`
- Letter: `letter`, `dear`, `sincerely`, `regards`, `correspondence`, `request`
- Statement: `statement`, `balance`, `summary`, `activity`, `transactions`, `account`

The largest count wins; deterministic ties follow invoice, letter, statement order. It is evaluated on the same 300 held-out documents with macro F1. The baseline has no calibrated probability, so automatic coverage and accepted accuracy are not applicable.

## Confidence routing

For cutoff \(c\):

\[
\text{route}_i = \begin{cases}
\text{automatic} & \max_j p_{ij} \geq c \\
\text{review} & \text{otherwise}
\end{cases}
\]

The app bounds \(c\) from 0.50 through 0.95 in steps of 0.05. The guided scenarios are 0.60 and 0.85. A larger cutoff can only shrink or preserve the automatic set on fixed probabilities. Routing does not refit the model, change predictions, or alter extracted fields.

An ambiguous date is shown in the review note, but field ambiguity does **not** independently force a document into review. This keeps the experiment’s class-confidence decision explicit.

## Metrics

### Automatic coverage

\[
\frac{\text{number automatically routed}}{\text{all held-out documents}}
\]

### Accepted accuracy

Accuracy on only the automatically routed subset:

\[
\frac{\text{correct predictions among automatic rows}}{\text{automatic rows}}
\]

It is `N/A` when no documents are accepted. It must be interpreted with accepted count and coverage, especially for small subsets.

### Overall macro F1

For each class \(j\), compute \(F1_j\) from true and predicted labels over **all 300 test documents**, then average equally:

\[
\frac{F1_{\text{invoice}}+F1_{\text{letter}}+F1_{\text{statement}}}{3}
\]

Macro F1 does not change with the routing cutoff because it evaluates the underlying predictions, not only accepted rows.

### Field exact match after normalization

For each field, prediction and truth must be identical strings after normalization. Missing truth and missing extraction both normalize to `""` and count as a match. The dashboard also reports present-only exact match, present support, missing support, and missing-row accuracy so this convention does not conceal performance on populated fields.

Field macro exact match is the unweighted mean of date, total, and reference exact-match rates over all test rows. It is independent of classification confidence and routing.

## Date extraction and ambiguity

Rules search only recognized labeled lines, not arbitrary dates elsewhere in the document. Labels include invoice date, billing date, charge date, letter date, statement date, summary date, and related variants. Due dates and deadlines are not substituted for a missing target date.

Supported unambiguous formats include ISO, full and abbreviated month names, and numeric dates where one component proves the ordering. For `DD/MM/YYYY` or `MM/DD/YYYY`:

- If the first component is above 12, it is the day.
- If the second is above 12, it is the month.
- If both are at most 12, the date is ambiguous.

For example, `03/04/2025` returns empty normalized output with status `ambiguous`; it is not silently converted to either 4 March or 3 April. Valid outputs use ISO `YYYY-MM-DD`.

## Total and reference extraction

Total rules use labeled lines such as total due, amount due, grand total, requested amount, closing balance, and final balance. They do not choose the first currency value in the document. Thus subtotal, tax, previous balance, and other duplicate amounts remain decoys.

Normalization detects explicit currency codes or symbols, handles decimal/thousands separator conventions, and emits `CUR amount` with two decimals, such as `USD 1234.56` or `EUR 1234.56`.

Reference rules use known reference labels, recognize the three fictional code families, and uppercase the result. Missing placeholders with arbitrary whitespace normalize to empty with status `missing`.

## Plain-text field highlights

The analysis view computes character spans for extracted raw values. `annotate_document()` inserts visible markers such as `【DATE】2025-01-02【/DATE】` from the end of the string backward so original offsets remain valid. Streamlit `st.code` renders both annotated and unannotated documents as plain text. Document strings are never passed to HTML Markdown, preventing document content from becoming markup.

## Measured default scenarios

Settings: seed 42, 900 documents, 600 train / 300 test, 12 training / six test families, 585-term vocabulary.

| Method | Coverage | Accepted accuracy | Accepted | Review | Macro F1 | Date exact | Total exact | Reference exact | Field macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic, 0.60 | 71.33% | 92.06% | 214 | 86 | 0.917496 | 0.930000 | 1.000000 | 1.000000 | 0.976667 |
| Logistic, 0.85 | 13.67% | 100.00% | 41 | 259 | 0.917496 | 0.930000 | 1.000000 | 1.000000 | 0.976667 |
| Keyword baseline | N/A | N/A | N/A | N/A | 0.914980 | N/A | N/A | N/A | N/A |

At 0.60, 17 of the 214 accepted documents are misclassified. At 0.85, all 41 accepted documents are correct in this fixed sample, but 259 documents require review. Overall macro F1 remains unchanged because all test predictions are still evaluated.

| Actual class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Invoice | 1.000000 | 0.760000 | 0.863636 | 100 |
| Letter | 0.952381 | 1.000000 | 0.975610 | 100 |
| Statement | 0.840336 | 1.000000 | 0.913242 | 100 |

The confusion matrix has 24 errors: 19 invoices predicted as statements and five as letters. All letters and statements are correctly classified in this run.

### Field results

| Field | Exact, all rows | Present support | Present-only exact | Missing support | Missing correct | Ambiguous |
|---|---:|---:|---:|---:|---:|---:|
| Date | 0.930000 | 275 | 0.923636 | 25 | 1.000000 | 21 |
| Total | 1.000000 | 270 | 1.000000 | 30 | 1.000000 | 0 |
| Reference | 1.000000 | 278 | 1.000000 | 22 | 1.000000 | 0 |

These results describe only the fictional generator and current rules, not expected performance elsewhere.

## Visible weak cases

### Ambiguous dates

Twenty-one populated test dates are ambiguous under the numeric-date rule. They count as field errors because the rule refuses to guess. This is preferable to silently inventing a date, but it still requires downstream review.

### Cross-class distractor language

Unseen invoice layouts are the weakest classification case. Statement-like distractor phrases contribute to 19 invoice-to-statement errors and reduce invoice recall to 76%. At cutoff 0.60, some of these errors are accepted automatically. At 0.85 they are excluded from the accepted subset, but the overall model has not improved; more work has simply moved to review.

## Reproducibility and application boundaries

- Dataset creation and model fitting are cached separately. The model cache includes the document DataFrame and seed.
- Pending seed or scale controls do nothing until **Generate fixed sample**.
- Cutoff, selection, workflow, and export-filter changes reuse fixed predictions and extractions.
- Reset restores seed 42, 900 documents, cutoff 0.60, default review filter, and the lowest-confidence selected document.
- CSV exports include filtered routed predictions, normalized truth, extraction outputs, statuses, and raw plain text.
- JSON exports include active settings, selected document, filter, template allocations, vocabulary size, and rule descriptions.
- Tests independently calculate routing counts, macro F1, confusion matrices, baseline predictions, and field metrics.

## Limitations

- Synthetic documents cannot support real-world performance, compliance, staffing, savings, or deployment claims.
- Template holdout does not test OCR, image noise, handwriting, new classes, multilingual text, or temporal drift.
- Logistic softmax confidence is not guaranteed calibration. Accepted accuracy is conditional on the selected subset.
- Lexical models can learn distractor terminology and cannot establish document intent.
- Rule extraction requires known labels and cannot guarantee coverage of unlabeled fields or new layouts.
- Empty-string exact match for missing fields is a scoring convention; present-only metrics must be inspected alongside it.
- No threshold is universally optimal. Review capacity, error costs, and downstream field criticality would require separate validation.
