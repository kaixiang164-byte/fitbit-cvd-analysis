# December 2026 revision analyses: S17, S18 and S19

This directory adds portable downstream analysis code for the revision of
*Wearable-derived daily steps and first recorded cardiovascular diagnoses:
outpatient and acute care in All of Us*. It supplements, and does not replace,
the original source package in the repository root.

The programs accept **ordinary UTF-8 CSV files** with one prepared row per
participant. No Apple Numbers workbook, private folder layout, original
notebook cache or external repository module is required. Participant records
are not included. Run with data in an authorised Researcher Workbench
environment; review all runtime aggregates before sharing them.

## Installation and commands

Python 3.9.25 and the versions in `requirements.txt` were used for verification.
From the repository root:

```sh
python -m pip install -r revision_20261210/requirements.txt
python -B revision_20261210/run_disease_groups.py \
  --cohort /path/to/prepared_cohort_with_cvd_categories.csv \
  --output-dir /path/to/new_disease_results

python -B revision_20261210/run_habit_timing.py \
  --original-cohort /path/to/original_prepared_cohort.csv \
  --earlier-habits /path/to/earlier_habit_classifications.csv \
  --output-dir /path/to/new_habit_results

python -B -m unittest discover -s revision_20261210 -p 'test_*.py' -v
```

Output directories must be new and outside the source repository. Programs
refuse to overwrite an existing directory. Input content hashes, formulas,
scales, references and software versions are recorded in runtime metadata;
input filesystem paths and participant identifiers are not exported.

See [INPUT_SCHEMA.md](INPUT_SCHEMA.md) for exact field names and coding.
The existing original scripts are not imported by these entrypoints.

## S17: disease composition by recording setting

`run_disease_groups.py` includes all prepared CVD cases in a table of the 12
reported broad disease categories plus a missing-category row. Outpatient,
acute-care and combined unclassified settings form the three columns. Each
column denominator includes missing disease categories. Other/unknown and
missing settings are combined for this display.

The output `S17_composition_display.csv` reproduces the study's reviewed
small-cell and complementary suppression: counts 1–20 and their percentages
are masked, as is missing-category/unclassified because the overall missing
category count is reported elsewhere. A second cell is masked if a column
would otherwise have only one suppressed cell. No disease-row totals or
separate unclassified components are exported. This is not a general proof of
disclosure safety for every dataset or for release alongside other margins.

## S18: five exploratory within-disease comparisons

All five revision-stage disease groups are analysed and reported: heart
failure, coronary/ischaemic heart disease, cerebrovascular disease, cardiac
arrhythmias and venous thromboembolic conditions. The programs do not select
groups based on significance. Each specified group must have more than 20
complete cases in each classified setting; failure stops the run rather than
silently changing the reported family.

Separate unpenalised logistic models compare acute-care with outpatient
recording (reference), among cases in the same supplied disease category.
Adjusted models use mean Steps/1,000, `(age - 60)/10`, sex at birth, binary
recorded smoking and categorical drinking. The latter two are the original
pre-baseline variables used for Table 2. Female, smoking code 0 and drinking
code 0 are references. Unadjusted and adjusted models use identical complete
cases within each disease group. Linear rescaling of Steps and age preserves
the fitted predictors.

`S18_all_five_groups_steps_results.csv` reports all ten unadjusted/adjusted
Steps estimates. `S18_all_five_groups_adjusted_results.csv` adds Holm-adjusted
P values across **exactly the five adjusted Steps tests**. Confidence intervals
remain nominal two-sided model-based 95% Wald intervals. Model coefficient
summaries and convergence diagnostics are also written. There is no joint
test of differences in Steps associations between disease categories.

## S19: earlier smoking and drinking classifications

`run_habit_timing.py` fits the original M1 multinomial model and a comparison
using earlier smoking and drinking classifications. Outcomes, Steps, age,
sex, coding and participant eligibility come from the original input. Only
the two habit columns are replaced, by participant identifier. Any additional
overlapping non-habit columns in the earlier input must agree within export
precision; dates can use equivalent parseable representations.

The original complete M1 cohort supplies the pooled Steps and age means and
sample SDs (`ddof=1`), which remain fixed across fits. In the reported study,
the Steps SD is 3,298.822232423094 steps/day. All 8,292 original participants
had earlier classifications, so the comparison used the same participants.
If other inputs have missing earlier classifications, the program additionally
fits original habits on the common subset, preserving the full-original
scales. This extra comparison separates changed sample membership from changed
habit values; it was unnecessary in the reported study.

`S19_steps_comparison.csv` contains all three outcome contrasts per original
pooled Steps SD. Acute-care versus outpatient is the coefficient difference
within each multinomial fit, using its **cross-equation covariance**. The
historical M1 factor of 1.96 is retained for nominal 95% Wald intervals. P
values test coefficients within each model, not changes between models.
`all_pairwise_coefficients.csv`, model diagnostics, sample-flow summaries and
overall change counts for each habit are also written. No individual rows,
habit transition table, group-specific habit-change counts or union-of-change
count are exported. Runtime aggregates still require disclosure review.

## Interpretation and provenance boundaries

- The study authors confirmed that the recovered disease labels correspond
  to the original first qualifying primary CVD diagnoses, with no competing
  disease categories on the same index date. Code accepts those prepared
  labels; it does not reconstruct diagnosis codes or adjudicate disease.
- Earlier habit classifications were supplied from eligible records before
  `t0 - 12 months`. The prepared table does not itself establish source-record
  dates. This program does not claim to re-execute or independently validate
  the upstream date-filter queries.
- S18 is an exploratory case-only comparison of recording settings, not an
  estimate of disease incidence. Broad categories can retain diagnostic
  heterogeneity. Original diagnosis-code identifiers were not recovered.
- S19 retains the original selected cohort and future-EHR-contact rule. It
  does not add pre-exposure comorbidity/healthcare-use adjustment, refit the
  exploratory health-burden analysis, expand the cohort under R2.3 or perform
  the selection analyses under R4.3. Similar estimates do not establish
  equivalence or absence of residual confounding.
- The original main-analysis and Table 2 estimates remain primary. These
  programs reproduce the separately reported revision analyses.

See [VALIDATION.md](VALIDATION.md) for synthetic checks and numerical agreement
with the reviewed aggregate results. No participant data accompany this code.
