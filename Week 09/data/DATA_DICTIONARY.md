# Week 9 — data dictionary

Five files. Two are real-sized and two are six rows or fewer, because some
things have to be checked by hand before they are trusted at scale.

All data is **synthetic**, generated with a fixed seed for CDB601220. The
geography is the same fictional federation as Weeks 5–8: 24 districts,
codes `D01`–`D24`, and `regions.geojson` is byte-identical to Week 8's, so
anything you built in those weeks still joins.

The `kind` column matters more this week than it ever has, because this is
the first week you put columns **into a model** rather than onto an axis:

| `kind` | What it means | What it does to a model |
|---|---|---|
| `measured` | Recorded directly, before the outcome | Safe to use |
| `derived` | Arithmetic on other columns in this file | Using it with its parents makes `X` singular |
| `component` | A **part of the target**, summing to it | Using it is not a model, it is the answer |
| `after` | Recorded *after* the outcome was known | Predicts the past. Must be found and dropped |
| `admin` | An identifier or label | Not a measurement |

---

## `clinic_costs.csv` — 1,400 rows × 16 columns

One patient-year per row. The target is `annual_cost_pkr`.

| Column | Kind | Unit | Meaning |
|---|---|---|---|
| `patient_id` | admin | — | `P00001`…`P01400`, unique |
| `district_code` | admin | — | `D01`–`D24`, joins `regions.geojson` |
| `region` | measured | — | **Exactly four levels**: North, South, East, West |
| `age_years` | measured | years | 18–92 |
| `bmi` | measured | kg/m² | 15–48, one decimal |
| `severity_index` | measured | index 0–10 | Clinical severity at enrolment, two decimals |
| `chronic_conditions` | measured | count | 0–4 |
| `visits_year` | measured | count | Outpatient clinic visits in the year |
| `days_inpatient` | measured | days | Nights admitted |
| `distance_km` | measured | km | Home to nearest clinic |
| `insured` | measured | 0/1 | Carries state insurance |
| `income_household_pkr` | measured | PKR | Self-reported annual household income |
| `cost_outpatient_pkr` | **component** | PKR | Outpatient share of the year's cost |
| `cost_inpatient_pkr` | **component** | PKR | Inpatient share |
| `cost_pharmacy_pkr` | **component** | PKR | Pharmacy share |
| `annual_cost_pkr` | **target** | PKR | Total cost of the patient-year |

**Two things this table is telling you, in writing:**

1. `cost_outpatient_pkr + cost_inpatient_pkr + cost_pharmacy_pkr =
   annual_cost_pkr` on **every row, to the rupee**. Three `component`
   columns and the target they sum to cannot all be in the same design
   matrix. Any one of them alone is not a predictor either — it is a piece
   of the answer.
2. `region` has four levels. One-hot encoding four levels into four columns
   and keeping an intercept gives you a matrix of rank 13 with 14 columns.
   Nothing will raise an exception.

---

## `screening_outcomes.csv` — 2,400 rows × 12 columns

One screening visit per row. The target is `diagnosis`.

| Column | Kind | Unit | Meaning |
|---|---|---|---|
| `patient_id` | admin | — | `Q00001`…`Q02400`, unique |
| `district_code` | admin | — | `D01`–`D24` |
| `sex` | measured | F/M | Two levels |
| `age_years` | measured | years | 18–90 |
| `bmi` | measured | kg/m² | 15–52 |
| `glucose_mgdl` | measured | mg/dL | Fasting plasma glucose |
| `sbp_mmhg` | measured | mmHg | Systolic blood pressure |
| `family_history` | measured | 0/1 | First-degree relative diagnosed |
| `smoker` | measured | 0/1 | Current smoker |
| `activity_hrs_week` | measured | hours | Self-reported moderate activity |
| `meds_dispensed` | **after** | 0/1 | Medication issued **at the end of the visit** |
| `diagnosis` | **target** | 0/1 | Diagnosed at this visit |

`meds_dispensed` is the only `after` column in the file. The clinic issues
medication *because* of the diagnosis, so it is recorded later in time than
the thing you are predicting. A model that uses it will score beautifully
and cannot be deployed, because at the moment you would want a prediction
the column does not exist yet. Week 8 planted the same shape of column in
`screening_panel.csv`; this week you have to find it and then **measure what
it was worth**, which is Task E5.

The positive rate is deliberately low. Predicting `0` for every patient is
a model, it needs no data, and you will have to say what it scores before
you report anything about your own.

---

## `ols_five.csv` — 5 rows × 3 columns

The five students from the lecture, unchanged.

| Column | Unit | Meaning |
|---|---|---|
| `student` | — | `S1`–`S5` |
| `hours_studied` | hours | 1, 2, 3, 4, 5 |
| `exam_score` | marks | 25, 45, 50, 65, 65 |

Chosen so every quantity in the one-predictor derivation is exact:
`Sxx = 10`, `Sxy = 100`, `β₁ = 10`, `β₀ = 20`, residuals
`−5, +5, 0, +5, −5`, `SSE = 100`, `SST = 1100`, `R² = 10/11`.

---

## `ols_six.csv` — 6 rows × 4 columns

Two predictors, built so that **X′X is diagonal**.

| Column | Unit | Meaning |
|---|---|---|
| `unit` | — | `U1`–`U6` |
| `x1_staff_delta` | staff | Change in staff on shift: −1, −1, 0, 0, +1, +1 |
| `x2_shift_delta` | shifts | Change in shifts: −1, +1, −1, +1, −1, +1 |
| `y_throughput` | patients | 40, 44, 45, 55, 56, 60 |

Both predictors sum to zero and are orthogonal to each other, so

```
X'X = diag(6, 4, 6)        X'y = (300, 32, 18)        β = (50, 8, 3)
```

and the inverse is `diag(1/6, 1/4, 1/6)` — which you can write down without
a computer. That is the point: this is the file you check your matrix code
against before pointing it at 1,400 rows.

Because the predictors are orthogonal, each multiple-regression coefficient
here **equals** its simple-regression coefficient. On `clinic_costs.csv`
they are not orthogonal, and one of them changes sign. Task C is about why.

---

## `logit_four.csv` — 4 rows × 3 columns

The four students from the lecture, unchanged.

| Column | Unit | Meaning |
|---|---|---|
| `student` | — | A, B, C, D |
| `hours_studied` | hours | 1, 2, 3, 4 |
| `passed` | 0/1 | 0, 0, 1, 1 |

Starting from `w = b = 0` every predicted probability is exactly `0.5`, so
the loss is exactly `ln 2` and both gradients are exact fractions. One
gradient step at `η = 1` is arithmetic you can do on paper.

These four points are **perfectly separable**. The maximum-likelihood
weights therefore do not exist — they grow without bound, and every solver
you write will keep increasing them until you stop it. The decision
boundary converges to exactly `2.5` regardless. Task D1 asks you to
demonstrate both halves of that sentence.

---

## `regions.geojson` — 24 polygons

Plain GeoJSON, no `geopandas` required. Byte-identical to Weeks 5–8.
Properties: `code`, `name`, `population`, `area_km2`.

---

## Reproducibility

Every file is written by one seeded generator. The seed is `9` and it is
stated in `TASKS.md` alongside the train/test split rule, so every expected
value in the brief is reproducible on your machine. If a checkpoint does
not match, the error is yours and you can find it without a marker.
