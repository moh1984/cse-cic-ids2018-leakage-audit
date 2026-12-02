# Revision: what changed and how to reproduce it

This document covers only the work added during peer review. Everything described in
`README.md` and `docs/REPRODUCING.md` is unchanged and still produced by
`notebooks/ml_nids_ids2018_experiments.ipynb`.

## A correction to the notebook

The notebook in versions 1.x of this repository defined

```python
RARE_KEEP_ALL = {"SQL-Injection", "BruteForce-Web", "BruteForce-XSS",
                 "DDoS-LOIC-UDP", "DoS-Slowloris", "DoS-GoldenEye"}
```

with six classes, while the published tables were produced with four. The evidence is in
`results/tables/table1_dataset_composition.csv`: DoS-GoldenEye appears there at 389 flows
of roughly 41,500 in the source corpus and DoS-Slowloris at 117 of roughly 11,000, which
is 3% sampling, not retention in full. The other four classes do appear at their corpus
totals. The notebook now defines the four classes the paper describes.

`scripts/replicate.py` reproduces the published composition exactly, class for class, and
refuses to run the experiments if it does not. That check is the reason the discrepancy
was found.

## Three experiments added in revision

All three are in `results/revision/`.

### 1. Protocol C decomposed by unseen family

`protocolC_decomposed.csv`

Protocol C holds out Bot and Infiltration together, which conflates novelty with the
intrinsic difficulty of Infiltration. One model is trained exactly as before and its test
partition is sliced three ways, so the aggregate row reproduces the published 0.6403 and
the parts are directly comparable to it.

| Unseen family | Balanced acc. | Unseen recall | Macro-AUC |
|---|---|---|---|
| Bot and Infiltration | 0.6403 | 0.2835 | 0.8107 |
| Bot alone | 0.7231 | 0.4492 | 0.9866 |
| Infiltration alone | 0.4985 | 0.0000 | 0.5096 |

Against Bot alone the detector identifies nearly half of a family it has never been shown.
Against Infiltration it is exactly chance: not one of the 1,518 Infiltration flows in the
test partition is flagged. The macro-AUC column separates two different failures — for Bot
the scores rank the unseen family almost perfectly and the loss is in the decision
threshold, while for Infiltration no threshold would help.

### 2. Preprocessing ablation

`preprocessing_factorial_summary.csv`, `preprocessing_factorial_raw.csv`

Three duplicate-removal keys crossed with two treatments of non-finite rows, three seeds
each. Scaling is not a factor because the estimator is a tree ensemble.

The published key is every column except the label and `source_file`, so it carries the
timestamp and the two debatable identifier columns; the behavioural key is the 62
behavioural attributes together with the label.

| Duplicate-removal key | Rows withdrawn | Classes | Baseline | + Timestamp |
|---|---|---|---|---|
| Full attribute vector, label excluded (this paper) | 0.43% | 15 | 0.8565 | +0.0955 ± 0.0061 |
| None | — | 15 | 0.8594 | +0.0897 ± 0.0041 |
| Behavioural attributes only | 11.0% | 13 | 0.8842 | +0.0577 ± 0.0071 |

Imputation changes nothing. Duplicate removal as this paper performs it also changes
nothing, because its key includes the timestamp and so withdraws almost no rows.

Deduplicating on the behavioural attributes alone is a different matter: FTP-BruteForce
falls from 1,532 flows to 29 and DoS-SlowHTTPTest from 1,015 to 33, both beneath the
fifty-instance floor, so thirteen labelled families remain where there were fifteen. Two
of the fifteen attack families in this corpus are almost entirely duplicate traffic:
their flows collapse to twenty-nine and thirty-three distinct behavioural vectors, so for
the great majority of their instances what differs is the second at which each was
recorded rather than anything in the behaviour itself. The last
row averages recall over thirteen classes and is therefore not a like-for-like contrast
with the two above it.

### 3. Sample-size sweep

`leakage_scale_summary.csv`, `leakage_scale_raw.csv`, `leakage_scale_n*.csv`

The Protocol A leakage ablation repeated on three independently drawn samples at a higher
ingestion density (25% of each daily capture rather than 3%) with corpus-wide rather than
within-sample deduplication.

| Flows | Baseline | + Port / protocol | + Timestamp |
|---|---|---|---|
| 150,047 | 0.8980 | +0.0066 ± 0.0034 | +0.0533 ± 0.0026 |
| 500,042 | 0.8795 | +0.0026 ± 0.0026 | +0.0659 ± 0.0166 |
| 2,000,016 | 0.8565 | +0.0144 ± 0.0037 | +0.0898 ± 0.0126 |
| Published (150,000) | 0.8565 ± 0.0084 | +0.0037 ± 0.0058 | +0.094 ± 0.013 |

The effect grows with the sample and converges on the published figure. Because the
scarcest classes are retained in full their counts cannot grow, so enlarging the sample
deepens the imbalance and the timestamp becomes worth more.

This sweep was run twice, in separate cloud sessions a day apart, and the second run
returned all eighteen summary values identical to the first at four decimal places. The
files here are from the second.

## Running them

Both scripts download nothing and assume the ten daily CSVs are already on disk.

```bash
# Protocol C decomposition and the preprocessing factorial.
# Verifies the class composition against the published table before running.
python scripts/replicate.py --data /path/to/ids2018/csvs --out results/revision

# The sample-size sweep. The 2,000,000-flow rung needs roughly 8 GB of RAM
# and about ninety minutes on two cores.
python scripts/leakage_scale.py \
    --data /path/to/ids2018/csvs \
    --out results/revision \
    --models XGBoost --paper-attrs \
    --ingest-frac 0.25 \
    --ladder 150000,500000,2000000
```

`leakage_scale.py` writes `completed_fits.jsonl` after every fit, so an interrupted sweep
resumes where it stopped rather than starting over.

## Environment

`results/revision/environment.json` records the interpreter and library versions used for
the revision runs. They are not the versions in `results/environment.json`, which belong
to the original experiments. XGBoost reproduces the published Protocol C figure exactly
across that gap; the bagging ensemble differs by 0.007, which is worth knowing for anyone
repeating this work.
