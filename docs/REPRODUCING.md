# Reproducing the results

Two paths: Google Colab (recommended, no local setup) or a local machine.

---

## Path A — Google Colab

The pipeline was developed and run on the **free** Colab tier: 2 vCPU, ~12.7 GB RAM, no
GPU. It fits within those constraints by design.

### 1. Open the notebook

Upload `notebooks/ml_nids_ids2018_experiments.ipynb` to
[colab.research.google.com](https://colab.research.google.com), or open it directly from
GitHub via **File → Open notebook → GitHub**.

### 2. Set the runtime

**Runtime → Change runtime type → Hardware accelerator: CPU.**

Do not select a GPU or TPU. scikit-learn, XGBoost and LightGBM run on the CPU in this
configuration; a GPU consumes quota without any benefit, and CPU runtimes have more disk.

### 3. Smoke test first

In the configuration cell (§2), set:

```python
quick_run = True,
```

Then **Runtime → Run all**. This exercises every cell on a 1% sample in roughly ten
minutes. Its purpose is to confirm the pipeline completes; **the numbers it produces are
not meaningful** and must not be reported.

Note that the dataset download still happens in full during the smoke test, because the
files are read and then subsampled. Budget 25–30 minutes for the first pass.

### 4. Full run

Set:

```python
quick_run     = False,   # configuration cell
FORCE_REBUILD = True     # Drive cell
```

`FORCE_REBUILD` deletes the cached parquet built during the smoke test. **This matters**:
if the cache from a `quick_run` pass is reused, the full run silently trains on the small
sample, and the sampling design in the configuration cell has no effect.

Then **Runtime → Restart session → Run all**. Expect 45–60 minutes after the download.

Set `FORCE_REBUILD = False` for any subsequent run in which you have not changed the
sampling or cleaning cells; the cached parquet is then reused and the download is skipped.

### 5. Keep the session alive

Free Colab sessions terminate after 90 minutes of inactivity. Keep the tab open and
interact with it periodically.

The notebook checkpoints `artifacts/` to Google Drive after each major stage
(`protocolA`, `protocols`, `timestamp`, `robustness`, `cn2`), so an interruption costs
one stage rather than the entire run.

### 6. Collect the output

The final cell packs everything into `ml_nids_results.zip` and triggers a download. If
the browser blocks it, open the file browser in the left sidebar and download
`artifacts/` manually.

---

## Path B — Local execution

```bash
git clone <repository-url>
cd <repository>

python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the dataset (~6.4 GB)
mkdir -p data/ids2018
aws s3 sync --no-sign-request \
  "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" data/ids2018

jupyter lab notebooks/ml_nids_ids2018_experiments.ipynb
```

In the Drive cell, set `USE_DRIVE = False`. The Drive mount is a Colab convenience;
locally the artifacts persist on disk and no checkpointing is needed.

With more than 16 GB of RAM you can set `FREE_TIER = False` in the configuration cell,
which raises the sample to 1.5M flows and increases tree counts. Absolute figures will
shift; the protocol contrasts should not.

---

## Configuration reference

All parameters live in a single cell (§2). The three that matter most:

| Parameter | Value used | Effect |
|---|---|---|
| `FREE_TIER` | `True` | Rescales sample size, tree counts and every expensive cell in one switch |
| `sample_frac` | `0.03` | Fraction retained per common class at ingest |
| `max_rows_total` | `150_000` | Final cap, applied to **common classes only** |
| `min_class_count` | `50` | Classes below this are dropped and the exclusion is printed |
| `seed` | `42` | Fixes NumPy, Python and every estimator |

`RARE_KEEP_ALL` lists the four classes retained in full at ingest. Do not add
`DoS-GoldenEye` or `DoS-Slowloris` to it: they are not scarce, and retaining them in full
against a fractional sample of everything else distorts the composition badly.

---

## Runtime by stage

Measured on the reference environment (Intel Xeon @ 2.20 GHz, 2 cores, 12.67 GB RAM).

| Stage | Time |
|---|---|
| Dataset download | 15–25 min |
| Load, clean, cache | 3–5 min |
| Protocol A — six classifiers | ~10 min |
| Protocols B, C and leakage ablation | ~8 min |
| Timestamp ablation | ~3 min |
| Statistical tests (McNemar, 5×2cv) | ~5 min |
| Importance, SHAP, top-*k* ablation | ~8 min |
| Calibration, profiling, robustness | ~5 min |
| CN2 (runs last) | ~10 min |

---

## Troubleshooting

**`aws s3 sync` fails.** Two alternatives are commented in the download cell: a Kaggle
mirror (requires `kaggle.json`) and mounting your own copy from Drive.

**Session dies during training.** Out of memory. Lower `sample_frac` to `0.02` or
`max_rows_total` to `100_000` in the `if FREE_TIER:` block. Checkpointed stages are
already safe on Drive.

**`Orange3` fails to install.** Expected on some Colab images and handled: the notebook
prints a notice and substitutes a depth-limited decision tree as the interpretable-rule
baseline. If you report that substitution, say so in the paper — it is not CN2.

**`LogisticRegression got an unexpected keyword argument 'multi_class'`.** You are on
scikit-learn ≥ 1.8, where the argument was removed. The notebook does not pass it;
multinomial is the default. If you see this, you are running an older copy of the
notebook.

**`XGBoostError: value 0 for Parameter num_class`.** Protocol C is binary while
`build_models()` configures multi-class. The notebook calls `set_params(objective=
"binary:logistic")` before fitting; check that line is present.

**`AssertionError: row sums ... != class supports`.** This is the safety check working as
designed, not a bug. It means a confusion matrix does not reconcile with the observed
class counts. Do not suppress it — investigate.

**Protocol B prints `WARNING - classes on only one side`.** The temporal split has placed
a class entirely in train or test. The notebook ranks flows **within each class** to
prevent this; if you changed that to rank within each day, you will see this warning,
because each attack family runs as one contiguous burst inside its day.

---

## What to check before trusting a run

1. Dataset composition prints **Benign above 80%** and all fifteen classes present,
   including `SQL-Injection` and `BruteForce-Web`.
2. The cap line reads `Capped: kept ALL N rare-class flows + M common-class flows`.
3. Protocol B prints identical train and test class lists, with no `WARNING`.
4. No `AssertionError` from `verified_confusion()`.
5. `results_manifest.json` reports `n_flows = 150000` and `n_features = 62`.

If the manifest reports a round `n_flows` that matches a `quick_run` cap rather than the
configured one, the stale cache was reused. Set `FORCE_REBUILD = True` and rerun.
