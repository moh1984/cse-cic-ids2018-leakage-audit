# Beyond Accuracy: Quantifying Timestamp Leakage in Flow-Based ML Intrusion Detection on CSE-CIC-IDS2018

Reproducible pipeline and results for a leakage-controlled evaluation of six machine
learning classifiers on the CSE-CIC-IDS2018 network intrusion detection benchmark.

**Mohammad Alkhazaleh** (Isra University, Amman) · **Mahmoud Baklizi** (University of Petra, Amman) ·
**Mosab Alzghoul** (Isra University, Amman) · **Hamza Alshawabkeh** (Isra University, Amman)

> **Headline finding.** Re-admitting the flow `Timestamp` adds **9.4 ± 1.3 points** of
> balanced accuracy across three seeds and drives macro-AUC to **0.9997**, while
> destination port and protocol together add **0.4 ± 0.6 points** — an effect whose sign
> changes between seeds. Because every attack family in this corpus was executed inside a
> scheduled window, the timestamp alone carries essentially the whole leakage effect.
> Prior work recommends discarding identifier columns; this repository supplies the
> measurement of what each one is worth.

---

## Results at a glance

**Protocol A — random stratified split, 62 behavioural attributes, 15 classes, n = 150,000**

| Model | Accuracy | Balanced acc. | Macro-F1 | Macro-AUC |
|---|---|---|---|---|
| XGBoost | 0.9840 | 0.8496 | **0.8618** | 0.9862 |
| LightGBM | 0.9556 | **0.8756** | 0.8590 | 0.9841 |
| Random Forest | 0.9761 | 0.8366 | 0.8404 | 0.9743 |
| MLP | 0.9785 | 0.7739 | 0.7923 | 0.9822 |
| CN2 Rule Induction † | 0.9739 | 0.7345 | 0.7474 | 0.9670 |
| Logistic Regression | 0.6085 | 0.8443 | 0.5878 | 0.9729 |

† trained on a 25,000-flow subsample; see Section 3.5 of the paper.

Across five seeds: XGBoost 0.8562 ± 0.0074 balanced accuracy, LightGBM 0.8746 ± 0.0051,
Random Forest 0.8382 ± 0.0115. All three pairwise gaps exceed the combined standard
deviation, so the ordering is stable.

**Protocol comparison — XGBoost**

| Protocol | Accuracy | Balanced acc. | Macro-F1 | Macro-AUC |
|---|---|---|---|---|
| A — random split | 0.9840 | 0.8496 | 0.8618 | 0.9862 |
| B — within-class temporal | 0.9640 | 0.8684 | 0.8685 | 0.9817 |
| A + destination port and protocol | 0.9843 | 0.8598 | 0.8705 | 0.9882 |
| **A + timestamp** | 0.9922 | **0.9547** | **0.9646** | **0.9996** |
| C — unseen attack families (binary) | 0.8353 | **0.6403** | 0.6709 | 0.8107 |

Seed-42 values. Across three seeds the timestamp effect is +0.094 ± 0.013 balanced
accuracy for XGBoost and +0.068 ± 0.008 for Random Forest, while port and protocol give
+0.004 ± 0.006 and +0.014 ± 0.007 respectively — see `results/tables/table6b_*`.

### Other findings

- **Infiltration recall is 0.0625** on 304 test instances, behind an aggregate accuracy
  of 0.9840. Aggregate metrics conceal near-total failure on the stealthiest class.
- **The error floor is 0.525% of the corpus.** 788 of 3,058 flows in groups of identical
  feature vectors carry a minority label, so no deterministic classifier can exceed
  0.9947 accuracy. Decomposed by class, the accuracy-optimal decision rule already
  delivers 93% of its recall for DoS-SlowHTTPTest but only 7% for Infiltration —
  separating contention in the feature representation from failure of the model. Note
  that the bound is on *total error*, not on any single class's recall.
- **Ten of sixty-two attributes match or exceed the full-attribute macro-F1** (0.8509 vs
  0.8428) under a ranking derived without reference to the test partition. The advantage
  holds at every seed tested: +0.0129 ± 0.0050 macro-F1 across three seeds.
- **Under realisable adversarial perturbation**, gradient boosting loses 7–10 points of
  attack-detection accuracy where a multilayer perceptron loses 56.
- **McNemar's test and the 5×2cv paired *t*-test disagree on every model pair**, because
  they answer different questions: McNemar compares two fitted models on one test
  partition, 5×2cv compares learning algorithms across resamplings. The test this paper
  argues against is the naive paired *t*-test computed across ordinary *k*-fold folds,
  whose folds share training data; 5×2cv is the alternative we adopt.
- **Between-day temporal splitting is structurally infeasible** on this corpus in the
  multi-class setting: each attack family occupies one or two capture days, so any
  day-level partition places entire classes on a single side.

---

## Repository layout

```
.
├── notebooks/
│   └── ml_nids_ids2018_experiments.ipynb   # the complete pipeline (Colab-ready)
├── scripts/
│   ├── replicate.py                        # Protocol C decomposition + preprocessing factorial
│   └── leakage_scale.py                    # sample-size sweep to two million flows
├── results/
│   ├── environment.json                    # captured hardware and library versions
│   ├── results_manifest.json               # machine-readable summary of the notebook's results
│   ├── TABLES.md                           # map from CSV file to manuscript table
│   ├── FIGURES.md                          # map from image file to manuscript figure
│   ├── tables/                             # 40 CSV tables
│   ├── revision/                           # results added during peer review
│   └── figures/                            # 8 figures at 300 dpi
├── docs/
│   ├── REPRODUCING.md                      # step-by-step reproduction guide
│   └── REVISION.md                         # the three experiments added in revision
├── requirements.txt
├── .gitignore
├── CITATION.cff
├── LICENSE
└── README.md
```

Every table and figure in `results/` is generated by the notebook, except the contents
of `results/revision/`, which `scripts/replicate.py` and `scripts/leakage_scale.py`
produce. Nothing is hand-edited. Confusion matrices are written only after an assertion that row marginals
equal observed class supports.

`results/` holds more than the manuscript reports: two of the eight figures and several
of the CSV tables are outputs retained for transparency that the paper does not
reproduce. `TABLES.md` and `FIGURES.md` state, for each file, which manuscript table or
figure it corresponds to, or that it is unreported.

---

## Reproducing

The pipeline runs end to end on the free tier of Google Colab (2 vCPU, ~12.7 GB RAM, no
GPU) in roughly 70–90 minutes including the dataset download.

1. Open `notebooks/ml_nids_ids2018_experiments.ipynb` in Colab. Set the runtime to
   **CPU** — no GPU is used.
2. Set `quick_run = True` in the configuration cell and run all cells. This completes a
   smoke test of the whole pipeline in about 10 minutes; the numbers it produces are not
   meaningful.
3. Set `quick_run = False` and `FORCE_REBUILD = True`, then run all cells again for the
   full experiment.
4. Results are written to `artifacts/` and, if Drive is mounted, checkpointed after each
   stage so that a session reset costs one stage rather than the whole run.

Full detail, including local execution and troubleshooting, is in
[`docs/REPRODUCING.md`](docs/REPRODUCING.md).

### Data

CSE-CIC-IDS2018 is distributed publicly by the Canadian Institute for Cybersecurity. The
notebook downloads it from the official S3 bucket:

```bash
aws s3 sync --no-sign-request \
  "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" ./data/ids2018
```

The corpus is approximately 6.4 GB of CSV files across ten daily captures. It is **not**
included in this repository.

### Sampling design

The full corpus (~16.2M flows) exceeds free-tier memory. We draw a 3% uniform sample of
the common classes while retaining **in full** the four scarcest classes
(SQL-Injection, BruteForce-Web, BruteForce-XSS, DDoS-LOIC-UDP), then cap the total at
150,000 flows by subsampling common classes only.

This is a deliberate stratified design, **not** the natural class distribution. Rare-class
proportions are inflated by construction; common-class proportions retain their relative
ratios. All macro-averaged metrics are computed on this basis.

---

## Attribute exclusions

Of 79 numeric attributes, 17 are removed and 62 retained.

| Reason | Count | Attributes |
|---|---|---|
| **Leakage** | 3 | `timestamp`, `dst port`, `protocol` |
| **Zero variance** | 8 | `fwd/bwd blk rate avg`, `fwd/bwd byts/b avg`, `fwd/bwd pkts/b avg`, `bwd psh flags`, `bwd urg flags` |
| **Exact duplicates** | 6 | `fwd seg size avg`, `subflow fwd byts`, `subflow fwd pkts`, `subflow bwd pkts`, `cwe flag count`, `syn flag cnt` |

Source and destination IP addresses and source port are dropped at ingest.

The three leakage attributes are excluded from the primary experiments and re-admitted
only in the controlled ablation, which is what makes the headline measurement possible.

---

## Environment

Results in `results/` were produced on:

| | |
|---|---|
| CPU | Intel Xeon @ 2.20 GHz, 2 logical cores |
| RAM | 12.67 GB |
| GPU | none |
| Python | 3.12.13 |
| scikit-learn | 1.9.0 |
| XGBoost | 3.3.0 |
| LightGBM | 4.7.0 |
| SHAP | 0.52.0 |
| Random seed | 42 |

The exact captured environment is in `results/environment.json`.

---

## Known limitations

- **Seeds.** The headline table is repeated across five seeds, and the leakage ablation,
  Protocol C and the ten-versus-sixty-two comparison across three. Protocol B,
  calibration and the perturbation stress test remain single-seed; differences of one
  point or less within those tables should not be ranked.
- **Small-support classes.** SQL-Injection (17 test instances), DoS-Slowloris (23),
  BruteForce-XSS (46) and DoS-GoldenEye (78) yield unstable point estimates. We report
  them for completeness and do not rank models on them.
- **CN2 comparability.** CN2 trains on a fifth of the data available to the other
  classifiers; its deficit is partly a computational artefact.
- **No hyperparameter search.** Every configuration is a fixed conventional setting, so
  the comparison is between defaults rather than between model families at their optima.
- **Protocol C holds out two families at once.** Bot and Infiltration are both unseen,
  and Infiltration is the hardest class even when seen, so the aggregate 0.6403 blends
  two very different cases. The revision separates them: 0.7231 balanced accuracy against
  Bot alone, with 0.4492 recall on the unseen family, and 0.4985 — chance — against
  Infiltration alone, whose recall is exactly zero. The aggregate should be read with
  that decomposition rather than as an upper bound on the novelty penalty; see
  `results/revision/protocolC_decomposed.csv`.
- **Error floor scope.** The floor is measured on the 150,000-flow sample after exact
  duplicates were removed. The key is the full attribute vector with the label and the
  `source_file` column excluded, so it carries the timestamp and the two debatable
  identifier columns; `docs/REVISION.md` measures how much that choice of key matters.
  The corresponding value for the full corpus may differ and would need to be recomputed
  on it.
- **Single corpus.** Cross-dataset validation on CICIDS2017 is the highest-value
  extension and is scaffolded but disabled in the notebook (`RUN_CROSS = False`).
- **Perturbation model.** The robustness analysis uses random realisable perturbation,
  not an optimised evasion attack; it establishes a lower bound on vulnerability.

---

## Citation

If you use this code or these results, please cite the paper (see `CITATION.cff`).

## License

Code is released under the MIT License (see `LICENSE`). The CSE-CIC-IDS2018 dataset is
subject to its own terms from the Canadian Institute for Cybersecurity.

## Contact

Open an issue, or contact the corresponding author, Mohammad Alkhazaleh
(m.alkhazaleh@iu.edu.jo).

---

## Changelog

### v2.0 — peer review (current)

- **Fixed:** `RARE_KEEP_ALL` in the notebook listed six classes where the published tables
  were produced with four, so versions 1.x did not reproduce
  `results/tables/table1_dataset_composition.csv`. See `docs/REVISION.md` for the evidence.
  `scripts/replicate.py` now verifies the composition class by class before running
  anything, which is how the defect was found.
- **Added:** Protocol C decomposed by unseen family. Against Bot alone the detector
  reaches 0.7231 balanced accuracy with 0.4492 recall; against Infiltration alone it
  reaches 0.4985 with recall of exactly zero. The published 0.6403 was the mean of a
  partial success and a complete failure.
- **Added:** a preprocessing ablation over three duplicate-removal keys. Deduplicating on
  the behavioural attributes alone collapses FTP-BruteForce to twenty-nine distinct
  vectors and DoS-SlowHTTPTest to thirty-three, both beneath the fifty-instance floor, so
  thirteen labelled families remain where there were fifteen. Two of the fifteen attack
  families in this corpus are almost entirely duplicate traffic.
- **Added:** a sample-size sweep to two million flows. The timestamp effect grows with the
  sample and converges on the published 9.4 points.
- **Removed:** `paper/paper.md` and `paper/paper.docx`. A second copy of the manuscript in
  Markdown had drifted from the submitted version, which is exactly the failure mode this
  repository exists to argue against. The manuscript itself is not redistributed here; cite
  it through the journal.

### v1.1 — post-review corrections

- **Fixed:** irreducible error floor is now Σ_g (n_g − max_c n_{g,c}) / N, the count of
  minority-label instances. The previous figure reported the share of flows in ambiguous
  groups and exceeded the theoretical maximum.
- **Fixed:** the top-*k* ablation ranked features by permutation importance on the test
  partition and then scored the selected subsets on that same partition. Ranking now uses
  a validation split held out of training; the test partition is untouched until final
  evaluation. Overlap between the two rankings is reported.
- **Fixed:** the ablation used 100 trees while the headline table used 150, so the two
  tables did not reconcile. `S["abl_trees"]` is now tied to `S["rf_trees"]`.
- **Fixed:** latency profiling had no warm-up, one repetition, one undocumented batch
  size, and mixed models that do and do not include preprocessing in the measured path.
  Replaced with a documented protocol and a batch sweep.
- **Renamed:** `LatencyMsPerFlow` → `AmortisedMsPerFlow` in the headline table; it is a
  batch time divided by row count, not a latency.
- **Added:** `RUN_MULTISEED` cell reporting mean ± SD across five seeds with a
  separability check.
- **Added:** per-class irreducible error floor (`table4c`), which turned out to carry the
  substantive finding: DoS-SlowHTTPTest is at its attainable ceiling while Infiltration is
  not.

### v1.0

Initial release.

