#!/usr/bin/env python3
"""
Replicates the published pipeline of ml_nids_ids2018_experiments.ipynb exactly,
then runs the two follow-up experiments on the dataset it produces.

Why this exists
---------------
A reimplementation built from the paper's prose did not reproduce the published
baseline (0.78 against 0.8565).  The cause is that the notebook in the
repository differs from the code that produced the published tables: its
RARE_KEEP_ALL holds six classes, while table1_dataset_composition.csv shows
DoS-GoldenEye at 389 of ~41,508 and DoS-Slowloris at 117 of ~10,990 -- i.e.
sampled at 3%, not retained in full.  This file therefore copies the notebook's
own loading, cleaning and attribute-selection code verbatim, with RARE_KEEP_ALL
set to the four classes the paper and Table 2 describe, and CHECKS the result
against the published composition before running anything.

If the check passes, the notebook's RARE_KEEP_ALL should be set to four classes
in the repository so that the released artefact reproduces the paper.

Experiments
-----------
  C          Protocol C decomposed: one model, test partition sliced into
             both families / Bot alone / Infiltration alone.  The 'both' row
             must reproduce the published 0.6403 (XGBoost) and 0.6221 (RF).
  factorial  Duplicate removal (on/off) x non-finite handling (delete/impute),
             measuring the timestamp effect in each cell.

Usage
-----
    python replicate.py --data /kaggle/working/ids2018 --out /kaggle/working/rep
"""
import argparse, gc, hashlib, json, os, random, re, sys, time
import numpy as np, pandas as pd

SEED_MAIN = 42
SEEDS     = (42, 7, 2024)
CHUNK     = 200_000
FRAC      = 0.03
MAXROWS   = 150_000
MINCLASS  = 50

LEAK_ALWAYS    = ["timestamp", "flow id", "src ip", "dst ip", "src port"]
LEAK_DEBATABLE = ["dst port", "protocol"]

# the four classes the paper names; the repository notebook wrongly holds six
RARE_KEEP_ALL = {"SQL-Injection", "BruteForce-Web", "BruteForce-XSS",
                 "DDoS-LOIC-UDP"}

LABEL_MAP = {
    "benign": "Benign", "bot": "Bot",
    "ddos attack-hoic": "DDoS-HOIC", "ddos attack-loic-udp": "DDoS-LOIC-UDP",
    "ddos attacks-loic-http": "DDoS-LOIC-HTTP",
    "dos attacks-goldeneye": "DoS-GoldenEye", "dos attacks-hulk": "DoS-Hulk",
    "dos attacks-slowhttptest": "DoS-SlowHTTPTest",
    "dos attacks-slowloris": "DoS-Slowloris",
    "ftp-bruteforce": "FTP-BruteForce", "ssh-bruteforce": "SSH-BruteForce",
    "infilteration": "Infiltration",
    "brute force -web": "BruteForce-Web", "brute force -xss": "BruteForce-XSS",
    "sql injection": "SQL-Injection",
}

# results/tables/table1_dataset_composition.csv, for the self-check
PUBLISHED = {
    "Benign": 122769, "DDoS-HOIC": 6399, "DDoS-LOIC-HTTP": 5184,
    "DoS-Hulk": 4205, "Bot": 2598, "DDoS-LOIC-UDP": 1730,
    "SSH-BruteForce": 1616, "FTP-BruteForce": 1532, "Infiltration": 1518,
    "DoS-SlowHTTPTest": 1015, "BruteForce-Web": 611, "DoS-GoldenEye": 389,
    "BruteForce-XSS": 230, "DoS-Slowloris": 117, "SQL-Injection": 87,
}


def set_seed(r):
    random.seed(r); np.random.seed(r); os.environ["PYTHONHASHSEED"] = str(r)


def norm_cols(df):
    df.columns = (df.columns.str.strip().str.lower()
                  .str.replace(r"\s+", " ", regex=True))
    return df


# ------------------------------- notebook cell 11, verbatim but for the set
def load_one(path, frac, seed):
    parts = []
    for chunk in pd.read_csv(path, chunksize=CHUNK, low_memory=False):
        chunk = norm_cols(chunk)
        if "label" not in chunk.columns:
            continue
        chunk = chunk[chunk["label"].astype(str).str.lower() != "label"]
        chunk = chunk.drop(columns=[c for c in ["flow id", "src ip", "dst ip",
                                                "src port"] if c in chunk.columns],
                           errors="ignore")
        if frac < 1.0:
            lab = (chunk["label"].astype(str).str.strip().str.lower()
                   .map(LABEL_MAP).fillna(chunk["label"]))
            rare = lab.isin(RARE_KEEP_ALL)
            chunk = pd.concat([chunk[rare],
                               chunk[~rare].sample(frac=frac, random_state=seed)])
        parts.append(chunk)
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df["source_file"] = os.path.basename(path)
    return df


# ------------------------------- notebook cell 12, with the two factorial knobs
def build_dataset(df, dedup="published", impute=False, verbose=True):
    """dedup: "published" = the notebook's key (every column but label and
    source_file, so timestamp, dst port and protocol are part of it);
    "behavioural" = the 62 behavioural attributes plus the label, which is what
    Section 3.3 of the paper describes; "off" = no duplicate removal."""
    df = df.copy()
    df["label"] = (df["label"].astype(str).str.strip().str.lower()
                   .map(LABEL_MAP).fillna(df["label"]))
    feat_cols = [c for c in df.columns if c not in ("label", "source_file")]
    for c in feat_cols:
        if c not in LEAK_ALWAYS + ["timestamp"]:
            df[c] = pd.to_numeric(df[c], errors="coerce", downcast="float")

    df = df.replace([np.inf, -np.inf], np.nan)
    subset = [c for c in feat_cols if c != "timestamp"]
    n0 = len(df)
    if impute:
        num = [c for c in subset if pd.api.types.is_numeric_dtype(df[c])]
        df[num] = df[num].fillna(df[num].median())
        df = df.dropna(subset=subset)
    else:
        df = df.dropna(subset=subset)
    if verbose:
        print(f"[prep] dropped {n0-len(df):,} rows with NaN/Inf")

    if dedup != "off":
        if dedup == "published":
            key = feat_cols
        elif dedup == "behavioural":
            key = [c for c in feat_cols
                   if c not in LEAK_ALWAYS + LEAK_DEBATABLE] + ["label"]
        else:
            raise ValueError(f"unknown dedup mode {dedup!r}")
        n0 = len(df); df = df.drop_duplicates(subset=key)
        if verbose:
            print(f"[prep] dropped {n0-len(df):,} duplicate flow records "
                  f"({100*(n0-len(df))/max(n0,1):.2f}%) on the {dedup} key "
                  f"of {len(key)} columns")

    num_only = df[[c for c in feat_cols if pd.api.types.is_numeric_dtype(df[c])]]
    zero_mask = (num_only == 0).all(axis=1)
    if verbose:
        print(f"[prep] all-zero feature vectors: {int(zero_mask.sum()):,}")
    df = df.loc[~zero_mask].copy()

    vc = df["label"].value_counts()
    keep = vc[vc >= MINCLASS].index
    dropped = sorted(set(vc.index) - set(keep))
    if verbose and dropped:
        print(f"[prep] dropping classes with < {MINCLASS} instances: {dropped}")
    df = df[df["label"].isin(keep)]

    if len(df) > MAXROWS:
        is_rare = df["label"].isin(RARE_KEEP_ALL)
        n_rare = int(is_rare.sum())
        n_common = min(max(MAXROWS - n_rare, 1000), int((~is_rare).sum()))
        df = pd.concat([df[is_rare],
                        df[~is_rare].sample(n=n_common, random_state=SEED_MAIN)])
        if verbose:
            print(f"[prep] capped: all {n_rare:,} rare + {n_common:,} common")
    return df.reset_index(drop=True)


# ------------------------------- notebook cell 15, verbatim
def select_features(df):
    all_cols = [c for c in df.columns if c not in ("label", "source_file")]
    leak_always = [c for c in all_cols if c in LEAK_ALWAYS]
    leak_debate = [c for c in all_cols if c in LEAK_DEBATABLE]
    num_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df[c])]
    const_cols = [c for c in num_cols if df[c].nunique(dropna=False) <= 1]
    dup_cols, seen = [], {}
    for c in num_cols:
        if c in const_cols:
            continue
        key = hashlib.md5(pd.util.hash_pandas_object(df[c], index=False)
                          .values.tobytes()).hexdigest()
        if key in seen:
            dup_cols.append(c)
        else:
            seen[key] = c
    drop = set(leak_always + leak_debate + const_cols + dup_cols)
    primary = [c for c in num_cols if c not in drop]
    return primary


def build_model(name, n_classes, seed, n_jobs):
    if name == "XGBoost":
        from xgboost import XGBClassifier
        kw = dict(n_estimators=200, max_depth=6, learning_rate=0.1,
                  subsample=0.9, colsample_bytree=0.8, tree_method="hist",
                  n_jobs=n_jobs, random_state=seed, verbosity=0)
        if n_classes == 2:
            return XGBClassifier(objective="binary:logistic",
                                 eval_metric="logloss", **kw)
        return XGBClassifier(objective="multi:softprob",
                             eval_metric="mlogloss", **kw)
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=150, max_features="sqrt",
                                  class_weight="balanced_subsample",
                                  n_jobs=n_jobs, random_state=seed)


def ts_numeric(s):
    return (pd.to_datetime(s, errors="coerce", dayfirst=True)
            .astype("int64") // 10**9).astype(np.float32)


# ------------------------------------------------------------- experiment C
def _daykey(fn):
    m = re.search(r"(\d{2})-(\d{2})-(\d{4})", fn)
    return f"{m.group(3)}{m.group(2)}{m.group(1)}" if m else "99999999"


def exp_protocolC(df, feats, out_dir, n_jobs):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 precision_recall_fscore_support, roc_auc_score)
    days = sorted(df["source_file"].unique(), key=_daykey)
    cut = int(np.ceil(len(days) * 0.7))
    trm = df["source_file"].isin(set(days[:cut])).to_numpy()
    tem = df["source_file"].isin(set(days[cut:])).to_numpy()
    print(f"[C] train days {len(days[:cut])} | test days {len(days[cut:])}")
    print(f"[C] train {trm.sum():,} | test {tem.sum():,}")

    fam = df["label"].to_numpy()
    y = (fam != "Benign").astype(int)
    X = df[feats].to_numpy(dtype=np.float32)
    unseen = sorted(set(fam[tem]) - set(fam[trm]) - {"Benign"})
    print(f"[C] families never seen in training: {unseen}")
    if not unseen:
        print("[C] nothing to decompose"); return

    fam_te, y_te = fam[tem], y[tem]
    rows = []
    for name in ["XGBoost", "Random Forest"]:
        set_seed(SEED_MAIN)
        m = build_model(name, 2, SEED_MAIN, n_jobs)
        t0 = time.time(); m.fit(X[trm], y[trm]); fit_s = time.time() - t0
        yp = m.predict(X[tem]); pr = m.predict_proba(X[tem])[:, 1]
        slices = {"both": np.ones(len(fam_te), bool)}
        for f in unseen:
            slices[f"{f} only"] = (fam_te == "Benign") | (fam_te == f)
        for tag, sel in slices.items():
            if sel.sum() == 0 or len(np.unique(y_te[sel])) < 2:
                continue
            yt, ypp, prr = y_te[sel], yp[sel], pr[sel]
            row = dict(Model=name, Unseen=tag, n_test=int(sel.sum()),
                       n_unseen=int((yt == 1).sum()),
                       Accuracy=accuracy_score(yt, ypp),
                       BalancedAcc=balanced_accuracy_score(yt, ypp),
                       MacroF1=precision_recall_fscore_support(
                           yt, ypp, average="macro", zero_division=0)[2],
                       MacroAUC=roc_auc_score(yt, prr),
                       UnseenRecall=float((ypp[yt == 1] == 1).mean()),
                       TrainSec=round(fit_s, 1))
            rows.append(row)
            print(f"[C] {name:<14} {tag:<22} bal-acc={row['BalancedAcc']:.4f}  "
                  f"recall={row['UnseenRecall']:.4f}", flush=True)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(os.path.join(out_dir, "protocolC_decomposed.csv"),
                        index=False)
    print("\n" + res.round(4).to_string(index=False))
    for mdl, target in (("XGBoost", 0.6403), ("Random Forest", 0.6221)):
        got = res[(res.Model == mdl) & (res.Unseen == "both")]["BalancedAcc"]
        if len(got):
            d = abs(float(got.iloc[0]) - target)
            print(f"[C] CHECK {mdl:<14} both = {float(got.iloc[0]):.4f}  "
                  f"published {target}  diff {d:.4f}  "
                  f"{'OK' if d < 0.02 else '** MISMATCH **'}")


# ----------------------------------------------------- experiment: factorial
def exp_factorial(raw, out_dir, n_jobs):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import balanced_accuracy_score
    rows = []
    for dedup in ("published", "behavioural", "off"):
        for impute in (False, True):
            cell = (f"dedup={dedup}, "
                    f"non-finite={'imputed' if impute else 'deleted'}")
            d = build_dataset(raw, dedup=dedup, impute=impute, verbose=False)
            feats = select_features(d)
            d = d.assign(_ts=ts_numeric(d["timestamp"])).dropna(subset=["_ts"])
            y = d["label"].astype("category").cat.codes.to_numpy()
            n_cls = len(np.unique(y))
            for seed in SEEDS:
                set_seed(seed)
                base = None
                for cond, cols in (("A", feats), ("A+timestamp", feats + ["_ts"])):
                    X = d[cols].to_numpy(dtype=np.float32)
                    Xtr, Xte, ytr, yte = train_test_split(
                        X, y, test_size=0.2, stratify=y, random_state=seed)
                    m = build_model("XGBoost", n_cls, seed, n_jobs)
                    m.fit(Xtr, ytr)
                    ba = balanced_accuracy_score(yte, m.predict(Xte))
                    if cond == "A":
                        base = ba
                    rows.append(dict(cell=cell, dedup=dedup, impute=impute,
                                     seed=seed, n_flows=len(d), n_classes=n_cls,
                                     n_attributes=len(cols), Condition=cond,
                                     BalancedAcc=ba,
                                     Delta=None if cond == "A" else ba - base))
                    print(f"[F] {cell:<42} seed={seed:<5} {cond:<12} "
                          f"bal-acc={ba:.4f}", flush=True)
            del d; gc.collect()

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "preprocessing_factorial_raw.csv"),
               index=False)
    base = res[res.Condition == "A"].set_index(["cell", "seed"])["BalancedAcc"]
    d = res[res.Condition == "A+timestamp"].copy()
    d["base"] = d.set_index(["cell", "seed"]).index.map(base)
    summ = (d.groupby("cell")
              .agg(n_flows=("n_flows", "first"), n_classes=("n_classes", "first"),
                   base_bal_acc=("base", "mean"), delta_mean=("Delta", "mean"),
                   delta_sd=("Delta", lambda s: s.std(ddof=1)),
                   n_seeds=("Delta", "size")).reset_index())
    summ.round(4).to_csv(
        os.path.join(out_dir, "preprocessing_factorial_summary.csv"), index=False)
    print("\n" + summ.round(4).to_string(index=False))


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="rep")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--skip-check", action="store_true",
                    help="run the experiments even if the composition check fails")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    set_seed(SEED_MAIN)

    csvs = sorted(os.path.join(a.data, f) for f in os.listdir(a.data)
                  if f.lower().endswith(".csv"))
    if not csvs:
        sys.exit(f"no CSV files in {a.data}")
    print(f"[load] {len(csvs)} daily capture files", flush=True)

    frames = []
    for p in csvs:
        t0 = time.time()
        d = load_one(p, FRAC, SEED_MAIN)
        if d is not None:
            frames.append(d)
            print(f"[load] {os.path.basename(p):<55} {len(d):>9,} rows "
                  f"({time.time()-t0:.0f}s)", flush=True)
    raw = pd.concat(frames, ignore_index=True); del frames; gc.collect()
    print(f"[load] combined {raw.shape}", flush=True)

    df = build_dataset(raw)
    feats = select_features(df)
    print(f"\n[prep] final: {len(df):,} flows x {len(feats)} attributes, "
          f"{df['label'].nunique()} classes")

    # ---- self-check against the published composition
    got = df["label"].value_counts().to_dict()
    print("\n[check] class            published   this run   diff")
    worst, ok = 0.0, True
    for k, v in sorted(PUBLISHED.items(), key=lambda x: -x[1]):
        g = got.get(k, 0)
        rel = abs(g - v) / max(v, 1)
        worst = max(worst, rel)
        print(f"[check] {k:<18} {v:>9,} {g:>10,} {100*rel:>7.1f}%")
    missing = set(PUBLISHED) - set(got)
    extra = set(got) - set(PUBLISHED)
    if missing: print(f"[check] MISSING classes: {sorted(missing)}"); ok = False
    if extra:   print(f"[check] EXTRA classes  : {sorted(extra)}"); ok = False
    print(f"[check] largest relative difference: {100*worst:.1f}%")
    if worst > 0.10 or not ok:
        print("[check] ** the composition does not match the published table **")
        if not a.skip_check:
            print("[check] stopping.  Send this table back; re-run with "
                  "--skip-check to proceed anyway.")
            return
    else:
        print("[check] OK -- this reproduces table1_dataset_composition.csv")

    df.to_parquet(os.path.join(a.out, "dataset_published_design.parquet"),
                  index=False)
    with open(os.path.join(a.out, "composition.json"), "w") as f:
        json.dump(got, f, indent=2)

    print("\n" + "=" * 78 + "\n Protocol C, decomposed\n" + "=" * 78)
    exp_protocolC(df, feats, a.out, a.jobs)

    print("\n" + "=" * 78 + "\n Preprocessing factorial\n" + "=" * 78)
    exp_factorial(raw, a.out, a.jobs)


if __name__ == "__main__":
    main()
