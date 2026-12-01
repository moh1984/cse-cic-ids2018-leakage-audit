#!/usr/bin/env python3
"""
Full-corpus leakage ablation for CSE-CIC-IDS2018, as a sample-size sweep.

Answers the reviewer's generalisation concern about the 150,000-flow sample by
re-running ONLY the timestamp / port / protocol ablation at increasing corpus
sizes up to the complete 16.2 M flows, holding the estimator and every other
choice fixed.

Design notes
------------
* The ablation is the only experiment repeated.  Nothing else in the paper needs
  to change, so nothing else is recomputed.
* Sizes run smallest-first and each size writes its own CSV.  If the session dies
  or memory runs out at a larger size, every completed size is already on disk
  and the partial sweep is still reportable.
* Seeds are reduced at the largest sizes (see LADDER).  The variance estimate
  comes from the small sizes; the large sizes establish the point estimate.
* Everything is float32 and only the needed columns are read, which is what makes
  the full corpus fit at all.

Usage
-----
    python leakage_scale.py --data /path/to/ids2018/csvs --out results/

On Colab:
    !python leakage_scale.py --data /content/data/ids2018 --out /content/drive/MyDrive/leak_scale
"""
import argparse, gc, glob, hashlib, json, os, random, sys, time
import numpy as np, pandas as pd

# ---------------------------------------------------------------- configuration
# Section 3.2 of the paper keeps the FOUR scarcest classes in full, whose counts
# after cleaning are 87, 611, 230 and 1,730.  Keeping more than these inflates
# easy minority classes and raises balanced accuracy spuriously.
RARE_KEEP_ALL = {"SQL-Injection", "BruteForce-Web", "BruteForce-XSS",
                 "DDoS-LOIC-UDP"}

# The 14 attributes removed by the paper's selection (Section 3.4), besides the
# three leaky ones.  Used by --paper-attrs so that every rung carries exactly the
# 62 attributes of the published tables, whatever the corpus size.
PAPER_DROP = ["bwd blk rate avg", "bwd byts/b avg", "bwd pkts/b avg",
              "bwd psh flags", "bwd urg flags", "fwd blk rate avg",
              "fwd byts/b avg", "fwd pkts/b avg",
              "cwe flag count", "fwd seg size avg", "subflow bwd pkts",
              "subflow fwd byts", "subflow fwd pkts", "syn flag cnt"]

MIN_PER_CLASS = 50          # never let a class fall below this when subsampling

LABEL_MAP = {
    "benign": "Benign", "bot": "Bot",
    "ddos attack-hoic": "DDoS-HOIC", "ddos attack-loic-udp": "DDoS-LOIC-UDP",
    "ddos attacks-loic-http": "DDoS-LOIC-HTTP",
    "dos attacks-goldeneye": "DoS-GoldenEye", "dos attacks-hulk": "DoS-Hulk",
    "dos attacks-slowhttptest": "DoS-SlowHTTPTest", "dos attacks-slowloris": "DoS-Slowloris",
    "ftp-bruteforce": "FTP-BruteForce", "ssh-bruteforce": "SSH-BruteForce",
    "infilteration": "Infiltration",              # misspelled in the source files
    "brute force -web": "BruteForce-Web", "brute force -xss": "BruteForce-XSS",
    "sql injection": "SQL-Injection",
}

DROP_AT_INGEST = ["flow id", "src ip", "dst ip", "src port"]
LEAKY          = ["dst port", "protocol", "timestamp"]

# (n_rows, seeds)  -- None means the complete corpus
LADDER = [(150_000, (42, 7, 2024)),
          (500_000, (42, 7, 2024)),
          (2_000_000, (42, 7, 2024)),
          (6_000_000, (42,)),
          (None,      (42,))]

CONDITIONS = ["A", "A+port/protocol", "A+timestamp"]
MODELS     = ["XGBoost", "Random Forest"]


def set_global_seed(r):
    random.seed(r); np.random.seed(r); os.environ["PYTHONHASHSEED"] = str(r)


def norm_cols(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    return df


# ---------------------------------------------------------------- stage 1: ingest
def ingest(data_dir, cache, chunksize=400_000, frac=1.0, seed=42, paper_attrs=False):
    """Read every daily CSV in chunks, clean, and write one parquet.

    Memory stays bounded because each chunk is reduced to float32 and appended
    to a per-file parquet before the next chunk is read.
    """
    if os.path.exists(cache):
        print(f"[ingest] cache present, skipping: {cache}")
        return cache

    csvs = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csvs:
        sys.exit(f"[ingest] no CSV files found in {data_dir}")
    print(f"[ingest] {len(csvs)} daily capture files")

    parts, total_raw = [], 0
    for path in csvs:
        t0, frames = time.time(), []
        for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
            chunk = norm_cols(chunk)
            if "label" not in chunk.columns:
                continue
            chunk = chunk[chunk["label"].astype(str).str.lower() != "label"]
            chunk = chunk.drop(columns=[c for c in DROP_AT_INGEST if c in chunk.columns],
                               errors="ignore")
            total_raw += len(chunk)

            chunk["label"] = (chunk["label"].astype(str).str.strip().str.lower()
                              .map(LABEL_MAP).fillna(chunk["label"]))
            # timestamp -> unix seconds, kept as a float32 column like the notebook
            if "timestamp" in chunk.columns:
                chunk["timestamp"] = (pd.to_datetime(chunk["timestamp"], errors="coerce",
                                                     dayfirst=True)
                                      .astype("int64") // 10**9).astype(np.float32)
            feat = [c for c in chunk.columns if c != "label"]
            for c in feat:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce", downcast="float")
            chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna(subset=feat)
            if frac < 1.0:
                # keep the scarce classes in full; subsample the rest.  Taking a
                # fraction here and then n rows later is equivalent to taking n
                # rows from the whole corpus, and it is what makes a small
                # machine able to reach the larger rungs at all.
                rare = chunk["label"].isin(RARE_KEEP_ALL)
                chunk = pd.concat([chunk[rare],
                                   chunk[~rare].sample(frac=frac, random_state=seed)])
            frames.append(chunk)
        if not frames:
            continue
        d = pd.concat(frames, ignore_index=True); del frames
        p = cache + f".part-{os.path.basename(path)}.parquet"
        d.to_parquet(p, index=False); parts.append(p)
        print(f"[ingest] {os.path.basename(path):<58} {len(d):>10,} rows  "
              f"({time.time()-t0:.0f}s)")
        del d; gc.collect()

    print("[ingest] de-duplicating across files (streaming) ...")
    seen, kept, n_zero, n_dup = set(), [], 0, 0
    for p in parts:
        d = pd.read_parquet(p)
        behav = [c for c in d.columns if c not in LEAKY + ["label"]]
        z = (d[behav] == 0).all(axis=1)
        n_zero += int(z.sum())
        d = d.loc[~z]
        # hash the (attributes, label) tuple instead of holding every row for a
        # global drop_duplicates, which is what exhausts memory on a small box
        h = pd.util.hash_pandas_object(d[behav + ["label"]], index=False).to_numpy()
        mask = np.fromiter((x not in seen and not seen.add(x) for x in h),
                           dtype=bool, count=len(h))
        n_dup += int((~mask).sum())
        kept.append(d.loc[mask])
        del d, h, mask
        os.remove(p)
        gc.collect()
    print(f"[ingest] dropped {n_zero:,} all-zero vectors")
    print(f"[ingest] dropped {n_dup:,} exact duplicates on (attributes, label)")
    df = pd.concat(kept, ignore_index=True); del kept, seen; gc.collect()
    behav = [c for c in df.columns if c not in LEAKY + ["label"]]

    # ---- attribute selection, exactly as Section 3.4 of the paper -------------
    # 17 of the 79 numeric attributes are removed: 3 leaky (held out above and
    # re-admitted only by the ablation), 8 zero-variance, 6 bit-identical
    # duplicates of a retained column.  These are DERIVED from the data rather
    # than hard-coded, so the same rule applies at every corpus size.
    if paper_attrs:
        drop = [c for c in PAPER_DROP if c in df.columns]
        missing = [c for c in PAPER_DROP if c not in df.columns]
        df = df.drop(columns=drop)
        behav = [c for c in behav if c not in drop]
        print(f"[ingest] --paper-attrs: dropped the {len(drop)} attributes named in "
              f"Section 3.4 -> {len(behav)} behavioural attributes")
        if missing:
            print(f"[ingest]   not present in these files: {missing}")
        vc = df["label"].value_counts()
        df = df[df["label"].isin(vc[vc >= 50].index)].reset_index(drop=True)
        df.to_parquet(cache, index=False)
        print(f"[ingest] raw rows read {total_raw:,}  ->  clean corpus {len(df):,} "
              f"x {len(behav)} behavioural attributes, {df['label'].nunique()} classes")
        print(f"[ingest] cached at {cache}")
        return cache

    const = [c for c in behav if df[c].nunique(dropna=False) <= 1]
    rest = [c for c in behav if c not in const]
    dup, seen_sig = [], {}
    for c in rest:
        sig = pd.util.hash_pandas_object(df[c], index=False).sum()
        if sig in seen_sig and df[c].equals(df[seen_sig[sig]]):
            dup.append(c)
        else:
            seen_sig.setdefault(sig, c)
    drop = const + dup
    if drop:
        df = df.drop(columns=drop)
        behav = [c for c in behav if c not in drop]
    print(f"[ingest] removed {len(const)} zero-variance and {len(dup)} duplicate "
          f"attributes -> {len(behav)} behavioural attributes")
    if const: print(f"[ingest]   zero-variance: {sorted(const)}")
    if dup:   print(f"[ingest]   duplicates   : {sorted(dup)}")
    if len(behav) != 62:
        print(f"[ingest] NOTE: the paper reports 62 behavioural attributes; this "
              f"run has {len(behav)}. Check the source files before comparing "
              f"the 150,000-flow rung against the published table.")

    vc = df["label"].value_counts()
    df = df[df["label"].isin(vc[vc >= 50].index)]
    df = df.reset_index(drop=True)
    df.to_parquet(cache, index=False)
    print(f"[ingest] raw rows read {total_raw:,}  ->  clean corpus {len(df):,} "
          f"x {len(behav)} behavioural attributes, {df['label'].nunique()} classes")
    print(f"[ingest] cached at {cache}")
    return cache


# ---------------------------------------------------------------- stage 2: sample
def stratified_subsample(df, n, seed):
    """Keep the scarce classes in full and subsample the rest, as in the paper.

    A plain random draw over the common classes can reduce a small one to a
    single row, which then breaks the stratified split.  Every class is
    therefore floored at MIN_PER_CLASS.
    """
    if n is None or n >= len(df):
        return df
    rare = df["label"].isin(RARE_KEEP_ALL)
    keep = [df[rare]]
    common = df[~rare]
    budget = max(n - int(rare.sum()), 1000)
    counts = common["label"].value_counts()
    rate = min(1.0, budget / max(len(common), 1))
    for cls, cnt in counts.items():
        take = min(cnt, max(int(round(cnt * rate)), min(MIN_PER_CLASS, cnt)))
        g = common[common["label"] == cls]
        keep.append(g if take >= cnt else g.sample(n=take, random_state=seed))
    out = pd.concat(keep).reset_index(drop=True)
    vc = out["label"].value_counts()
    if (vc < 2).any():
        out = out[out["label"].isin(vc[vc >= 2].index)].reset_index(drop=True)
    return out


# ---------------------------------------------------------------- stage 3: ablate
def build_model(name, n_classes, seed, n_jobs):
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                             subsample=0.9, colsample_bytree=0.8, tree_method="hist",
                             objective="multi:softprob", num_class=n_classes,
                             random_state=seed, n_jobs=n_jobs, verbosity=0)
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=150, max_features="sqrt",
                                  class_weight="balanced_subsample",
                                  random_state=seed, n_jobs=n_jobs)


def columns_for(condition, behav):
    if condition == "A":                 return list(behav)
    if condition == "A+port/protocol":   return list(behav) + ["dst port", "protocol"]
    return list(behav) + ["dst port", "protocol", "timestamp"]


def _done_key(tag, seed, cond, model):
    return f"{tag}|{seed}|{cond}|{model}"


def load_done(out_dir):
    """Every fit already completed, from the append-only journal."""
    p = os.path.join(out_dir, "completed_fits.jsonl")
    done = {}
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue            # truncated last line after a hard kill
                done[_done_key(r["size_tag"], r["seed"], r["Condition"], r["Model"])] = r
    return done


def record_fit(out_dir, row):
    """Append one finished fit and flush, so a killed session loses nothing."""
    with open(os.path.join(out_dir, "completed_fits.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_size(df, n, seeds, out_dir, n_jobs):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 precision_recall_fscore_support)
    from sklearn.utils.class_weight import compute_sample_weight

    behav = [c for c in df.columns if c not in LEAKY + ["label"]]
    tag = "full" if n is None else f"{n}"
    done = load_done(out_dir)
    rows = [r for k, r in done.items() if k.split("|")[0] == tag]
    if rows:
        print(f"[n={tag}] resuming: {len(rows)} fit(s) already completed")

    for seed in seeds:
        set_global_seed(seed)
        sub = stratified_subsample(df, n, seed)
        y = LabelEncoder().fit_transform(sub["label"].values)
        n_classes = len(np.unique(y))
        print(f"\n[n={tag} seed={seed}] {len(sub):,} flows, {n_classes} classes")
        if seed == seeds[0]:
            vc = sub["label"].value_counts()
            print("   class balance: " + ", ".join(f"{k} {v:,}" for k, v in vc.items()))

        for cond in CONDITIONS:
            todo = [m for m in MODELS
                    if _done_key(tag, seed, cond, m) not in done]
            if not todo:
                print(f"   [skip] {cond}: already done at seed {seed}")
                continue
            cols = columns_for(cond, behav)
            X = sub[cols].to_numpy(dtype=np.float32, copy=False)
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                                  stratify=y, random_state=seed)
            del X; gc.collect()
            for mname in todo:
                t0 = time.time()
                m = build_model(mname, n_classes, seed, n_jobs)
                if mname == "XGBoost":
                    m.fit(Xtr, ytr,
                          sample_weight=None)
                else:
                    m.fit(Xtr, ytr)
                fit_s = time.time() - t0
                yp = m.predict(Xte)
                row = dict(
                    n_flows=len(sub), size_tag=tag, seed=seed, Model=mname,
                    Condition=cond, n_attributes=len(cols),
                    Accuracy=accuracy_score(yte, yp),
                    BalancedAcc=balanced_accuracy_score(yte, yp),
                    MacroF1=precision_recall_fscore_support(
                        yte, yp, average="macro", zero_division=0)[2],
                    TrainSec=round(fit_s, 1))
                record_fit(out_dir, row)
                rows.append(row)
                print(f"   {mname:<14} {cond:<17} "
                      f"bal-acc={rows[-1]['BalancedAcc']:.4f}  "
                      f"macro-F1={rows[-1]['MacroF1']:.4f}  ({fit_s:.0f}s)")
                del m, yp; gc.collect()
            del Xtr, Xte, ytr, yte; gc.collect()
        del sub; gc.collect()

    out = (pd.DataFrame(rows)
             .drop_duplicates(subset=["size_tag", "seed", "Condition", "Model"], keep="last")
             .sort_values(["seed", "Condition", "Model"]))
    p = os.path.join(out_dir, f"leakage_scale_n{tag}.csv")
    out.round(5).to_csv(p, index=False)
    print(f"[n={tag}] written -> {p}")
    return out


# ---------------------------------------------------------------- stage 4: report
def summarise(out_dir):
    files = sorted(glob.glob(os.path.join(out_dir, "leakage_scale_n*.csv")))
    if not files:
        return
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(os.path.join(out_dir, "leakage_scale_raw.csv"), index=False)

    recs = []
    for (tag, nf, model), g in d.groupby(["size_tag", "n_flows", "Model"]):
        base = g[g.Condition == "A"].set_index("seed")["BalancedAcc"]
        for cond in CONDITIONS[1:]:
            cur = g[g.Condition == cond].set_index("seed")["BalancedAcc"]
            delta = (cur - base).dropna()
            if not len(delta):
                continue
            recs.append(dict(size_tag=tag, n_flows=nf, Model=model, Condition=cond,
                             base_bal_acc=round(base.mean(), 4),
                             delta_mean=round(delta.mean(), 4),
                             delta_sd=round(delta.std(ddof=1), 4) if len(delta) > 1 else np.nan,
                             n_seeds=len(delta)))
    s = pd.DataFrame(recs).sort_values(["Model", "n_flows", "Condition"])
    p = os.path.join(out_dir, "leakage_scale_summary.csv")
    s.to_csv(p, index=False)
    print("\n" + "=" * 78)
    print(s.to_string(index=False))
    print("=" * 78)
    print(f"summary -> {p}")

    # LaTeX fragment, ready to paste
    lines = [r"\begin{tabular}{|l|r|c|c|c|}", r"\hline",
             r"Model & Flows & Condition & $\Delta$ balanced acc. & Seeds \\\hline"]
    for _, r in s.iterrows():
        sd = "" if pd.isna(r.delta_sd) else f" $\\pm$ {r.delta_sd:.3f}"
        lines.append(f"{r.Model} & {int(r.n_flows):,} & {r.Condition} & "
                     f"{r.delta_mean:+.3f}{sd} & {int(r.n_seeds)} \\\\\\hline")
    lines.append(r"\end{tabular}")
    with open(os.path.join(out_dir, "leakage_scale_table.tex"), "w") as f:
        f.write("\n".join(lines))
    print(f"latex   -> {os.path.join(out_dir,'leakage_scale_table.tex')}")


def build_ladder(spec, corpus_n, max_size):
    """Choose the sizes to run.

    Rungs larger than the corpus collapse into the single 'full' run, so the
    sweep never repeats the same experiment twice under two different names.
    """
    if spec:
        out = []
        for tok in spec.split(","):
            tok = tok.strip().lower()
            n = None if tok in ("full", "all", "none") else int(tok)
            seeds = (42, 7, 2024) if (n is not None and n <= 2_000_000) else (42,)
            out.append((n, seeds))
    else:
        out = list(LADDER)

    cap = max_size or corpus_n
    kept, seen_full = [], False
    for n, seeds in out:
        if n is None or n >= corpus_n:
            if max_size and corpus_n > max_size:
                continue                      # full corpus exceeds the cap
            if seen_full:
                continue
            seen_full = True
            kept.append((None, seeds))
        elif n <= cap:
            kept.append((n, seeds))
    if not kept:
        # the cap is below every rung: run the largest size the cap allows
        kept = [(min(cap, corpus_n), (42, 7, 2024))]
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory holding the ten daily CSVs")
    ap.add_argument("--out", default="results_scale")
    ap.add_argument("--cache", default=None, help="parquet cache path")
    ap.add_argument("--paper-attrs", action="store_true",
                    help="drop exactly the 14 attributes named in Section 3.4 instead "
                         "of re-deriving them. Use this so every rung carries the same "
                         "62 attributes as the published tables: on the full corpus a "
                         "column that is a bit-identical duplicate within the paper's "
                         "150,000-flow sample need not be one across 3 million rows.")
    ap.add_argument("--ingest-frac", type=float, default=1.0,
                    help="fraction of the COMMON classes to read from each CSV "
                         "(scarce classes are always kept in full). Use this when "
                         "memory is short: to reach a 2,000,000-flow rung you only "
                         "need about --ingest-frac 0.25, which cuts ingest memory "
                         "by four. Statistically identical to sampling afterwards.")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--models", default="XGBoost,Random Forest",
                    help="comma-separated subset of models to fit. Random Forest is "
                         "left unrestricted in depth, so both its time and its model "
                         "size grow linearly with the corpus: about 12 GB of RAM for "
                         "the model alone at the full corpus. Pass --models XGBoost "
                         "for the largest sizes on a constrained machine.")
    ap.add_argument("--max-size", type=int, default=None,
                    help="stop after this many flows (e.g. 2000000 on a small machine)")
    ap.add_argument("--ladder", default=None,
                    help="comma-separated sizes to run, e.g. 150000,1000000,full "
                         "(overrides the built-in ladder)")
    a = ap.parse_args()

    global MODELS
    MODELS = [m.strip() for m in a.models.split(",") if m.strip()]
    bad = [m for m in MODELS if m not in ("XGBoost", "Random Forest")]
    if bad:
        sys.exit(f"[config] unknown model(s): {bad}")
    print(f"[config] models: {MODELS}")

    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, "ids2018_clean_full.parquet")
    if not 0 < a.ingest_frac <= 1.0:
        sys.exit("[config] --ingest-frac must be in (0, 1]")
    if a.ingest_frac < 1.0:
        print(f"[config] ingesting {a.ingest_frac:.0%} of the common classes "
              f"(scarce classes kept in full)")
    ingest(a.data, cache, frac=a.ingest_frac, paper_attrs=a.paper_attrs)

    df = pd.read_parquet(cache)
    behav = [c for c in df.columns if c not in LEAKY + ["label"]]
    print(f"\n[corpus] {len(df):,} flows x {len(behav)} behavioural attributes, "
          f"{df['label'].nunique()} classes")

    env = dict(python=sys.version.split()[0], numpy=np.__version__,
               pandas=pd.__version__, n_flows=int(len(df)),
               n_behavioural=len(behav), classes=sorted(df["label"].unique().tolist()))
    with open(os.path.join(a.out, "environment.json"), "w") as f:
        json.dump(env, f, indent=2)

    ladder = build_ladder(a.ladder, len(df), a.max_size)
    print("[plan] sizes to run: " +
          ", ".join(("full" if n is None else f"{n:,}") + f" x{len(s)} seed(s)"
                    for n, s in ladder))
    for n, seeds in ladder:
        try:
            run_size(df, n, seeds, a.out, a.jobs)
        except MemoryError:
            print(f"\n[STOP] out of memory at n={n}. Completed sizes are on disk.")
            break
        summarise(a.out)

    summarise(a.out)


if __name__ == "__main__":
    main()
