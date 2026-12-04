"""
Statistical analysis of the paper results. 

Writes {out_dir}/:
- auroc_ci.csv
- fidelity_ci.csv
- fidelity_ci_test.csv 
- variance_components.csv
- phase1_association.csv

Association experiment: 
- per configuration 
    - average metric and AUROC 
        - over splits, classifiers and SD samples
- Spearman correlation across configs
- 95% percentile bootstrap CI over configs (N_BOOT = 10k resamples, seed 0)
- report p value

Utility experiment
- per t/t split: 
    - average values over classifiers and SD reps (one value per split)
    - compute means, differences (paired differences by split) and 95% CIs
        - uses corrected resampled t test (Nadeau & Bengio)
            - SE = sqrt[ (1/J + n_test/n_train) * var ]
            - J = number of splits
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

from sd_utility.shared.PATHS import CORRELATION_RESULTS, EVAL_LOOP_RESULTS
from sd_utility.shared.utils.stats import corrected_t

GEN_MODELS = ["CTGAN", "COPULA", "TVAE"]
N_BOOT = 10_000


def load_exp3(results_dir: str) -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(results_dir, EVAL_LOOP_RESULTS.format(split="*"))))
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return df.rename(columns={"data_type": "gen_model"})


def split_means(df: pd.DataFrame, cols) -> pd.DataFrame:
    """
    one value per:
        gen_model, metric, data_size, split
        mean over classifiers and reps
    """
    return df.groupby(["gen_model", "metric", "data_size", "split"])[cols].mean()


def auroc_ci(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute AUROC per 
        generator, objective and size 
        mean with 95% CI, paired difference to TRTR 
        + (only for optimized generators) paired diff to default gen
    """
    auc = split_means(df, ["auc"])["auc"]

    # TRTR
    auc_trtr = auc.loc[("real", "real", 1)]

    rows = []
    for (gen_model, metric, size), auc_sd in auc.groupby(level=[0, 1, 2]):

        if gen_model == "real":
            continue

        # keep split as the index so we can pair values by split
        auc_sd = auc_sd.droplevel([0, 1, 2])

        # mean, ci, p-values for SD
        mean, lo, hi, _ = corrected_t(auc_sd.values)

        # paired difference
        diff_trtr = auc_sd - auc_trtr.reindex(auc_sd.index)

        # paired diff SD - TRTR
        d_trtr, d_trtr_lo, d_trtr_hi, p_trtr = corrected_t(diff_trtr.values)

        row = {
            "gen_model": gen_model, 
            "metric": metric, 
            "size": size, 
            "n_splits": len(auc_sd),
            "auc": mean, 
            "auc_lo": lo, 
            "auc_hi": hi,
            "d_trtr": d_trtr, 
            "d_trtr_lo": d_trtr_lo, 
            "d_trtr_hi": d_trtr_hi, 
            "p_trtr": p_trtr,
            "d_def": np.nan, 
            "d_def_lo": np.nan, 
            "d_def_hi": np.nan, 
            "p_def": np.nan,
        }
        if metric != "default":
            auc_default = auc.loc[(gen_model, "default", size)].reindex(auc_sd.index)
            diff_default = auc_sd - auc_default
            d_def, d_def_lo, d_def_hi, p_def = corrected_t(diff_default.values)
            row["d_def"] = d_def
            row["d_def_lo"] = d_def_lo
            row["d_def_hi"] = d_def_hi
            row["p_def"] = p_def
        rows.append(row)

    mean, lo, hi, _ = corrected_t(auc_trtr.values)

    rows.append({"gen_model": "real", 
                 "metric": "TRTR", 
                 "size": 1, 
                 "n_splits": len(auc_trtr),
                 "auc": mean, 
                 "auc_lo": lo, 
                 "auc_hi": hi})
    
    return pd.DataFrame(rows)


def fidelity_ci(df: pd.DataFrame, suffix: str = "_train", size: int = 1) -> pd.DataFrame:
    """
    compute fidelity between metric-optimized and default generators 
    """
    rows = []
    for gen_model in GEN_MODELS:
        for target in ["pcd", "ws"]:

            col = target + suffix
            values = split_means(df, [col])[col]

            default = values.loc[(gen_model, "default", size)]
            optimized = values.loc[(gen_model, target, size)].reindex(default.index)

            # mean, CI, (p-value for diff)
            default_mean, default_lo, default_hi, _ = corrected_t(default.values)
            opt_mean, opt_lo, opt_hi, _ = corrected_t(optimized.values)
            diff, diff_lo, diff_hi, p = corrected_t((optimized - default).values)

            rows.append({
                "gen_model": gen_model, 
                "target": target,
                "default": default_mean, 
                "default_lo": default_lo, 
                "default_hi": default_hi,
                "opt": opt_mean, 
                "opt_lo": opt_lo, 
                "opt_hi": opt_hi,
                "diff": diff,
                "diff_lo": diff_lo, 
                "diff_hi": diff_hi, 
                "p": p,
                "rel_change_pct": 100 * diff / default_mean,
            })

    return pd.DataFrame(rows)


def variance_components(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute variance components (variance of sd sampling vs. partitioning)
    
    within-partition vs. between partition variability (Utility experiment, synthetic conditions only)
        within-sd: standard deviation across SD subsamples (reps) within a partition. summarized over partition
        between-sd: standard deviation of partition means (= the values that enter the corrected t CIs)

    AUROC is averaged over the classifiers of a rep first.
        the rep is not logged, its reconstructed by fidelity values
        reconstruction was tested to be correct.
    """

    cols = ["auc", "pcd_train", "pcd_test", "ws_train", "ws_test"]
    sd = df[~df["gen_model"].isin(["real", "real_imp"])]

    
    # one row per SD subsample
        # average over classifiers 
    rep_key = ["gen_model", "metric", "data_size", "split", "pcd_train", "ws_train"]

    per_rep = sd.groupby(rep_key, as_index=False)[["auc", "pcd_test", "ws_test"]].mean()

    rows = []
    # one group per generator, objective and size
    groups = per_rep.groupby(["gen_model", "metric", "data_size"])
    for key, sub in groups:

        gen_model, metric, size = key

        by_split = sub.groupby("split")[cols]
        within = by_split.std(ddof=1)
        means = by_split.mean()

        for col in cols:
            rows.append({
                "gen_model": gen_model, 
                "metric": metric, 
                "size": size, 
                "variable": col,
                "n_splits": len(means), 
                "n_reps": int(by_split.size().median()),
                "within_sd_mean": within[col].mean(),
                "within_sd_min": within[col].min(),
                "within_sd_max": within[col].max(),
                "between_sd": means[col].std(ddof=1),
            })

    out = pd.DataFrame(rows)
    out["ratio_within_between"] = out["within_sd_mean"] / out["between_sd"]
    return out


def phase1_association(results_dir: str) -> pd.DataFrame:
    """
    Spearman of fidelity metric and AUROC across association configs
    """
    # find all files.
    paths = sorted(glob.glob(os.path.join(results_dir, CORRELATION_RESULTS.format(split="*"))))
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)

    # split, gen and configs are only stored in the sd path: 
    # correlation/{split}/sd/{gen_model}/{config}.csv
    parts = df["csv_path"].str.extract(r"correlation[\\/](\d+)[\\/]sd[\\/](\w+)[\\/](\d+)\.csv")
    df["split"] = parts[0]
    df["gen_model"] = parts[1]
    df["config"] = parts[2]

    rng = np.random.default_rng(0)
    rows = []

    for gen_model in sorted(df["gen_model"].unique()):

        sub = df[df["gen_model"] == gen_model]
        per_config = sub.groupby("config")[["pcd", "ws", "js", "auc"]].mean()
        n_configs = len(per_config)
        # create bootstrap index
        boot_idx = rng.integers(0, n_configs, size=(N_BOOT, n_configs))

        for metric in ["pcd", "ws", "js"]:

            x = per_config[metric].values
            y = per_config["auc"].values
            rho, p = stats.spearmanr(x, y)

            boot_rho = []
            for idx in boot_idx:
                boot_rho.append(stats.spearmanr(x[idx], y[idx])[0])
            # 95
            lo, hi = np.nanpercentile(np.array(boot_rho), [2.5, 97.5])

            rows.append({
                "gen_model": gen_model, 
                "metric": metric, 
                "n_configs": n_configs,
                "n_splits": sub["split"].nunique(),
                "spearman": rho, 
                "lo": lo, 
                "hi": hi, 
                "p": p,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/paper/")
    parser.add_argument("--out_dir", default=None, help="default: {results_dir}/stats/")
    args = parser.parse_args()
    out_dir = args.out_dir or os.path.join(args.results_dir, "stats")
    os.makedirs(out_dir, exist_ok=True)

    df = load_exp3(args.results_dir)

    tables = {
        "auroc_ci.csv": auroc_ci(df),
        "fidelity_ci.csv": fidelity_ci(df),
        "fidelity_ci_test.csv": fidelity_ci(df, suffix="_test"),
        "variance_components.csv": variance_components(df),
        "phase1_association.csv": phase1_association(args.results_dir),
    }

    # so we can construct tables
    for name, table in tables.items():
        table.to_csv(os.path.join(out_dir, name), index=False)
        print(f"\n {name}")
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
