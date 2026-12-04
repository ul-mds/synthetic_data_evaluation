"""
NOTE: This is just supplementary for the most part.
Assessment of outcome prevalence in real and synthetic data for Phase 2 (Utility eval) partitions.

Per partition the data is reconstructed. 
    - stratified 80:20 split (starting_seed + split), remove rows according to procedure in real experiment
    - load saved big_sd pools (outcome-conditional sampling)
    - use same subsamples as ClfPerformanceEvaluator (seed BASE_SEED + 1+ rep, size ceil(len(RD train) * size))
    - apply row exclusion accordingly

Writes outcome prevalence csvs. 

python3 -m scripts.outcome_prevalence --results_dir *path*
"""
import argparse
import math
import os
import runpy

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sd_utility.shared.CONSTANTS import BASE_SEED, COLUMNS_TO_IMPUTE, TARGET
from sd_utility.shared.PATHS import DATA_PATH, EVAL_LOOP_BIG_SD

CONFIG = "configs/paper/exp3_utility_evaluation.py"
BEST_IMPUTATION = "initial_optimization/best_imputation.csv"
GEN_MODELS = ["CTGAN", "COPULA", "TVAE"]
METRICS = ["pcd", "ws", "default"]


def exclude_rows(df: pd.DataFrame, nan_threshold: int) -> pd.DataFrame:
    """Mirrors row exclusion of Imputer, i.e.:
    zeros -> missing -> keep rows <= nan_threshold missing
    """
    n_missing = df[COLUMNS_TO_IMPUTE].replace(0, np.nan).isna().sum(axis=1)
    return df[n_missing <= nan_threshold]


def prevalence(df: pd.DataFrame) -> float:
    # return prevalence (target distribution)
    return float(df[TARGET].mean())


def compute(results_dir: str) -> pd.DataFrame:
    cfg = runpy.run_path(CONFIG)
    nan_threshold = int(pd.read_csv(os.path.join(results_dir, BEST_IMPUTATION))["nan_threshold"].iloc[0])
    sizes = list(range(1, cfg["max_sd_size"] + 1, cfg["sd_steps"]))

    full = pd.read_csv(DATA_PATH)
    rows = []

    for split in range(cfg["num_splits"]):
        rd_train, rd_test = train_test_split(full, 
                                             test_size=cfg["test_size"], 
                                             random_state=cfg["starting_seed"] + split,
                                             stratify=full[TARGET])
        rd_train = exclude_rows(rd_train, nan_threshold)

        base = dict(split=split, size=1)

        rows.append(dict(base, 
                         source="RD train", 
                         gen_model="real", 
                         metric="real", 
                         n=len(rd_train),
                         prevalence=prevalence(rd_train)))
        rows.append(dict(base, 
                         source="RD test", 
                         gen_model="real", 
                         metric="real", 
                         n=len(rd_test),
                         prevalence=prevalence(rd_test)))
        
        for gen_model in GEN_MODELS:
            for metric in METRICS:
                
                pool = pd.read_csv(os.path.join(results_dir, EVAL_LOOP_BIG_SD.format(split=split, 
                                                                                     gen_model=gen_model,
                                                                                     metric=metric)))
                rows.append(dict(split=split, 
                                 size=np.nan, 
                                 source="SD pool", 
                                 gen_model=gen_model, 
                                 metric=metric,
                                 n=len(pool), 
                                 prevalence=prevalence(pool)))
                
                for size in sizes:
                    n_rows = math.ceil(len(rd_train) * size)
                    prev = []
                    for rep in range(cfg["sd_eval_reps"]):
                        # same sampling as ClfPerformanceEvaluater._sample_sd
                        sd = pool.sample(n=n_rows, random_state=BASE_SEED + 1 + rep)
                        sd = exclude_rows(sd, nan_threshold)
                        prev.append(prevalence(sd))
                    rows.append(dict(split=split, 
                                     size=size, 
                                     source="SD subsamples", 
                                     gen_model=gen_model, 
                                     metric=metric,
                                     n=cfg["sd_eval_reps"], 
                                     prevalence=np.mean(prev),
                                     prevalence_min=np.min(prev), 
                                     prevalence_max=np.max(prev)))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """
    aggregate across partitions. 
    mean, SD, min/max of partition-level prevalence.
    """

    groups = df.groupby(["source", "gen_model", "metric", "size"], dropna=False)
    summary = groups["prevalence"].agg(n_splits="count", mean="mean", sd="std", min="min", max="max")
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/paper/")
    parser.add_argument("--out_dir", default=None, help="default: {results_dir}/stats/")

    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.results_dir, "stats")
    os.makedirs(out_dir, exist_ok=True)

    df = compute(args.results_dir)
    summary = summarize(df)

    df.to_csv(os.path.join(out_dir, "prevalence_by_partition.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "prevalence_summary.csv"), index=False)

    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
