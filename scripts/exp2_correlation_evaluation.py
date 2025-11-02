import argparse
import pandas as pd

from scripts.loader import load_python_config
from sd_utility.evaluation.correlation_experiment.CorrelationExperiment import (
    CorrelationExperiment,
    CorrelationExperimentConfig,
)
from sd_utility.shared.PATHS import DATA_PATH





def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/minimal/exp2_correlation_evaluation.py",)
    parser.add_argument("--data_path", default=DATA_PATH)
    args = parser.parse_args()

    
    config_module = load_python_config(args.config)

    cfg_dict = {
        key: getattr(config_module, key)
        for key in dir(config_module)
        if not key.startswith("__")
    }

    # Build configs
    cfg = CorrelationExperimentConfig(**cfg_dict)
   
    df = pd.read_csv(args.data_path)

    # Run experiment
    # Evaluates the correlation of 
    # 1. statistical similarity to the real data
    # and
    # 2. downstream predictive performance.
    # i.e. If we're close to the RD, is predictive performance also good?
    corr = CorrelationExperiment(df=df, cfg=cfg)
    corr.run()


if __name__ == "__main__":
    # set spawn method to avoid multiprocessing issues.
    import torch
    torch.multiprocessing.set_start_method("spawn", force=True)
    main()