import argparse
import pandas as pd

from scripts.loader import load_python_config
from sd_utility.evaluation.utility_experiment.UtilityExperiment import UtilityExperiment, UtilityExperimentConfig
from sd_utility.shared.PATHS import DATA_PATH





def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/minimal/exp3_utility_evaluation.py")
    parser.add_argument("--data_path", default=DATA_PATH) 
    args = parser.parse_args()

    config_module = load_python_config(args.config)

    cfg_dict = {
        key: getattr(config_module, key)
        for key in dir(config_module)
        if not key.startswith("__")
    }

    # Build configs
    cfg = UtilityExperimentConfig(**cfg_dict)

    df = pd.read_csv(args.data_path)

    # Evaluate the utility of  synthetic data for downstream predictive tasks.
    util = UtilityExperiment(df=df, cfg=cfg)
    util.run()


if __name__ == "__main__":
    # set spawn method to avoid multiprocessing issues.
    import torch
    torch.multiprocessing.set_start_method("spawn", force=True)
    main()