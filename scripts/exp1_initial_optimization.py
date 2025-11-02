import argparse
import pandas as pd

from scripts.loader import load_python_config
from sd_utility.optimization.InitialOptimizer import InitialOptimizer, InitialOptimizerConfig
from sd_utility.optimization.ClassifierOptimizer import ClassifierOptimizerConfig
from sd_utility.shared.PATHS import DATA_PATH



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/minimal/exp1_initial_optimization.py")
    parser.add_argument("--data_path", default=DATA_PATH)    
    args = parser.parse_args()

    config_module = load_python_config(args.config)

    cfg_dict = {
        key:getattr(config_module, key)
        for key in dir(config_module)
        if not key.startswith("__")
    }

    # Build configs
    clf_opt_cfg = ClassifierOptimizerConfig(**cfg_dict["classifier_optimizer_cfg"])
    init_cfg = InitialOptimizerConfig(
        **cfg_dict["initial_optimizer_cfg"],
        clf_opt_cfg=clf_opt_cfg
    )

    df = pd.read_csv(args.data_path)

    initial_opt = InitialOptimizer(df = df, cfg=init_cfg)
    # Optimize each classifier for each combination of
    # nan_threshold and imputation strategy
    initial_opt.run_initial_optimization()
    # Evaluate most optimal
    # 1. Imputation + nan_threshold strategy.
    # 2. Parameters for each classifier.
    initial_opt.run_evaluation()

    # NOTE: You will get warnings for imputation and nan_threshold. 
    # This is expected behaviour due to the minimal configuration. 
    # It does not happen with the paper configs. 
if __name__ == "__main__":
    main()