
import pandas as pd
from sd_utility.evaluation.BaseExperiment import BaseExperiment
from sd_utility.evaluation.utility_experiment.ClfPerformanceEvaluater import ClfPerformanceEvaluater
from sd_utility.evaluation.utility_experiment.GMOptimizer import GMOptimizer
from sd_utility.evaluation.utility_experiment.UtilityExperimentConfig import UtilityExperimentConfig


class UtilityExperiment(BaseExperiment):
    """
    Orchestration class for the Utility Evaluation. 
    Calls GMOptimizer to optimize generative models and
    ClfPerformanceEvaluater to evaluate the utility of synthetic data. 
    This encompasses both the evaluation of |SD| = |RD| as well as 
    increased synthetic data sizes. 
    """
    def __init__(self, df : pd.DataFrame, cfg: UtilityExperimentConfig) -> None:
        """
        Initialization method.

        Calls initialization method of BaseExperiment class. 

        Parameters
        ----------
        df : pd.DataFrame 
            Full dataframe. Will be used to create train/test splits. 
            For us, its the unaltered PIMA Indians Diabets dataset.

        cfg : UtilityExperimentConfig
            Config containing all parameters needed during the utility evaluation experiment. 
            See UtilityExperimentConfig for details.
        """
        self.cfg = cfg 
        super().__init__(base_dir = self.cfg.results_dir, df = df, split=0, seed=0, test_size=self.cfg.test_size)
        
        # initialize optimizer class and utility evaluation class
        self.gmo = GMOptimizer(cfg=cfg)
        self.evaluater = ClfPerformanceEvaluater(cfg=cfg)
    def run(self) -> None:
        """
        Main method that runs the utility evaluation. 
        
        Roughly outlined:
            1. Optimize generative models on the current train/test split. (GMOOptimizer)
            2. Create synthetic data (GMOOptimizer)
            3. Evaluate utility of synthetic data. (CLFPerformanceEvaluater)
            4. Repeat num_splits times. (CLFPerformanceEvaluater)
        """
        # save multiprocessing.
        import torch
        torch.multiprocessing.set_start_method("spawn", force=True)
        
        seed = self.cfg.starting_seed
        for split in range(self.cfg.starting_split, self.cfg.num_splits):
            self.set_seed(seed=seed + split) # we use split (0,1,2,3..) as seed offset.
            self.set_split(split=split)

            
            self.gmo.mp_optimize_gen_models(train_imputed=self.rd_train_imp,
                                            split=split)
            
            self.evaluater.run(rd_train_imp = self.rd_train_imp,
                               rd_train = self.rd_train,
                               rd_test_imp = self.rd_test_imp, 
                               rd_test = self.rd_test, 
                               split = split
                               )
            