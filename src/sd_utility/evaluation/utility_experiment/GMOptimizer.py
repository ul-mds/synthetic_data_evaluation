from itertools import product
from typing import List
import pandas as pd
import tqdm
from sd_utility.evaluation.utility_experiment.UtilityExperimentConfig import UtilityExperimentConfig
from sd_utility.generative.wrapper import optimize_gen_model_wrapper


class GMOptimizer():
    """
    This class handles the optimization of generative models. 
    Optimizes generative models to maximize the statistical similarity 
    to the real data. 
    All relevant attribuets are defined in the UtilityExperimentConfig 
    which is defined when initializing the UtilityExperiment. 
    """
    def __init__(self, cfg : UtilityExperimentConfig) -> None:
        
        self.cfg = cfg

    def _create_combination_list(self) -> List[str]:
        """
        Private method to create all combinations of 
        generative models and optimization targets. 

        Example: TVAE towards PCD, TVAE towards WS 
        and CTGAN towards PCD, CTGAN towards WS. 
        For [TVAE,CTGAN], [PCD,WS]. 
        Returns
        -------
        List[str]
            All viable combinations of self.cfg.generative_models 
            and self.cfg.statistical_metrics. 
        """
        if "default" in self.cfg.statistical_metrics:
            # remove "default, as we do not need to run optuna, we just use default params."
            self.cfg.statistical_metrics.remove("default")
            combinations = list(product(self.cfg.generative_models, self.cfg.statistical_metrics))
            # add "default" back in, as it would otherwiswe modify the constant
            self.cfg.statistical_metrics.append("default")
        else:
            combinations = list(product(self.cfg.generative_models, self.cfg.statistical_metrics))
        return combinations
    
    
    def mp_optimize_gen_models(self, train_imputed : pd.DataFrame, split : int) -> None:
        """
        Multiprocessing method to optimize generative models 
        towards statistical similarity metrics. 
        Logs optuna results.

        Parameters
        ----------
        train_imputed : pd.DataFrame 
            Dataframe to optimize the generative models on. 
            Note: dataframe should be imputed. 
        
        split : int 
            Current split count. Used for logging. 
        """

        # get all combinations we need to optimize
        combinations = self._create_combination_list()
       
        # train a model for each parameter combination

        args = [
            (
            combination[0], # gen_model
            train_imputed,
            combination[1], # stat_metric
            self.cfg.sd_eval_reps, # num_eval_reps
            self.cfg.n_trials, # n_trials
            self.cfg.optuna_epochs,
            self.cfg.gan_search_space,
            self.cfg.tvae_search_space, 
            self.cfg.results_dir,
            split )
            for combination in combinations
        ]
        # set via cfg.n_jobs_gen (each process seeds itself).
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(self.cfg.n_jobs_gen, maxtasksperchild=1) as pool:
            list(tqdm.tqdm(pool.starmap(optimize_gen_model_wrapper, args), total=len(args)))
    

