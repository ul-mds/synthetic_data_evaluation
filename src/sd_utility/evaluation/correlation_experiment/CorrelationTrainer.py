
from itertools import product
from typing import List
import pandas as pd
import tqdm
from sd_utility.evaluation.correlation_experiment.CorrelationExperimentConfig import CorrelationExperimentConfig
from sd_utility.generative.wrapper import train_gen_model_wrapper

class CorrelationTrainer:
    def __init__(self, cfg : CorrelationExperimentConfig) -> None:
        """
        Intiialization method of CorrelationTrainer
        
        Parameters
        ----------
        cfg : CorrelationExperimentConfig 
            Configuration class. 
            See documentation of CorrelationExperimentConfig. 
        """
        self.cfg = cfg 

    def _create_combination_list(self, gen_model : str) -> List[dict]: 
        """
        Private method to create list of dictionaries containing 
        all possible parameter combinations for a generative model. 

        Gets parameter grid based on generative model.
        Computes all possible combinations within that grid. 

        Parameters 
        ----------
        gen_model : str 
            Name of the generative model.
            Valid options: ["TVAE", "CTGAN", "COPULA"]
        
        Returns
        -------
        List[dict]
            List of dictionaries in which each dict 
            represents one hyperparameter combination. 
        """
        
        if gen_model == "TVAE": 
            param_grid = self.cfg.tvae_param_grid
        elif gen_model in ["CTGAN", "COPULA"]:
            param_grid = self.cfg.gan_param_grid
        keys = param_grid.keys()
        combinations = list(product(*param_grid.values()))
        # Convert combinations into list of dicts
        param_dicts = [dict(zip(keys, values)) for values in combinations]

        return param_dicts
    def mp_train_gen_models(self, rd_train_imp : pd.DataFrame, split : int) -> None:
        """
        Multiprocessing method to train all generative models specified in the class config.

        Trains all possible parameter combinations, (see _create_combination_list)
        which are specified in the class cfg param_grid. 
        Calls train_gen_model_wrapper, which creates and saves synthetic data. 
        Parameters
        ----------
        rd_train_imp : pd.DataFrame
            Data to train the generative models on. 
            Note: Should be imputed. 

        split : int 
            Number of current data split. Used for logging. 
        
        """
        # loop through all generative models 
        for gen_model in self.cfg.generative_models:
            # create all possible parameter combinations 
            combinations = self._create_combination_list(gen_model)
            # declare arguments for train_gen_moedl_wrapper
            args = [
                (   gen_model, # gen_model
                    params, # params
                    rd_train_imp, # train_df
                    self.cfg.sd_pool_multiplicator, # sd_size multiplicator
                    split, # split
                    i, # num_combination
                    self.cfg.results_dir # results_dir
                ) for i, params in enumerate(combinations) # for each combination, i is counter for logging. 
            ]
            # set via cfg.n_jobs_gen (each process seeds itself).
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            with ctx.Pool(self.cfg.n_jobs_gen, maxtasksperchild=1) as pool:
                # call multiprocessing. 
                list(tqdm.tqdm(pool.starmap(train_gen_model_wrapper, args), total=len(args)))