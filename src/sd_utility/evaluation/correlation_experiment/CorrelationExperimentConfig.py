from dataclasses import dataclass
from typing import List


@dataclass
class CorrelationExperimentConfig:
    """
    Confiuration class of the CorrelationExperiment class. 

    Includes all parameters controlling generative model training 
    and evaluation.

    Parameters
    ----------
    num_splits : int
        Number of cross-validation splits.
    num_sd_samples : int 
        Number of synthetic datasets to evaluate 
        for each combination.
    num_folds_cv : int 
        Number of folds to be used during classifier 
        parameter optimization using cross validation. 
    starting_seed : int
        Reproducability seed. 
        Each split increases seed by 1.
    sd_pool_multiplicator : int
        Multiplier of the synthetic data "pool" dataset, 
        which we sample smaller subsample SD from. 
        Multiplicates the size of the real imputed training data.
    gan_param_grid : dict
        Parameters search space for CTGAN and CopulaGAN. 
        All combinations possible are evaluated. 
    tvae_param_grid : dict
        Parameters search space for TVAE.
        All combinations possible are evaluated. 
    generative_models : List[str]
        Generative model names to evaluate.  
        Valid options: TVAE, CTGAN, COPULA. 
    classifiers : List[str]
        Classifier names. 
        Specifies which classifiers are trained on synthetic data 
        for predictive performance evaluation. 
        Valid options: ["lr", "mlp", "xgb", "rfc"]
    statistical_metrics : List[str]
        List of statistical similarity metrics which are computed 
        between real data and synthetic data. 
    test_size : float
        Size of the test partition. 
    results_dir : str
        Base directory, in which results will be logged. 
        Subfolders are created. 
    
    """
    num_splits: int
    num_sd_samples : int
    num_folds_cv : int
    starting_seed: int 
    sd_pool_multiplicator: int 
    gan_param_grid: dict 
    tvae_param_grid: dict
    generative_models: List[str]
    classifiers: List[str]
    statistical_metrics: List[str]
    test_size: float
    results_dir: str
    # parallelization (1 = sequential behaviour)
    n_jobs_gen: int = 1     # GPU
    n_jobs_eval: int = 1    # CPU
    n_jobs_cv: int = -1     # CPU