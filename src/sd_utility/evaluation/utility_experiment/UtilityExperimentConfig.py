from dataclasses import dataclass
from typing import List


@dataclass
class UtilityExperimentConfig: 
    """
    Dataclass defining the attributes for the UtilityExperiment class. 

    This encompasses both the attributes for:
        1. GMOptimizer
        2. ClfPerformanceEvaluator

    Parameters
    ----------
    results_dir : str
        Base directory of the current experimental run. 
    
    test_size : float 
        Size of the test partition.
    
    num_splits : int 
        How many train/test splits to evaluate. 
    
    starting_seed : int 
        Reproducability seed. Decides from which seed to start. 
        Seed is increased by 1 per train/test split. 
    
    statistical_metric : List[str]
        List of statistical similarity metric which are used as generative model optimization targets. 
        Valid options: pcd, ws, js, default. 
        Where "default" means no optimization target => default generative model parameters. 
        "default" is used for comparison of approaches. 

    sd_eval_reps : int 
        Defines how many synthetic datasets are created by each generative model for the evaluation. 
        Results are averaged. 

    generative_models : List[str] 
        List of generative models which are evaluated. 
        Valid options: TVAE, CTGAN, COPULA
    
    classifiers : List[str] 
        List of classifiers of which the predictive performance is measured. 
        Valid options: lr, mlp, xgb, rfc. 
    
    n_trials : int 
        Number of trials (parameter combinations) tried during generative model optimization. 

    optuna_epochs : int 
        Controls the "epochs" parameter of generative models during optimization. 
    
    gen_search_space : dict 
        Dictionary containing all parameters considered during GAN (CTGAN, COPULA) optimization. 
    
    tvae_search_space : dict 
        Dictionary containing all parameters considered during TVAE optimization. 

    max_sd_size : int 
        Maximum synthetic data size during utility evaluation. 
        Example: max_sd_size = 3 means, we evaluate synthetic data up to a maximum 
        of three times bigger than the imputed real training data. 

    sd_steps : int 
        Controls the evaluation step size for synthetic data utility evaluation.  
        Example: If max_sd_size = 5 and sd_steps = 2,
        we evaluate synthetic data size: [1,3,5] times the size of the real imputed training data.

    """

    results_dir:str
    test_size: float
    num_splits: int 
    starting_seed: int
    statistical_metrics: List[str]
    sd_eval_reps: int
    generative_models: List[str]
    classifiers: List[str]
    n_trials: int 
    optuna_epochs: int 
    gan_search_space: dict 
    tvae_search_space: dict 
    max_sd_size: int 
    sd_steps: int
    # parallelization (defaults 1 = sequential behaviour)
    n_jobs_gen: int = 1     # GPU
    n_jobs_eval: int = 1    # CPU
    n_jobs_cv: int = -1     # CPU
    # for resuming run
    starting_split: int = 0