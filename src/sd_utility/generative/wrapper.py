import os
import pandas as pd
from sd_utility.generative.SDVOptimizer import SDVOptimizer
from sd_utility.shared.PATHS import CORRELATION_SD, EVAL_LOOP_BIG_SD, EVAL_LOOP_SYNTHESIZER, OPTUNA_PATH
from sdv.single_table import CTGANSynthesizer, CopulaGANSynthesizer, TVAESynthesizer
"""
This file implements wrapper method to enable save multiprocessing through local imports.
"""
def train_gen_model_wrapper(gen_model : str, 
                            params : dict, 
                            train_df : pd.DataFrame, 
                            sd_pool_multiplicator : int, 
                            split : int, 
                            num_combination : int,
                            results_dir : str) -> None:
    """
    This wrapper is called during the Correlation Evaluation experiment. 
    It trains a generative model and creates and saves big (pool) synthetic data. 

    Parameters
    ----------
    gen_model : str 
        Synthesizer type of generative model.
        Valid options : TVAE, CTGAN, COPULA 
    
    params : dict 
        Parameters of the generative model. 

    train_df : pd.DataFrame
        Dataframe the generative model is supposed to be trained on. 

    sd_pool_multiplicator : int 
        Defines how many times the generated synthetic data should be bigger than 
        the real training data. 
    
    split : int 
        Current split. Used for logging. 

    num_combination : int 
        Number of current parameter configuration. Used for logging. 

    results_dir : str 
        Base directory to log the results under. 
        Will be appended by CORRELATION_SD.
    """
    from .SDVModel import SDVModel
    
    synthesizer = SDVModel(synthesizer_type=gen_model, training_df=train_df, params=params)
    
    synthesizer.fit()

    save_path = os.path.join(results_dir, CORRELATION_SD.format(split=split, gen_model=gen_model,
                                                                num_combination=num_combination))
    synthesizer.generate_conditional_csv(num_rows=len(train_df)*sd_pool_multiplicator,
                            target_distribution_df=train_df,
                                save_path=save_path)
    
def optimize_gen_model_wrapper(gen_model : str, 
                               train_df : pd.DataFrame, 
                               stat_metric : str, 
                               sd_eval_reps : int, 
                               n_trials : int,
                               optuna_epochs : int, 
                               gan_search_space : dict | None, 
                               tvae_search_space : dict | None,
                               results_dir : str, 
                               split : int):
        """
        This wrapper is used during GMOptimizer.np_optimize_gen_models().
        Safely calls the optuna functionality of SDVOptimizer. 

        Parameters
        ----------
        gen_model : str 
            Synthesizer type of generative model.
            Valid options : TVAE, CTGAN, COPULA 

        train_df : pd.DataFrame 
            Dataframe to optimize the generative model on. 

        stat_metric : str 
            Statistical similarity metric to rate trials on.  

        sd_eval_reps : int 
            Number of synthetic datasets to sample and evaluate per trial. 
            Scores are averaged. 

        n_trials : int 
            Number of trials (parameter combination) to evaluate. 

        optuna_epochs : int 
            How many epochs each parameter combination is trained. 
        
        gan_search_space : dict | None
            Parameter search space for the GAN Synthesizers.
            Defaults to None. 

        tvae_search_space : dict | None 
            Paramter search space for the TVAE Synthesizer.
            Defaults to None. 

        results_dir : str 
            Base directory of current experimental run. 
            Note: This path must contain a subdirectory/csv containing 
            the optimal imputation procedure.
        
        split : int
            Current split. Used for logging.
        """
        from sd_utility.generative.SDVModel import SDVModel
       
        synthesizer = SDVModel(gen_model, train_df)
        if gen_model == "TVAE":
            n_trials *= 3
        logging_csv = os.path.join(results_dir, OPTUNA_PATH.format(split=split, gen_model=gen_model, metric=stat_metric))
        optuna_optimizer = SDVOptimizer(sdv_model=synthesizer,
                                 optuna_epochs = optuna_epochs,
                                 sd_eval_reps=sd_eval_reps,
                                 stat_metric = stat_metric,
                                 gan_search_space=gan_search_space,
                                 tvae_search_space=tvae_search_space,
                                 logging_csv=logging_csv,
                                 base_dir = results_dir)
        
        
        optuna_optimizer.optimize(n_trials=n_trials)
       
        

def train_optimal_gen_model_wrapper(training_df : pd.DataFrame, 
                                    gen_model : str, 
                                    metric : str, 
                                    split : int, 
                                    params : dict, 
                                    results_dir : str) -> CTGANSynthesizer | CopulaGANSynthesizer | TVAESynthesizer:
        """
        This wrapper is used during Utility Evaluation, in 
        ClfPerformanceEvaluater.mp_train_optimal_gen_models().
        Train, saves and returns a generative model using given parameters, 
        as well as generating synthetic data.

        Parameters
        ----------

        training_df : pd.DataFrame 
            Dataframe to train the generative model on. 

        gen_model : str 
            Synthesizer type of generative model.
            Valid options : TVAE, CTGAN, COPULA     

        metric : str 
            Metric the parameters were optimized on. 
        
        split : int
            Current split. Used for logging.

        params : dict 
            Parameters to train the generative model on. 
            The parameters were acquired during optimization 
            using optuna. Thus these are optimized params.

        results_dir : str 
            Base directory of current experimental run. 
            Note: This path must contain a subdirectory/csv containing 
            the optimal imputation procedure.
        

        Returns
        -------
        CTGANSynthesizer | CopulaGANSynthesizer | TVAESynthesizer
            Fitted synthetizer.
            
        """
        from .SDVModel import SDVModel
       
        #get best gen model params
        
        synthesizer = SDVModel(synthesizer_type=gen_model, training_df=training_df, params=params)
        
        synthesizer.fit()
        save_path = os.path.join(results_dir, EVAL_LOOP_SYNTHESIZER.format(split=split, gen_model=gen_model, metric=metric))
        synthesizer.save_synthesizer(save_path=save_path)
        # save big csv so we can later sample from it 
        synthesizer.generate_conditional_csv(num_rows=len(training_df)*100, target_distribution_df=training_df,
                                save_path=os.path.join(results_dir, EVAL_LOOP_BIG_SD.format(gen_model=gen_model, metric=metric, split=split)))
        return synthesizer
        