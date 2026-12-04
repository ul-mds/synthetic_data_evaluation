
import os
import pandas as pd

from sd_utility.evaluation.correlation_experiment.CorrelationExperimentConfig import CorrelationExperimentConfig
from sd_utility.evaluation.correlation_experiment.utils import get_all_files
from sd_utility.log.Logger import Logger
from sd_utility.optimization.ClassifierOptimizer import ClassifierOptimizerConfig, ClassifierOptimizer
from sd_utility.shared.CONSTANTS import BASE_SEED
from sd_utility.shared.utils.getter import get_best_imputation


class CorrelationOptimizer:
    def __init__(self, cfg : CorrelationExperimentConfig) -> None:
        """
        Intiialization method of CorrelationOptimzier
        
        Parameters
        ----------
        cfg : CorrelationExperimentConfig 
            Configuration class. 
            See documentation of CorrelationExperimentConfig. 
        """
        self.cfg = cfg 

    
    def optimize_clf_params(self, rd_train_imp : pd.DataFrame, split : int) -> None:
        """
        Method to optimize classifier parameters on all created synthetic datasets. 
        Classifiers to optimize are specified in cfg. 
        
        Note: ClassifierTrainer.mp_train_gen_models() must have been run before. 

        Parameters
        ----------
        rd_train_imp : pd.DataFrame
            Data to train the generative models on. 
            Note: Should be imputed. 

        split : int 
            Number of current data split. Used for logging. 
        """
        # get all "pool" synthetic datasets, 
        # which were create during ClassifierTrain.mp_train_gen_models().
        # these are big sd sets which we can subsample smaller ones from.
        # loop through all big datasets
        for sd_path in get_all_files(self.cfg.results_dir, split):
            
            # read big sd file
            sd = pd.read_csv(sd_path)
            # sample as big as rd_train_imp
            # for comparibility
            # We always use base seed here. 
            # (Controlled) randomness is done via sd creation. 
            # BASE_SEED reserved for this sample 
            # evaluation samples: BASE_SEED + 1 + rep.
            sd_sampled = sd.sample(n=len(rd_train_imp), random_state=BASE_SEED)
            # loop through all classifiers
            for clf in self.cfg.classifiers:
                # create logging paths
                params_folder = sd_path.replace("sd", "clf_params")
                logging_csv = params_folder.replace(".csv", f"_{clf}.csv")
                
                # initialize ClassifierOptimizerConfig and ClassifierOptimizer 
                cfg = ClassifierOptimizerConfig(num_folds=self.cfg.num_folds_cv, test_size=self.cfg.test_size, random_state=BASE_SEED, n_jobs=self.cfg.n_jobs_cv)
                opt = ClassifierOptimizer(df = sd_sampled, cfg=cfg)
                # imputation_dict = {"imputation": "xy", "nan_threshold": z}
                imputation_dict = get_best_imputation(base_dir=self.cfg.results_dir)
                # get optimal parameters as return value
                params = opt.optimize(clf_name = clf, 
                                      imputer_name=imputation_dict["imputation"],
                                      nan_threshold=imputation_dict["nan_threshold"],
                                      return_type="best_params"
                                      )
                # log optimal classifier parameters so we can use them later. 
                os.makedirs(os.path.dirname(logging_csv), exist_ok = True)
                logger = Logger(logging_csv = logging_csv)
                logger.log_clf_params(params=params, clf=clf)