from dataclasses import dataclass, field
import os
import sys
from typing import List
import warnings
import pandas as pd
from sd_utility.log.Logger import Logger 
from sd_utility.classification.Classifier import Classifier
from sd_utility.imputation.Imputer import Imputer
from sd_utility.optimization.ClassifierOptimizer import ClassifierOptimizer, ClassifierOptimizerConfig
from sd_utility.optimization.config import VALID_CLF_NAMES, IMPUTATION_PRIORITY, IMPUTERS
from sd_utility.shared.PATHS import BEST_CLF_PARAMS_PATH, BEST_IMPUTATION_PATH, DATA_PATH, INITIAL_OPTIMIZATION_PATH, INITIAL_OPTIMIZATION_TEST_PERFORMANCE_PATH
from sd_utility.shared.CONSTANTS import NAN_THRESHOLDS
from sd_utility.shared.utils.getter import get_best_imputation
from sd_utility.shared.utils.data_handling import normalize_train_test

@dataclass
class InitialOptimizerConfig:
    """
    Config class for the InitialOptimizer class. 

    Parameters
    ----------
    clf_opt_cfg : CLassifierOptimizerConfig
        Configuration of the internally calles ClassifierOptimizer.
        See documentation. 
        Defaults to: empty ClassifierOptimizerConfig()
    
    num_runs : int 
        Number of evaluation repititions per evaluated combination.
        Results are averaged. 
        Reproducability seed is increased incrementally. 
    
    classifiers : List[str]
        Classifier names.
        Valid options: ["lr", "mlp", "xgb", "rfc"]
    
    imputers : List[str]
        Imputation method names. 
        Valid options: ["none", "mean", "median", "most_frequent", "mice"]
    
    nan_Thresholds : List[int]
        Threshold values for row removal.
        Threshold specifies maximum numbers of nan values per row
        before row is removed. 
        Note: For pima dataset everything > 3 means preservation of all rows. 
    
    results_dir : str
        Path (str) of base output directory. 
    """
    # config for ClassifierOptimizer
    clf_opt_cfg: ClassifierOptimizerConfig = field(default_factory=ClassifierOptimizerConfig)
    # Explicit configurations for InitialOptimizer
    num_runs: int = 5
    classifiers: List[str] = field(default_factory=lambda: VALID_CLF_NAMES.copy())
    imputers: List[str] = field(default_factory= lambda: list(IMPUTERS.keys()))
    nan_thresholds: List[int] = field(default_factory=lambda: NAN_THRESHOLDS.copy())
    results_dir: str = INITIAL_OPTIMIZATION_PATH
    
    
class InitialOptimizer:
    """
    Class to perform the initial optimization of classifier parameters, imputation method and nan_treshold. 
    Coordinates the search for optimal preprocessing strategy, i.e. which combination
    of imputation strategy and nan_threshold provides the highest average classification performance. 
    Classifier parameters are optimized for each combination evaluated and only the highest 
    performing parameter combinations are included in the evaluation of optimal preprocessing strategy. 


    Paramters
    ---------
    df : pd.DataFrame
        Dataset used for training and evaluation (train/test splits internally).
    
    cfg : InitialOptimizerConfig
        Configuration class specifies classifiers, imputers, nan_tresholds, 
        evaluation repititions and output directory. 
        InitialOptimizerConfig includes ClassifierOptimizerConfig. 
        See documentation above, and ClassifierOptimzierConfig. 
    
    """

    def __init__(self, df: pd.DataFrame, cfg: InitialOptimizerConfig):
        """
        Initialization method. 
        Validates input parameters. 

        Paramters
        ---------
        df : pd.DataFrame
            Dataset used for training and evaluation (train/test splits internally).
        
        cfg : InitialOptimizerConfig
            Configuration class specifies classifiers, imputers, nan_tresholds, 
            evaluation repititions and output directory. 
            InitialOptimizerConfig includes ClassifierOptimizerConfig. 
            See documentation above, and ClassifierOptimzierConfig. 
        
        """

        self.cfg = cfg
        self.df = df
        # init ClassifierOptimizer. Pass clf_opt_cfg to it. 
        self.clf_opt = ClassifierOptimizer(self.df, self.cfg.clf_opt_cfg)

        # validate input
        self._validate_classifiers
        self._validate_imputers
        self._validate_nan_thresholds
        self._validate_results_dir
    
    # VALIDATION METHODS
    def _validate_classifiers(self):
        for clf_name in self.cfg.classifiers:
            if not clf_name in VALID_CLF_NAMES:
                raise ValueError(f"Config parameter 'classifiers' contains invalid classifier {clf_name}."
                                 f"Valid options are {list(VALID_CLF_NAMES)}")
    
    def _validate_imputers(self):
        for imputer_name in self.cfg.imputers:
            if not imputer_name in VALID_CLF_NAMES:
                raise ValueError(f"Config parameter 'imputers' contains invalid imputer {imputer_name}."
                                f"Valid options are {list(IMPUTERS.keys())}")
    def _validate_nan_thresholds(self):
        # We actually dont need to be as hard with the nan_threshold,
        # as behavour for the pima dataset for 3,4,5... is the same. 
        for nan_threshold in self.cfg.nan_thresholds:
            if not nan_threshold in NAN_THRESHOLDS:
                raise ValueError(f"Config parameter 'nan_thresholds' contains invalid nan_threshold {nan_threshold}."
                                f"Valid options are {list(NAN_THRESHOLDS)}")
    def _validate_results_dir(self):
        # makes sure results_dir ends with "/", necessary for later logging.
        if not self.cfg.results_dir.endswith("/"):
            self.cfg.results_dir = os.path.join(self.cfg.results_dir, "/")
    
    

    def _log_results(self, clf_name, imputer_name, nan_threshold, seed_offset, grid_search):
        """
        Private method to log results of run_initial_optimization(). 
        Modifies the data provided as input (from grid_search()) by removing 
        irrelevant columns (individual parameters) and creating concatenated 
        parameter column. 

        Parameters 
        ----------
        clf_name : str 
            Name of classifier used during optimization. 
        imputer_name : str
            Name of imputer used during optimization. 
        nan_threshold : int 
            Nan_treshold used during optimization. 
        seed_offset : int
            Increment of the starting reproducability seed, 
            which was used during optimization. 
        grid_search : sklearn.model_selection.GridSearchCV 
            Fitted grid search instance.
            Must contain "cv_results_" attribute. 
        """
        cv_results = pd.DataFrame(grid_search.cv_results_)
        # drop all columns that declare params
        cv_results = cv_results.drop(columns=[col for col in cv_results.columns if col.startswith('param_')])
        # write custom column "params" for easier referencing later
        cv_results["params"] = cv_results["params"].apply(self.clf_opt._unfix_param_grid)
        # create additional columns
        additional_cols = {
            "split" : seed_offset,
            "clf": clf_name,
            "imputation": imputer_name,
            "nan_threshold": nan_threshold,
        }
        cv_results = cv_results.assign(**additional_cols)
        # create save path
        save_path = os.path.join(self.cfg.results_dir, INITIAL_OPTIMIZATION_PATH) 
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        # Check if the file already exists
        file_exists = os.path.isfile(save_path)
        # Log. We append if file exists
        cv_results.to_csv(save_path, mode='a', header=not file_exists, index=False)

    def _evaluate_best_imputation(self):
        """
        Private method to evaluate the best performing (predictive performance) 
        imputation strategy and nan_threshold combination. 

        Reads logged grid search results and computes mean predictive performance across splits (roc_auc).
        Only uses the best classifier parameters for each combination. 
        Saves the combination of imputation strategy / nan_threshold which provides the highest
        average predictive performance. 
        Calls helper methods to resolve ambiguous results. Mostly relevant in minimal configuration runs. 

        Raises
        ------
        FileNotFoundError
            If computation of the parameter configurations has not been run yet. (run_initial_optimization).

        """
        # get grid search df 
        try:
            df = pd.read_csv(os.path.join(self.cfg.results_dir, INITIAL_OPTIMIZATION_PATH))
        except FileNotFoundError: 
            print("Initial optimization has not been run yet."
                  "Or evaluate_best_imputation is called with wrong results_dir."
                  "Exiting")
            sys.exit(1)
        
        # "none" imputation should never be best, as we need imputation for later gen model training
        df = df[df["imputation"]!="none"]
        warnings.warn("Best imputation method used -none- imputation"
                      "Combination is removed.")
        # only the best classifier parameters for each split/combination
        best_scores = df[df["rank_test_score"] == 1]
        # get the average performance across splits.
        avg_splits = best_scores.groupby(["imputation", "nan_threshold"]).agg({'mean_test_score':'mean'}).reset_index()
        best_combination = avg_splits[avg_splits["mean_test_score"] == avg_splits["mean_test_score"].max()]

        # save best
        save_path = os.path.join(self.cfg.results_dir, BEST_IMPUTATION_PATH)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        if len(best_combination) > 1: # we got multiple equally good imputations
            best_combination = self._resolve_ambiguous_best_imputation(best_combination)
        
        best_combination.to_csv(save_path, index=False)
    
    def _resolve_ambiguous_best_imputation(self, df : pd.DataFrame) -> pd.DataFrame:
        """
        Private method to resolve conflict of equally well performing preprocessing strategies. 

        Resolving the ambiguousity is done through manually set order. 
            1. Highest "nan_threshold" is kept to preserve as many rows as possible.
            If not resolved:
            2. Resolve by prefered order specified in IMPUTATION_PRIORITY.
        
        Parameters
        ----------
        df : pd.DataFrame
            Dataframe, containing (only) the ambiguous combinations. 
        
        Returns
        -------
        pd.DataFrame
            Single row dataframe which contains the optimal imputation through resolving strategy. 
        """
        # first try to resolve ambiuousity by keeping the largest max_nan (keep as many rows as possible)
        max_nan = df["nan_threshold"].max()
        df_nan = df[df["nan_threshold"] == max_nan]

        if len(df_nan) == 1:
            return df_nan
        # if not resolved
        # resolve by imputation (we prefer mice imputation)
        # IMPUTATION_PRIORITY = ["mice", "mean", "median", "most_frequent"]
        imp_prio = IMPUTATION_PRIORITY
        for imp in imp_prio: 
            df_imp = df_nan[df_nan["imputation"] == imp] 
            if len(df_imp) == 1: 
                # if its not empty, the imputation method was found, return
                return df_imp 
    
    def _evaluate_best_params(self):
        """
        Private method to evaluate and store
        the best performing classifier parameters for each classifier. 
        Note: best imputation strategy needs to be evaluated first. 

        Filters the grid search results by best imputation/nan_threshold combination. 
        Computes average predictive performance (roc_auc) per parameter configuration,
        averaged across splits. 
        Best combination is saved. 
        
        """
        # combination is a dict ({imputation = str, nan_threshold = int})
        combination = get_best_imputation(self.cfg.results_dir)
        # we want to get the best possible params for each clf for the best imputation/nan combination
        # filter initial optimization results for only the best imputation and nan_threshold
        df = pd.read_csv (os.path.join(self.cfg.results_dir,INITIAL_OPTIMIZATION_PATH))
        df = df[df["imputation"] == combination["imputation"]]
        df = df[df["nan_threshold"] == combination["nan_threshold"]]
        # get average performance across all splits for each hp combination
        param_performance = df.groupby(["params", "clf"]).agg({"mean_test_score":"mean"}).reset_index()
        
        # create save path for easier referencing
        save_path = os.path.join(self.cfg.results_dir, BEST_CLF_PARAMS_PATH)
        # for each classifier get the best params
        os.makedirs(os.path.dirname(save_path),exist_ok=True)
        # loop through all clf
        for clf in self.cfg.classifiers:
            # filter df by clf
            clf_df = param_performance[param_performance["clf"] == clf]
            # get params which yield highest avg performance
            best_params = clf_df[clf_df["mean_test_score"] == clf_df["mean_test_score"].max()]
            # if we get multiple params with equal performance, resolve ambiguousity
            if len(best_params) > 1:
                best_params = self._resolve_ambiguous_best_params(best_params)
            # check if file already exists
            file_exists = os.path.isfile(save_path)
            # save, appending if file exists
            best_params.to_csv(save_path, mode="a", header=not file_exists, index=False)
    def _resolve_ambiguous_best_params(self, df):
        """
        Private method to resolve conflict of equally well performing classifier parameters. 
        Currently a placeholder method which just returns the first logged method. 
        This is never called in the paper run, as ties are very unlikely in complex scenarios.
        But for the minimal config run we added this. 
        """
        # Basically just a placeholder, in case we want to add more complex logic
        # just choose the first one, we can not/dont want to make a strict order of params here
        warnings.warn("Resolving ambiguous optimal clf hyperparameters during optimization.")
        return df.head(1)
    
    def _evaluate_test_performance(self):
        """
        Evaluate the performance of the optimal configuration 
        on the test partitions. 

        Loads the best preprocessing strategy and classifier parameters 
        and evaluated the predictive performance on the test partitions
        across splits.
        Results are logged to a csv. 

        
        """
        imputer = Imputer(self.cfg.results_dir)
        for seed_offset in range(self.cfg.num_runs):
            # use classifier optimizer to create train test split
            # run is the seed offset, so we get the same data as in run_initial_optimization (the evaluation part)
            X_train, X_test, y_train, y_test = self.clf_opt.split_data(seed_offset=seed_offset)
            # concat features and targets so we can use normalize method
            train_concat = pd.concat([X_train, y_train], axis=1)
            test_concat = pd.concat([X_test, y_test], axis=1)

            # impute and normalize test set using the statistics learned from the train splits
            train_imputed, test_imputed = imputer.optimal_imputation(train_concat, test_concat)
            # normalize test set using the statistics learned from the train splits
            train_normalized, test_normalized = normalize_train_test(df_train = train_imputed, df_test = test_imputed)

            logger = Logger(logging_csv=os.path.join(self.cfg.results_dir,INITIAL_OPTIMIZATION_TEST_PERFORMANCE_PATH))
            for clf_name in self.cfg.classifiers:
                clf = Classifier(base_dir = self.cfg.results_dir, clf_name=clf_name)
                metrics = clf.train_test_clf(train_df = train_normalized, test_df=test_normalized)
                logger.log_init_opt_test_performance(clf=clf_name,
                                                     split=seed_offset,
                                                     acc=metrics["acc"],
                                                     auc=metrics["auc"],
                                                     sens=metrics["sens"],
                                                     spec=metrics["spec"],
                                                     prec=metrics["prec"])
    def run_initial_optimization(self):
        """
        Method to perform full grid search across all classifiers, imputers and thresholds 
        specified in the cfg of the class. 

        Uses ClassifierOptimizer class to evaluate each configuration and logs 
        all results. 
        
        Note: This method is called in the beginning of the framework, 
        to provide the results which enable us to evaluate
        the preprocessing strategy and classifier parameters,
        which yield the highest predictive performance on the dataset. 

        """
        for run in range(self.cfg.num_runs):
                for clf_name in self.cfg.classifiers: 
                    for imputer_name in self.cfg.imputers:
                        for nan_threshold in self.cfg.nan_thresholds:
                            grid_search_results = self.clf_opt.optimize(clf_name=clf_name,
                                                  imputer_name=imputer_name,
                                                  nan_threshold=nan_threshold,
                                                  seed_offset=run, # increment per run, so we dont use the same dataset twice.
                                                  return_type="grid_search",
                                                  
                                                  )
                            self._log_results(clf_name=clf_name,
                                              imputer_name=imputer_name,
                                              nan_threshold=nan_threshold,
                                              seed_offset=run,
                                              grid_search=grid_search_results)
    def run_evaluation(self):
        """
        Method to evaluate the results of run_initial_optimization. 
        Evaluates 
            1. imputation strategy + nan_threshold combination providing the highest predictive performance
            2. Classification parameters providing the highest predictive performance
            3. Performance of the optimal classifiers on the test partitions. 
        """
        self._evaluate_best_imputation()
        self._evaluate_best_params()
        self._evaluate_test_performance()
