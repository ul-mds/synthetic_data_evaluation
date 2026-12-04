from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple
from sd_utility.optimization.config import CLF_CALLABLES, VALID_CLF_NAMES, CLF_PARAM_GRIDS, IMPUTERS
from sd_utility.optimization.CustomStratifiedKFold import CustomStratifiedKFold
from sd_utility.shared.CONSTANTS import BASE_SEED, COLUMNS_TO_IMPUTE, NAN_THRESHOLDS, TARGET, TEST_SIZE
from sd_utility.shared.utils.getter import get_scale_pos_weight

@dataclass
class ClassifierOptimizerConfig:
    """
    Config class for ClassifierOptimizer. 

    Parameters
    ----------
    num_folds : int 
        Number of folds in Stratified-K-Fold. 
        Defaults to 5.
    test_size : float 
        Size of the test_data during optimization. 
        Defaults to TEST_SIZE (0.2).
    random_state : int 
        Reproducability seed. 
        Defaults to BASE_SEED (0).
    """
    
    num_folds: int = 5
    test_size: float = TEST_SIZE
    random_state: int = BASE_SEED
    n_jobs: int = -1 
    

class ClassifierOptimizer:
    """
    Optimize classifier parameters using Stratified-K-Fold and Cross-Validation. 

    This class handles the parameter optimization of a single classifier. 
    The main method is the optimize() method, which is called at various stages of the project. 
    The optimization imputes the dataset using a specified imputation strategy and
    row removal based on NaN values per row. 

    Attributes 
    ----------
    cfg : ClassifierOptimizerConfig
        The configuration dataclass. 
        Contains number of folds, size of test fold and reproducability seed. 
    df : pd.DataFrame
        Full dataframe used for training and evaluation, split internally. 


    
    """
    def __init__(self, df:pd.DataFrame, cfg: ClassifierOptimizerConfig) -> None:
        """
        Initialize the ClassifierOptimizer.

        Parameters
        ----------
        cfg : ClassifierOptimizerConfig 
            The configuration dataclass of ClassifierOptimizer.
            Contains num_folds, test_size and random_state.
        
        df : pd.DataFrame
            Full pandas dataframe used for training and evaluation. 
        """
        self.df = df
        self.cfg = cfg
        
        
    def split_data(self, seed_offset:int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split the dataframe attribute of ClassifierOptimizer into 
        X_train, X_test, y_trian, y_test using train_test_split (sklearn).
        Reproducability note: uses random_state. 

        Parameters
        ----------
        seed_offset : int 
            Value to increment the random_state attribute by. 

        Returns
        -------
        X_train : pd.DataFrame
            Non-outcome attriubtes of df attribute for the training partition. 
        
        X_test : pd.Series 
            Non-outcome attributes of df attribute for the test partition.
        
        y_train : pd.Series
            Outcome attribute of the df attribute for the training partition. 
        
        y_test : pd.Series
            Outcome atribute of the df attribute for the test partition. 
        """
        # Load dataframe attribute of class. 
        df = self.df
        
        # Replace "0" values in respective columns with nan, so we can impute within the pipeline.
        # note: is also save if optimizer is initialized with already imputed data.
        df[COLUMNS_TO_IMPUTE] = df[COLUMNS_TO_IMPUTE].replace(0, np.nan)

        # split data 
        X = df.drop(TARGET, axis=1)
        y = df[TARGET]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.cfg.test_size,
            stratify=y, 
            random_state=self.cfg.random_state+seed_offset
        )
        return X_train, X_test, y_train, y_test
    
    

    def _validate_optimize_inputs(self, clf_name: str, imputer_name:str, nan_threshold:int, seed_offset: int,return_type: str, verbose: int) -> None:
        """
        Private method to validate input parameters of .optimize().

        Parameters
        ----------
        clf_name : str 
            Name of the classifier.
            Valid options: {"lr", "mlp", "xgb", "rfc"}.

        imputer_name : str 
            Name of the imputer. 
            Valid options: {"none", "median", "mean", "most_frequent", "mice"}.
        
        nan_threshold : int 
            Maximum number of values allowed to be 0, per row, before row is removed. 
            Note: anything above 3 means all rows are preserved (for pima dataset).
        
        seed_offset : int 
            Value to increment the random_state attribute by. 
        
        return_type : str
            Specifies, what .optimize() returns. 
            Valid options: 
                "best_params" : Returns the optimal parameters. 
                "grid_search" : Returns full grid_search data.
        
        verbose : int 
            What verbose type to use. 
            Valid options: [1,2,3]
        
        Raises
        ------
        ValueError
            If any value is outside of the valid options. 
        """
        if not clf_name in VALID_CLF_NAMES:
            raise ValueError(f"Invalid clf_name '{clf_name}' in Optimizer.optimize. Valid classifiers: {list(CLF_CALLABLES)}")
        if not imputer_name in list(IMPUTERS):
            raise ValueError(f"Invalid imputer_name '{imputer_name}' in Optimizer.optimize. Valid imputer: {list(IMPUTERS)}")
        if not nan_threshold in NAN_THRESHOLDS:
            raise ValueError(f"Invalid nan_threshold {nan_threshold} in Optimizer.optimize. Valid thresholds: {list(NAN_THRESHOLDS)}")
        if not type(seed_offset) == int: 
            raise ValueError("seed_offset must be integer.")
        if not verbose in [1,2,3]:
            raise ValueError(f"Invalid verbose value '{verbose}' in Optimizer.optimize. Valid values: [1,2,3].")
        if not return_type in ["best_params", "grid_search"]:
            raise ValueError(f"Invalid return_type value '{return_type}' in Optimizer.optimize. Valid values: [best_params, grid_search].")
        
    
    def _prefix_param_grid(self, param_grid : dict)-> dict:
        """
        Private method to prefix each key in the parameter grid 
        with "clf__" so it can be used within the sklearn.Pipeline (in .optimize()).

        Parameters
        ----------
        param_grid : dict
            Dictionary (parameter_grid) to prefix.

        Returns 
        -------
            Dictionary with "clf__" prefixed keys. 

        Example
        -------
        param_grid = {"C": 0.1}
        prefixed_param_grid = {"clf__C": 0.1}

        """
        return {f"clf__{k}": v for k, v in param_grid.items()}
    
    def _unfix_param_grid(self, param_grid : dict) -> dict:
        """
        Private method to remove "clf__" prefix each key within a dixtionary.

        Parameters
        ----------
        param_grid : dict 
            Dictionary (parameter_grid) to unfix. 

        Returns
        -------
            Dictionary without prefixed keys.
        
        Example
        -------
        param_grid = {"clf__C": 0.1}
        unfixed_param_grid = {"C": 0.1}
        """
        return {k.replace("clf__", ""): v for k, v in param_grid.items()}
    
    def optimize(self,
                clf_name: str,
                imputer_name: str,
                nan_threshold: int ,
                seed_offset: int = 0,
                return_type: str = "best_params", # or "grid_search"
                verbose: int = 1,
                ) -> dict | GridSearchCV:
        """
        Method to optimzie parameters of a classifier using imputation and row removal based on nan_threshold. 
        
        Parameters 
        ----------
            clf_name : str 
            Name of the classifier.
            Valid options: {"lr", "mlp", "xgb", "rfc"}.

            imputer_name : str 
                Name of the imputer. 
                Valid options: {"none", "median", "mean", "most_frequent", "mice"}.
            
            nan_threshold : int 
                Maximum number of values allowed to be 0, per row, before row is removed. 
                Note: anything above 3 means all rows are preserved (for pima dataset).

            seed_offset : int 
                Value to increment the random_state attribute by. 

            return_type : str
                Specifies, what .optimize() returns. 
                Valid options: 
                    "best_params" : Returns the optimal parameters. 
                    "grid_search" : Returns full grid_search data.

            verbose : int 
                What verbose type to use. 
                Valid options: [1,2,3]
        
        Returns
        -------
        dict or sklearn.model_selection.GridSearchCV
            If "return_type" is "best_params", returns dictionary with optimal classifier hyperparameters.
            If "return_type" is "grid_search", returns the fitted grid_search object. 
                
        """
        # validate inputs
        self._validate_optimize_inputs(clf_name, imputer_name, nan_threshold, seed_offset, return_type, verbose=verbose)
        # map clf_name (e.g. "lr") to callable (e.g. LogisticRegression())
        clf = CLF_CALLABLES[clf_name]
        # map imputation_method (e.g. "mean") to imputer (e.g. SimpleImputer(strategy='mean'))
        imputer = IMPUTERS[imputer_name]
        # set parameter grid for optimization based on classifier name.
        param_grid = CLF_PARAM_GRIDS[clf_name]
        # create split 
        X_train, X_test, y_train, y_test = self.split_data(seed_offset=seed_offset)
        
        # If return_type is "best_params" it means we're not using this method for the initial optimization.
        # we use it for clf_hp optimization on a specific dataset. We do not need test data here. 
        # otherwise continue with train and test data. 
        if return_type == "best_params": 
            X_train = pd.concat([X_train, X_test])
            y_train = pd.concat([y_train, y_test])

        # scale_pos_weight param in xgb is dependent on the data distribution. Need to adjust according to split.
        if clf_name == "xgb":
            param_grid["scale_pos_weight"] = [float(get_scale_pos_weight(y_train))]

        # We use CustomStratifiedKFold 
        # => removes training rows with more NaN values than nan_threshold.
        # This behaviour cant be done with normal StratifiedKFold
        cv = CustomStratifiedKFold(n_splits=self.cfg.num_folds,
                                   shuffle=True, 
                                   random_state=self.cfg.random_state,
                                   nan_threshold=nan_threshold)
        # we need to prefix the param_grid as the Pipeline 
        # expects clf__ prefix for each key. 
        param_grid = self._prefix_param_grid(param_grid)
        
        # create Pipeline for GridSerachCV
        pipeline = Pipeline([
            ("imputer", imputer),
            ("scaler", MinMaxScaler()),
            ("clf", clf)
        ])
        # perform grid_search
        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring="roc_auc", # score on AUC
            n_jobs=self.cfg.n_jobs,
            verbose=verbose
        )
        # Perform Gridsearch on training samples.
        grid_search.fit(X_train, y_train)

        # return based on return_type parameter. 
        # return_type should only be "grid_search" during 
        # initial optimization. 
        if return_type == "grid_search":
            return grid_search 
        # else return best params we found. 
        return self._unfix_param_grid(grid_search.best_params_)
    
