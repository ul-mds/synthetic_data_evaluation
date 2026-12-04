from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer 
from sklearn.impute import IterativeImputer, SimpleImputer
from sd_utility.shared.CONSTANTS import COLUMNS_TO_IMPUTE, IMPUTATION_NAMES, TARGET
from sd_utility.shared.utils.getter import get_best_imputation


class Imputer():
    """
    Class to handle preprocessing. Tailored towards the PIMA Indians Diabetes Dataset. 
    Is used to preprocess data, using the optimal preprocessing strategy evaluated 
    during InitialOptimization experiment. 
    """
    def __init__(self, base_dir : str) -> None:
        """
        Initialization method. 
        Note: base_dir should contain a subfolder / csv containing the optimal imputation evaluated during InitialOptimization experiment. 
        Parameters
        ----------
        base_dir : str 
            Path representing the directory of the current experimental run. 

        """
        self.base_dir = base_dir
        # error handling is within get_best_imputation
        optimal_dict = get_best_imputation(base_dir)
        self.imputation = optimal_dict["imputation"]
        self.nan_threshold = optimal_dict["nan_threshold"]

    def optimal_imputation(self, df_train : pd.DataFrame, df_test : Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Main method of the Imputer class. 
        Uses the optimal imputation and row removal based on nan_threshold
        evaluated during Inital Optimzation experiment, 
        to impute the passed dataframes. 

        Note: df_test is preprocessed using the statistics of df_train. 
        
        Parameters
        ----------
        df_train : pd.DataFrame
            Dataframe to be imputed. 

        df_test : pd.DataFrame | None 
            If passed, it is imputed using the statistics the corresponding 
            Imputer learned on df_train.
        
        Returns
        -------
        df_train_imputed : pd.DataFrame
            Preprocessed version of df_train. 
        
        df_test_imputed : pd.DataFrame
            If df_test was passed, this is a preprocessed version of df_test 
            using the Imputer, which was fitted on df_train. 
            If it was not passed, this is equivalent to df_train_imputed. 
        """
        # if df_test is none, means we only impute the train df
        # imputers are designed to impute test data according to statistics
        # of the train data. so we need both
        # create artifical df_test, copy of df_train
        if df_test is None: 
            df_test = df_train

        df_train = self._replace_0_with_nan(df_train)
        df_test = self._replace_0_with_nan(df_test)

        df_train = self._remove_nan_from_dataframe(df_train, self.nan_threshold)

        if self.imputation != "mice":
            return self._simple_impute(df_train, df_test, strategy=self.imputation)
        # "else"
        return self._impute_mice(df_train, df_test)
    
    def _postprocess_dataframe(self,df : pd.DataFrame) -> pd.DataFrame:
        """
        Private Method to postprocess after imputation. 
        Turns int columns to int columns if they contain float values. 
        Drops all rows which still contain NaN values. 
        Rounds DPF column to 3 digits according to original data. 
        Rounds BMI column to 1 digit according to original data. 
        

        Parameters 
        ----------
        df : pd.DataFrame()
            Dataframe to postprocess

        Returns
        -------
        pd.DataFrame
            Postprocessed dataframe. 
        """
        # if, whyever, the dataframe still contains nan values, we drop them
        df = df.dropna()
        # could be a parameter, but this never changes as we use this framework only for PIMA. 
        # thus not passing it as parameter improves readability, imo. 
        int_columns = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin","Age", "Outcome"]

        for column in int_columns:
            df[column] = df[column].round(0).astype(int)
        
        df["DiabetesPedigreeFunction"] = df["DiabetesPedigreeFunction"].astype(float).round(3)
        df["BMI"] = df["BMI"].astype(float).round(1)

        return df 
    
    def _simple_impute(self, train_df : pd.DataFrame, test_df : pd.DataFrame, strategy : str) -> Tuple[pd.DataFrame,pd.DataFrame]:
        """
        Private method to impute two dataframes.
        This method encompasses all imputers considered within this project, 
        which are implemented in sklearn.impute.SimpleImputer class.
        test_df is imputed using the Imputer, which was fitted on the train_df. 

        Parameters
        ----------
        train_df : pd.DataFrame 
            Dataframe to impute.

        test_df : pd.DataFrame
            Dataframe to impute, using the imputer fitted on train_df. 

        strategy : str 
            Imputation method to use. 
            Valid options. ["mice", "mean", "median", "none", "most_frequent"]

        Raises
        ------
        ValueError 
            If invalid stratgy is passed.

        Returns 
        -------
        train_df_imputed : pd.DataFrame
            Imputed version of df_train. 
        
        test_df_imputed : pd.DataFrame 
            Imputed version of df_test. 
            Imputed using the statistics learned on df_train.
        """
        if not strategy in IMPUTATION_NAMES:
            raise ValueError(f"Tried to use invalid imputation strategy {strategy}"
                             f"Valid strategies are {list(IMPUTATION_NAMES)}")
        if strategy == "none": 
            raise ValueError("Imputation Strategy is 'none'. Unexpected behaviour.")
        imputer = SimpleImputer(strategy=strategy)
        # fit on train data
        imputer.fit(train_df)
        # transform both using statistics of train data 
        train_df_imputed = pd.DataFrame(imputer.transform(train_df), columns=train_df.columns)
        test_df_imputed = pd.DataFrame(imputer.transform(test_df), columns=test_df.columns)
        # postprocess
        train_df_imputed = self._postprocess_dataframe(train_df_imputed)
        test_df_imputed = self._postprocess_dataframe(test_df_imputed)
        return train_df_imputed, test_df_imputed


    def _impute_mice(self, train_df : pd.DataFrame, test_df : pd.DataFrame) -> Tuple[pd.DataFrame,pd.DataFrame]:
        """
        Private method to impute two dataframes using MiceImputer.
        Maximal iterations 150. 
        
        Parameters
        ----------
        train_df : pd.DataFrame 
            Dataframe to impute.

        test_df : pd.DataFrame
            Dataframe to impute, using the imputer fitted on train_df. 

        Returns 
        -------
        train_df_imputed : pd.DataFrame
            Imputed version of df_train. 
        
        test_df_imputed : pd.DataFrame 
            Imputed version of df_test. 
            Imputed using the statistics learned on df_train.
        """
        mice_imputer = IterativeImputer(min_value=1, max_iter=150)
        # NO OUTCOME
        features = [c for c in train_df.columns if c != TARGET]
        # fit on train data (features only)
        mice_imputer.fit(train_df[features])
        # transform using statistics of train data, 
        # outcome passed unchanged
        train_df_imputed = train_df.reset_index(drop=True).copy()
        test_df_imputed = test_df.reset_index(drop=True).copy()
        train_df_imputed[features] = mice_imputer.transform(train_df[features])
        test_df_imputed[features] = mice_imputer.transform(test_df[features])
        # postprocess
        train_df_imputed = self._postprocess_dataframe(train_df_imputed)
        test_df_imputed = self._postprocess_dataframe(test_df_imputed)

        return train_df_imputed, test_df_imputed

    def _remove_nan_from_dataframe(self, df, max_nan_allowed):
        """
        Private method to remove all rows from a dataframe, 
        which have more NaN values than specified. 

        Paramters
        ---------
        df : pd.DataFrame
            Dataframe to remove rows from. 

        max_nan_allowed : int 
            Threshold value, specifying how many nan values are allowed
            maximally per row. 

        Returns
        -------
        pd.DataFrame
            Dataframe with rows remoevd. 
        """
        # dont alter original.
        df = df.copy()
        return df[df[COLUMNS_TO_IMPUTE].isna().sum(axis=1) <= max_nan_allowed]
    def _replace_0_with_nan(self, df : pd.DataFrame, columns : List[str] = COLUMNS_TO_IMPUTE) -> pd.DataFrame:
        """
        Private method to replace "0" values with np.nan in specified columns.
        Used, so we can impute the specified columns later. 

        Parameters 
        ----------
        df : pd.DataFrame
            Dataframe to alter. 
        
        columns : List[str]
            Columns, in which "0" values are replaced with np.nan. 
            Defaults to COLUMNS_TO_IMPUTE, which is tailored towards PIMA dataset. 

        Returns
        -------
        pd.DataFrame
            Dataframe with replaced values. 

        """
        df = df.copy()
        # loop through specified columns 
        for col in columns: 
            # for each column replace 0 values with NaN 
            df[col] = df[col].replace(0, np.nan) 

        return df

