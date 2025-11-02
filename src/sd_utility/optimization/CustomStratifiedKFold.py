from typing import Iterator
import numpy as np 

import pandas as pd
from sklearn.model_selection import StratifiedKFold 
from sd_utility.shared.CONSTANTS import COLUMNS_TO_IMPUTE

class CustomStratifiedKFold(StratifiedKFold):
    """
    Custom implementation of the StratifiedKFold (sklearn.model_selection) class. 
    Needed, as we need to remove rows based on the nan_threshold 
    within the pipeline, during ClassifierOptimizer.optimize(). 
    This behaviours can not be achieved using the base class. 

    Parameters
    ----------
    n_splits : int 
        Number of data partitions to be created. 
    
    shuffle : bool 
        Specifies if data should be shuffled randomly. 
    
    random_state : int 
        Reproducability seed. 
    
    nan_threshold : int 
        Maximum number of values allowed to be 0, per row, before row is removed. 
        Note: anything above 3 means all rows are preserved (for pima dataset).
    """
    def __init__(self, n_splits : int, shuffle : bool, random_state : int , nan_threshold : int) -> None:
        """
        Initialize the CustomStratifiedKFold class. 
        Calls super().__init__ (sklearn.model_selection.StratifiedKFold). 

        Parameters
        ----------
        n_splits : int 
            Number of data partitions to be created. 
        
        shuffle : bool 
            Specifies if data should be shuffled randomly. 
        
        random_state : int 
            Reproducability seed. 
        
        nan_threshold : int 
            Maximum number of values allowed to be 0, per row, before row is removed. 
            Note: anything above 3 means all rows are preserved (for pima dataset).
        """
        super().__init__(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
        self.threshold = nan_threshold

    def split(self,X : pd.DataFrame,y : np.ndarray | pd.Series ,groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """
        Splits data into training and validation sets by generating indices.
        !Note!: Removes rows in training data, which exceed the nan_threshold. 

        Method extends the StratifiedKFold.split() method to remove
        rows in relevant columns, if they exceed the nan_threshold. 
        Remaining behavour is equivalent to StratifiedKFold.split(), see documentation.
        Validation data remains untouched.

        Parameters
        --------
        X : pd.DataFrame
            Data to split and remove rows from.
            Needs to contain the columns specified in COLUMNS_TO_IMPUTE. 
        
        y : array-like object
            Target variable. 

        groups : array-like object, optional
            Kept for compatibility with scikit.
            Not used within this project. 
        
        Yields
        ------
        new_train_index : np.ndarray
            Filtered indices of training samples with rows removed, based on nan_threshold.

        new_val_index : np.ndarray 
            Unchanged indices of validation samples. 
        """
        for train_index, val_index in super().split(X,y,groups):

            # calculate num of nan values in training folds
            nan_counts = X.iloc[train_index][COLUMNS_TO_IMPUTE].isna().sum(axis=1)
            # create mask for rows that are below that threshold
            mask = nan_counts <= self.threshold
            # apply mask => keeps only rows which are below that threshold
            new_train_idx = train_index[mask.to_numpy()]
            # return, don't touch validation data
            yield new_train_idx, val_index