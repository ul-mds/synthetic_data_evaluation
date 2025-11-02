import os
import numpy as np
import pandas as pd

from sd_utility.shared.PATHS import BEST_IMPUTATION_PATH


def get_scale_pos_weight(y : pd.Series) -> float:
    """
    Calculate the scale_pos_weight for XGB classifier
    which is responsible to balance out class imbalances.
    See XGB documentation (https://xgboost.readthedocs.io/en/stable/parameter.html).
    Note: As it's tailored towards the PIMA dataset, only works for binary class labels.

    Parameters
    ----------
    y : pd.Series
        Vector containing binary outcome class labels.
    
    Returns: 
    float 
        Value representing eeescale_pos_weight parameter. 
    """
    # see xgb documentation, this is how its calculated.
    return np.sum(y==0) / np.sum(y==1)


def get_best_imputation(base_dir : str) -> dict:
    """
    Getter method to return the best 
        1. imputation method
        2. nan_threshold 
    evaluated during initial optimization experiment. 
    That means the combination of imp/nan which 
    yielded highest predictive performance on average. 

    Parameters
    ----------
    base_dir : str 
        Path to the base directory of the experimental run. 

    Raises
    ------
    FileNotFoundError
        If the best imputation was not yet evaluated. 
        That means we have not ran the initial optimization yet. 

    Returns
    -------
    dict
        Dictionary containing the combination of imputation method and nan_threshold,
        which provides the highest predictive performance on average. 
    """
    try:
        df = pd.read_csv(os.path.join(base_dir, BEST_IMPUTATION_PATH))
    except:
        raise FileNotFoundError(f"Couldn't find {os.path.join(base_dir, BEST_IMPUTATION_PATH)}"
                                "Evaluation of best imputation method probably did not run yet in the respective results directory")
    # only contains one row.
    row = df.iloc[0]
    return {
        "imputation": row["imputation"],
        "nan_threshold": row["nan_threshold"]
    }

