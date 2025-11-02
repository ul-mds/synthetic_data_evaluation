import pandas as pd
import sdv
from sklearn.preprocessing import MinMaxScaler
from sd_utility.shared.CONSTANTS import TARGET
from typing import Tuple

def normalize_train_test(df_train, df_test=None) -> Tuple[pd.DataFrame,pd.DataFrame]:
    """
    Method to normalize a dataframe, optionally two, using MinMaxScaler.
    When two dataframes are provided, df_test is normalized using the 
    statistics of df_train. 

    Parameters
    ----------
    df_train : pd.DataFrame
        Dataframe to be normalized using MinMaxScaler
    
    df_test : pd.DataFrame
        Dataframe to be normalized using a MinMaxScaler, 
        which was fitted on the df_train.
    
    Returns
    -------
    df_train_c : pd.DataFrame
        Normalized version of df_train. 
    
    df_test_c : pd.DataFrame 
        Normalized version of df_test. 
        Note: if df_test is not passed, df_test_c = df_train_c. 
    """
    # so we can use it with just one df
    # Definitely not the cleanest solution. 
    if df_test is None:
        df_test = df_train
    # create a copy of the df, as normalization is in-place and thus modifies the original df otherwise
    df_train_c = df_train.copy()
    df_test_c = df_test.copy()
    # separate features and outcome => no normalization on outcome
    features_train = df_train_c.drop(columns=[TARGET])
    target_train = df_train_c[TARGET]

   
    scaler = MinMaxScaler()
    # Normalize Dataframe columnwise using MinMaxScaler, only features.
    features_train[features_train.columns] = scaler.fit_transform(features_train[features_train.columns])
   
    # attach the target column
    df_train_c = features_train 
    df_train_c[TARGET] = target_train
    
    # test df
    # separate features and outcome => no normalization on outcome
    features_test = df_test_c.drop(columns=[TARGET])
    target_test = df_test_c[TARGET]

    # Normalize Dataframe columnwise using MinMaxScaler, only features.
    features_test[features_test.columns] = scaler.transform(features_test[features_test.columns])
   
    # attach the target column
    df_test_c = features_test 
    df_test_c[TARGET] = target_test
    
    return df_train_c, df_test_c

def metadata_to_legacy_format(metadata_obj : sdv.metadata.SingleTableMetadata) -> dict:
    
    """
    Method to convert a Metadata object (SDV Library) to dictionary (legacy) format. 
    Needed for calculation of sdmetrics methods, as metadata_obj is not backwards compatible.

    Parameters
    ----------
    metadata_obj : sdv.metadata.SingleTableMetadata
        A SDV library Metadata object. 
    
    Returns
    -------
    dict 
        Input metadata object formatted in a sdmetrics compatible representation:
        {
            "columns" : dict 
            "METADATA_SPEC_VERSION" : "SINGLE_TABLE_V1" 
        }
    """
    
    metadata_dict = metadata_obj.to_dict()
    columns = metadata_dict["tables"][list(metadata_dict["tables"].keys())[0]]["columns"]

    return {
        "columns": columns,
        "METADATA_SPEC_VERSION": "SINGLE_TABLE_V1"
    }
