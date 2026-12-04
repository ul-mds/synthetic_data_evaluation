
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from scipy.spatial import distance
from sdv.metadata import Metadata
from sdv.evaluation.single_table import evaluate_quality
from sdmetrics.single_column import RangeCoverage
from sdmetrics.single_column import StatisticSimilarity
from sdmetrics.single_column import TVComplement
from sdmetrics.single_column import KSComplement
from sdmetrics.single_table import DCROverfittingProtection
from sdmetrics.single_table import DCRBaselineProtection
from sd_utility.shared.PATHS import METADATA
from sdmetrics.single_table import DisclosureProtection
from sd_utility.shared.utils.data_handling import metadata_to_legacy_format




def calculate_pairwise_correlation_difference(real : pd.DataFrame, synthetic : pd.DataFrame, ord : str = "fro") -> float:
    """
    Calculate the difference in pairwise correlation matrices between real and synthetic data.
    
    Parameters
    ----------
    real : pd.DataFrame
        Real dataframe.
    
    synthetic : pd.DataFrame 
        Synthetic dataframe

    ord : str 
        Norm order.
        Defaults to "fro" = Frobenius norm, which is the most used norm for PCD calculation. 

    Returns 
    -------
    float 
        "PCD" = Norm ("ord" parameter) of the correlation matrices (real, synthetic). 
        Returns 100, if any of the correlation matrices contains missing values.    
    """

    # get correlation values 
    real_corr = real.corr().values
    synthetic_corr = synthetic.corr().values
    
    # in rare occurences, some correlations might be empty when the chosen 
    # generative model parameters are really bad (e.g. during optimization). 
    # we still need a return value, arbitrarily chose 100. 
    # I know this is not really high quality error handling, but it works for our case.
    if np.isnan(real_corr).any() or np.isnan(synthetic_corr).any():
        warnings.warn("Empty correlations found during PCD calculation. Returning 100.")
        return 100

    # caluclate PCD. 
    correlation_difference = np.linalg.norm(real_corr - synthetic_corr, ord)
    return correlation_difference


def calculate_wasserstein_distance(df_1 : pd.DataFrame, df_2 : pd.DataFrame) -> float:
    """
    Compute Wasserstein distance between two datasets. 
    Note: It does not matter which of the input params is synthetic/real. 

    Parameters 
    ----------
    df_1 : pd.DataFrame
        First dataframe.

    df_2 : pd.DataFrame
        Second dataframe. 
    
    Returns 
    -------
    float
        Wasserstein distance of the dataframes. 
        Mean of columnwise Wasserstein distance.
    """
    ws_distances = []

    for column in df_1.columns: 
        dist = wasserstein_distance(df_1[column], df_2[column])
        ws_distances.append(dist)
    
    return np.mean(ws_distances)

def calculate_jensenshannon(df_1 : pd.DataFrame ,df_2 : pd.DataFrame, bins : int = 20) -> float:
    """
    Compute jensen-shannon divergence between two datasets.
    Note: It does not matter which of the input params is synthetic/real.

    For each column: 
        estimate marginal distributions of both dataframes as histograms with shared bins
            (equal-width over joint value range)
        JS divergence (base-2) computed per column
        -> averaged across column

    Parameters
    ----------
    df_1 : pd.DataFrame
        First dataframe.

    df_2 : pd.DataFrame
        Second dataframe.

    bins : int
        Number of bins per col.
        Defaults to 20.

    Returns
    -------
    float
        Mean Jensen-Shannon Divergence between the two dataframes.
    """
    js_divergences = []
    for column in df_1.columns:

        values_1 = df_1[column].to_numpy(dtype=float)
        values_2 = df_2[column].to_numpy(dtype=float)

        # shared bins over the joint range
        value_range = (min(values_1.min(), values_2.min()), max(values_1.max(), values_2.max()))
        hist_1, _ = np.histogram(values_1, bins=bins, range=value_range)
        hist_2, _ = np.histogram(values_2, bins=bins, range=value_range)

        # scipy normalizes histograms to probabilities 
        # returns the JS distance (sqrt of divergence)
        js_distance = distance.jensenshannon(hist_1, hist_2, base=2)
        js_divergences.append(js_distance ** 2)
    return float(np.mean(js_divergences))

def compute_stat_metric(sd : pd.DataFrame, rd : pd.DataFrame, metric_name : str) -> float:
    """
    Wrapper method for convenient call of statistical metric methods. 

    Parameters 
    ----------
    sd : pd.DataFrame
        Synthetic dataframe
    
    rd : pd.DataFrame
        Real dataframe 
    
    metric_name : str 
        Name of statistical metric to compute.
        Valid options : ["pcd", "ws", "js"].

    Raises 
    ------
    ValueError
        If metric_name is not within the valid options. 

    Returns: 
    float 
        Statistical similarity score between real and synthetic dataframes. 
    """
    if not metric_name in ["pcd", "ws", "js"]:
        raise ValueError("Invalid statistical metric name. Valid options: pcd, ws, js.")
    # need to wrap in lambda, so the dictionary is lazy and not all methods are called upon compute_stat_metric() call
    STATISTICAL_METRIC_METHOD = {
    "pcd": lambda: calculate_pairwise_correlation_difference(rd, sd),
    "ws": lambda: calculate_wasserstein_distance(rd,sd),
    "js": lambda: calculate_jensenshannon(rd,sd)
}
    score = STATISTICAL_METRIC_METHOD[metric_name]()
    return score

# FROM HERE ON SD QUALITY METRICS
# NOTE: This is heavily based on the sdmetric library. 
# https://docs.sdv.dev/sdmetrics/metrics/

def compute_sdv_data_quality(rd : pd.DataFrame,sd : pd.DataFrame) -> float:
    """
    Compute an overall quality score for synthetic data, provided through the sdmetrics library. 

    Parameters
    ----------
    rd : pd.DataFrame 
        Real Dataframe
    
    sd : pd.DataFrame
        Synthetic DataFrame

    Returns
    -------
    float 
        SDV quality score in intervall [0,1].
    """
    # load metadata. It does not change with different data partitions so we can use a constant json
    metadata = Metadata.load_from_json(filepath=METADATA)
    report = evaluate_quality(real_data=rd, synthetic_data=sd, metadata=metadata, verbose=False)
    return report.get_score()


def compute_avg_range_coverage(sd : pd.DataFrame,rd : pd.DataFrame) -> float:
    """
    Compute  average range coverage score for synthetic data. 
    Based on sdmetrics.RangeCoverage.compute. 

    Note: ignores outcome column. 
    Parameters
    ----------
    sd : pd.DataFrame
        Synthetic DataFrame.

    rd : pd.DataFrame 
        Real Dataframe.

    Returns
    -------
    float 
        Range coverage score in intervall [0,1].
    """
    # https://docs.sdv.dev/sdmetrics/metrics/quality-metrics/rangecoverage
    scores = []
    for column in sd.columns:
        if column != "Outcome": # Outcome is definitly the same, as we sample based on rd
            score=RangeCoverage.compute(
            real_data=rd[column],
            synthetic_data=sd[column]
            )
            scores.append(score)
    # average
    return (sum(scores)/len(scores))

def compute_statistical_similarity(sd : pd.DataFrame, rd : pd.DataFrame, statistic : str) -> float:
    """
    Compute average basic statistics of synthetic data compared to real data. 
    Based on sdmetrics.StatisticalSimilarity.compute() 

    Note: ignores outcome column. 
    Parameters
    ----------
    sd : pd.DataFrame
        Synthetic DataFrame.

    rd : pd.DataFrame 
        Real Dataframe.
    
    statistic : str 
        Statistic to compute. 
        Valid options : mean, median, std

    Returns
    -------
    float 
        Statistic score in intervall [0,1].
    """
    scores = []
    for column in sd.columns:
        if column != "Outcome": # Outcome is definitly the same, as we sample based on rd

            score =StatisticSimilarity.compute(
                real_data=rd[column],
                synthetic_data=sd[column],
                statistic=statistic
            )
            scores.append(score)
    return (sum(scores)/len(scores))

def compute_tvcomplement(sd : pd.DataFrame,rd : pd.DataFrame) -> float:
    """
    Compute average tvcomplement score for synthetic data. 
    Based on sdmetrics.TVComplement.compute()

    Note: Only considers discrete/categorical columns. 

    Parameters
    ----------
    sd : pd.DataFrame
        Synthetic DataFrame.

    rd : pd.DataFrame 
        Real Dataframe.

    Returns
    -------
    float 
        TVComplement score in intervall [0,1].
    """
    scores = []
    for column in sd.columns:
        if column == "Pregnancies": # tv complement is only for discrete/categorical

            score =TVComplement.compute(
                real_data=rd[column],
                synthetic_data=sd[column],
                
            )
            scores.append(score)
    return (sum(scores)/len(scores))

def compute_kscomplement(sd : pd.DataFrame,rd : pd.DataFrame) -> float:
    """
    Compute average kscomplement score for synthetic data. 
    Based on sdmetrics.KSComplement.compute()

    Note: Only considers discrete/categorical columns. 
    Ignores Outcome columns. 
    

    Parameters
    ----------
    sd : pd.DataFrame
        Synthetic DataFrame.

    rd : pd.DataFrame 
        Real Dataframe.

    Returns
    -------
    float 
        KSComplement score in intervall [0,1].
    """
    scores = []
    for column in sd.columns:
        if column != "Outcome" and column != "Pregnancies": # Outcome is definitly the same, as we sample based on rd

            score = KSComplement.compute(
                real_data=rd[column],
                synthetic_data=sd[column],
                
            )
            scores.append(score)
    return (sum(scores)/len(scores))

def compute_priv_dcr(sd : pd.DataFrame,rd : pd.DataFrame) -> float:
    """
    Compute DCR baseline protection score for synthetic data compared to real data.
    Based on sdmetrics.DCRBaselineProtection.compute_breakdown()

    Parameters
    ----------
    sd : pd.DataFrame
        Synthetic DataFrame.

    rd : pd.DataFrame 
        Real Dataframe.

    Returns
    -------
    float 
        DCR baseline protection score in intervall [0,1].
    """
    # requires metadata in legacy format.
    metadata_obj = Metadata.load_from_json(filepath=METADATA)
    metadata = metadata_to_legacy_format(metadata_obj)
    
    score = DCRBaselineProtection.compute_breakdown(
        real_data=rd,
        synthetic_data=sd,
        metadata=metadata  
    )
    return score["score"] 

def compute_priv_dcr_overfitting(sd : pd.DataFrame, rd : pd.DataFrame, test : pd.DataFrame) -> float:
    """
    Compute DCR overfitting score for synthetic data compared to real data.
    Based on sdmetrics.DCROverfittingProtection.compute_breakdown()

    Parameters
    ----------
    sd : pd.DataFrame
        Synthetic DataFrame.

    rd : pd.DataFrame 
        Real Dataframe.

    test : pd.DataFrame
        Test partition of the real data. 
        See documentation of DCROverFittingProtection. 
        https://docs.sdv.dev/sdmetrics/data-metrics/privacy/dcroverfittingprotection

    Returns
    -------
    float 
        DCR overfitting score in intervall [0,1].
    """
    # requires metadata in legacy format.
    metadata_obj = Metadata.load_from_json(filepath=METADATA)
    metadata = metadata_to_legacy_format(metadata_obj)

    score = DCROverfittingProtection.compute_breakdown(
            real_training_data=rd,
            synthetic_data=sd,
            real_validation_data=test,
            metadata=metadata
    )
    return score["score"] 

def compute_priv_disclosure(sd : pd.DataFrame, rd : pd.DataFrame) -> float:
    """
    Compute privacy disclosure score for synthetic data compared to real data.
    Based on sdmetrics.DisclosureProtection.compute()

    Parameters
    ----------
    sd : pd.DataFrame
        Synthetic DataFrame.

    rd : pd.DataFrame 
        Real Dataframe.

    Returns
    -------
    float 
        Privacy disclosure score in intervall [0,1].
    """
    score = DisclosureProtection.compute(
        real_data=rd,
        synthetic_data=sd,
        known_column_names=['Age', 'BMI'],
        sensitive_column_names=['Outcome']
    )
    return score


def compute_outlier_coverage(sd : pd.DataFrame, rd : pd.DataFrame, exclude_cols=["Outcome"]) -> float:
    """
    Compute average outlier coverage score for synthetic data compared to real data.

    Parameters
    ----------
    sd : pd.DataFrame
        Synthetic DataFrame.

    rd : pd.DataFrame 
        Real Dataframe.
    
    exclude_cols : List[str]
        Columns whcih should not be considered during evaluation. 
        Defaults to: ["Outcome"]

    
    Returns
    -------
    float || np.nan
        Outlier coverage score. 
    """
    scores = []
    # loop through all columns in rd (besides exluded columns)
    for col in rd.columns:
        if col in exclude_cols:
            continue
        # check if col is numeric
        if not np.issubdtype(rd[col].dtype, np.number):
            continue  # skip non-numeric columns

        
        score = column_outlier_coverage(sd[col], rd[col])
        if not np.isnan(score):
            scores.append(score)
        
    if not scores:
        return np.nan  # no valid scores
    # return average score. 
    return np.mean(scores)

def column_outlier_coverage(sd : pd.DataFrame, rd : pd.DataFrame) -> float:
    """
    Computes the outlier coverage, i.e. how well SD captures the outliers of the RD.
    The calculation is taken from SDMetrics OutlierCoverage. 
    https://docs.sdv.dev/sdmetrics/data-metrics/metrics-in-beta/outliercoverage

    Parameters
    ----------
    sd : pd.DataFrame
        Synthetic DataFrame.

    rd : pd.DataFrame 
        Real Dataframe.

    Returns
    -------
    float
        Outlier coverage score in intervall [0,1].
    """
    
    real_data = pd.Series(rd).dropna()
    synthetic_data = pd.Series(sd).dropna()

    # threshold computation
    Q1 = real_data.quantile(0.25)
    Q3 = real_data.quantile(0.75)
    IQR = Q3 - Q1
    threshold_left = Q1 - 1.5 * IQR
    threshold_right = Q3 + 1.5 * IQR

    # get real outliers
    real_outliers = real_data[(real_data < threshold_left) | (real_data > threshold_right)]
    if len(real_outliers) == 0:
        # No outliers in real data => return nan
        return np.nan

    # get synthetic outliers
    synthetic_outliers = synthetic_data[(synthetic_data < threshold_left) | (synthetic_data > threshold_right)]

    # compute coverage based on SDMetrics outlier coverage
    coverage = len(synthetic_outliers) / len(real_outliers)

    # interval [0,1]
    return float(np.clip(coverage, 0.0, 1.0))

    