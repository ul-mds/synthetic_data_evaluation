import numpy as np
from scipy import stats

# Exp2/Exp3 use 80/20 train/test splits.
TEST_TRAIN_RATIO = 0.2 / 0.8


def corrected_t(x, test_train_ratio: float = TEST_TRAIN_RATIO, level: float = 0.95):
    """
    Corrected resampled t-test after Nadeau & Bengio, 2003.

    Correction increases standard error to account for dependency of splits:
    
    se = sqrt((1/J + n_test/n_train) * var), 
        J = number of splits 
        J-1 degrees of freedom.

    Parameters
    ----------
    x : array-like
        One value per split (or one paired difference per split).

    test_train_ratio : float
        n_test / n_train of the splits. 
        Defaults to 0.2 / 0.8.

    level : float
        confidence level
        Defaults to 0.95.

    Returns
    -------
    tuple
        (mean, lower CI bound, upper CI bound, two-sided p-value for H0: mean = 0)
    """

    x = np.asarray(x, dtype=float)
    n_splits = len(x)
    deg_of_freedom = n_splits - 1
    mean = x.mean()

    # corrected SE
    se = np.sqrt((1 / n_splits + test_train_ratio) * x.var(ddof=1))

    # CI, lower, upper
    t_crit = stats.t.ppf(1 - (1 - level) / 2, deg_of_freedom)
    lower = mean - t_crit * se
    upper = mean + t_crit * se

    # p-value (undefined if all values are equal)
    if se > 0:
        p = 2 * stats.t.sf(abs(mean / se), deg_of_freedom)
    else:
        p = np.nan

    return mean, lower, upper, p
