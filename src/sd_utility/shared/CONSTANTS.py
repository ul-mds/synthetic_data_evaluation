# We often need a seed which controls randomness further down the pipeline
# for reproducability. 
BASE_SEED = 0

# these columns contain "0" values, which are not biologically plausible.
COLUMNS_TO_IMPUTE = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
# outcome column
TARGET = "Outcome"
# COLUMNS_TO_IMPUTE contain a maximum of 
# 3 missing values per row for the PIMA dataset
# that means NAN_THRESHOLD 4 is equivalent to 
# preservation of all rows.e
NAN_THRESHOLDS = [0,1,2,3,4]

TEST_SIZE = 0.2
IMPUTATION_NAMES = ["mice", "mean", "median", "none", "most_frequent"]
CLASSIFIERS = ["lr", "mlp", "xgb", "rfc"]