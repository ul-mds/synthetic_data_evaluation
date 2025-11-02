from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer
from sd_utility.shared.CONSTANTS import BASE_SEED

# Names of all classfiers we implemented within this project.
VALID_CLF_NAMES = ["lr", "mlp", "rfc", "xgb"]
# If two imputation strategies yield equal performance, 
# we resolve ambiguousity based on this order (arbitrary).
# only happens in minimal examples
IMPUTATION_PRIORITY = ["mice", "mean", "median", "most_frequent"]

# Imputer classes for Stratified-K-Fold
IMPUTERS = {
    "none": SimpleImputer(strategy="constant", fill_value=0),
    "median": SimpleImputer(strategy="median"),
    "mean": SimpleImputer(strategy='mean'),
    "most_frequent": SimpleImputer(strategy='most_frequent'),
    "mice": IterativeImputer(min_value=1, max_iter=150),
}

# Parameter Grids for Classifier optimization.
MLP_PARAM_GRID = {
        'hidden_layer_sizes': [(50,), (50,50), (100,)],
        'activation': ['relu'],
        'solver': ['sgd'],
        'learning_rate': ['adaptive'],
        'learning_rate_init': [0.008,0.001,0.003,0.005,],
        'max_iter': [5000],
        "random_state": [BASE_SEED]
        
    }

XGB_PARAM_GRID = {
    'n_estimators': [1000, 500],
    'learning_rate': [0.005,0.008, 0.01],
    'max_depth': [10, 12],
    'subsample': [0.5, 0.7],
    'colsample_bytree': [0.5, 0.7, 0.9],
    'gamma': [5],
    "random_state": [BASE_SEED],
    'scale_pos_weight': [1.8656716417910448]  
}


RFC_PARAM_GRID = {
    "n_estimators": [100, 200, 500],
    "criterion": ["entropy"],
    "max_depth": [10, 20, 30, 40],
    "max_features": ["sqrt"],
    "max_leaf_nodes": [5,7,10],
    "bootstrap": [True],
    "class_weight": ["balanced"],
    "random_state": [BASE_SEED]
 
}
LR_PARAM_GRID = {
        'C': [round(x * 0.01, 2) for x in range(30, 50)], 
        'penalty': ['l2'],
        'solver': ['lbfgs', 'liblinear'],
        'class_weight': ['balanced'],
        'max_iter': [1000],
    }

CLF_CALLABLES = {
    "lr": LogisticRegression(),
    "mlp": MLPClassifier(),
    "rfc": RandomForestClassifier(),
    "xgb": XGBClassifier()
}

# To map grids to clf name. 
CLF_PARAM_GRIDS = {
    "lr" : LR_PARAM_GRID,
    "mlp": MLP_PARAM_GRID, 
    "xgb": XGB_PARAM_GRID, 
    "rfc": RFC_PARAM_GRID
}


