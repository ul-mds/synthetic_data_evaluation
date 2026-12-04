
# Config for Classifier Optimization
classifier_optimizer_cfg = {
    "num_folds": 2, # number of folds during Stratified-K-Fold
    "test_size": 0.2, # size of test fold
    "random_state": 0, # seed
}

# "Hpyerparameters for the optimization run
initial_optimizer_cfg = {
    "num_runs": 2, # how often to optimize each clf (results are averaged)
    "classifiers": ["lr", "xgb"], # which classifiers 
    "imputers": ["mean", "median"], # which imputation strategies 
    "nan_thresholds": [0, 1], # maximum numbers allows in a row before remove
    "results_dir": "results/minimal/", # output directory
}