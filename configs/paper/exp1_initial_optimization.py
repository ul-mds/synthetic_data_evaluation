# Config for Classifier Optimization
classifier_optimizer_cfg = {
    "num_folds": 5, # number of folds during Stratified-K-Fold
    "test_size": 0.2, # size of test fold
    "random_state": 0, # seed
}

# "Hpyerparameters for the optimization run
initial_optimizer_cfg = {
    "num_runs": 10, # how often to optimize each clf (results are averaged)
    "classifiers": ["lr", "mlp", "xgb", "rfc"], # which classifiers 
    "imputers": ["none", "median", "mean", "most_frequent", "mice"], # which imputation strategies 
    "nan_thresholds": [0,1,2,3,4], # maximum numbers allows in a row before remove
    "results_dir": "results/paper/", # output directory
}