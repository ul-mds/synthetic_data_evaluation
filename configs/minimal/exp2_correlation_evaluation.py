# See src/sd_utility/evaluation/CorrelationExperimentConfig.py for documentation
num_splits = 2
num_sd_samples = 2
num_folds_cv = 3  
starting_seed = 0
sd_pool_multiplicator = 10
test_size = 0.2
results_dir = "results/minimal/"

# Model Settings
generative_models = ["TVAE"] # which generative models to use
classifiers = ["lr"] # which classifiers to use
statistical_metrics = ["pcd", "ws", "js"] # which stat metrics to compare

# Parameter grids
gan_param_grid = {
    "batch_size": [128, 256],
    "epochs": [300],
    "pac": [8],
    "verbose": [False],
}

tvae_param_grid = {
    "epochs": [300],
    "batch_size": [128,256],
    
}
# Parallelization (small values, not "1" to test parallelization)
n_jobs_gen = 2
n_jobs_eval = 2
n_jobs_cv = 2
