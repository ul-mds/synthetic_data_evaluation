# See src/sd_utility/evaluation/UtilityExperimentConfig.py for documentation

results_dir = "results/minimal/"
test_size = 0.2
num_splits = 2
starting_seed = 1
statistical_metrics = ["pcd"]
sd_eval_reps = 2
generative_models = ["TVAE"]
classifiers = ["lr"]
n_trials = 1
optuna_epochs = 300

# Parameter space for generative model optimization using optuna.
gan_search_space = {
    "epochs_list": optuna_epochs,
    "batch_size_list": [500,600],
    "pac_list": [10,5],
    "disc_lr_list": [0.0002, 0.0001],
    "gen_lr_list": [0.0002, 0.0002],
    "disc_steps_list": [1,2],
    "verbose": ["True"]
}

tvae_search_space = {
    "epochs_list": optuna_epochs,
    "batch_size_list": [500,600],
    "loss_factor_list": [2,3],
    "l2_list": [0.00001,0.00002],
    "c_dims_list": [(128,128),(256,256)],
    "d_dims_list": [(128,128),(256,256)],
}

# Which sd sizes to evaluate, params below mean [1,3] times the size of the RD
max_sd_size = 3
sd_steps = 2 
# Parallelization (small values, not "1" to test parallelization)
n_jobs_gen = 2
n_jobs_eval = 2
n_jobs_cv = 2
