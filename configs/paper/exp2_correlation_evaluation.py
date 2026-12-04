# See src/sd_utility/evaluation/CorrelationExperimentConfig.py for documentation
num_splits = 5
num_sd_samples = 50
num_folds_cv = 5
starting_seed = 100  # Exp1 uses 0-9, Exp2 100-104, Exp3 200-224
sd_pool_multiplicator = 100
test_size = 0.2
results_dir = "results/paper/"

# Model Settings
generative_models = ["TVAE", "CTGAN", "COPULA"] # which generative models to use
classifiers = ["lr", "mlp", "xgb", "rfc"] # which classifiers to use
statistical_metrics = ["pcd", "ws", "js"] # which stat metrics to compare


# Parameter grids
# CTGAN and CopulaGAN: 108 combinations.
# batch_size must be divisible by pac
gan_param_grid = {
    "epochs": [1000],
    "batch_size": [200, 300, 500],
    "pac": [5, 10],
    "discriminator_lr": [0.00008, 0.0002, 0.00028],
    "generator_lr": [0.00008, 0.0002, 0.00028],
    "discriminator_steps": [1, 5],
    "verbose": [False],
}

# TVAE: 192 combinations.
tvae_param_grid = {
    "epochs": [1000],
    "batch_size": [200, 300, 400, 500],
    "loss_factor": [1, 2, 3],
    "l2scale": [1e-5, 1.2e-5],
    "embedding_dim": [64, 128],
    "compress_dims": [(128, 128), (256, 256)],
    "decompress_dims": [(128, 128), (256, 256)],
}

# Parallelization
n_jobs_gen = 3    # GPU
n_jobs_eval = 6   # CPU
n_jobs_cv = 8     # CPU