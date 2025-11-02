# See src/sd_utility/evaluation/CorrelationExperimentConfig.py for documentation
num_splits = 10
num_sd_samples = 50
num_folds_cv = 5  
starting_seed = 4
sd_pool_multiplicator = 100
test_size = 0.2
results_dir = "results/paper/"

# Model Settings
generative_models = ["TVAE", "CTGAN", "COPULA"] # which generative models to use
classifiers = ["lr", "mlp", "xgb", "rfc"] # which classifiers to use
statistical_metrics = ["pcd", "ws", "js"] # which stat metrics to compare


# Parameter grids
gan_param_grid = {
    "batch_size": [64, 128, 256,512],
    "epochs": [1000],
    "pac": [2,4,8,16],
    "discriminator_lr": [1e-3, 2e-3],
    "generator_lr": [1e-3, 2e-3],
    "discriminator_steps": [1,2,5],
    "verbose": [False]
}

tvae_param_grid = {
    "epochs": [1000],
    "batch_size": [64,128, 256, 512],
    "loss_factor" : [1,3],
    "l2scale" : [1e-5, 1e-7, 1e-3],
    "embedding_dim": [64,128,256],
    "compress_dims": [(128,128), (256,256),(512,512)],
    "decompress_dims": [(128,128),(256,256),(512,512)] 
}