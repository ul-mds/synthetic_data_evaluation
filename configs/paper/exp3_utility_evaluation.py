# See src/sd_utility/evaluation/UtilityExperimentConfig.py for documentation

results_dir = "results/paper/"
test_size = 0.2
num_splits = 25 
starting_seed = 20
statistical_metrics = ["pcd", "ws", "default"] 
sd_eval_reps = 50
generative_models = ["TVAE", "CTGAN", "COPULA"]
n_trials = 35
optuna_epochs = 1000

# Optuna search spaces
gan_search_space = {
    "batch_size_list": [200,300,400,500],
    "pac_list": [5,10,20],
    "disc_lr_list": [0.00008, 0.00028], 
    "gen_lr_list": [0.00008, 0.00028],
    "disc_steps_list": [1,5]
}


tvae_search_space = {
    "batch_size_list": [200,300,400,500],
    "loss_factor_list":  [1,2,3],
    "l2_list": [0.000009, 0.000012],
    "c_dims_list":[(128,128),(256,256),(512,512)],
    "d_dims_list": [(128,128),(256,256),(512,512)] 
}