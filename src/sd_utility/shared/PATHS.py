# DEFAULTS
RESULTS_DEFAULT_PATH = "results/default/"
DATA_PATH = "data/pima.csv"
METADATA = "data/metadata.json"

# CLF / PREPROCESSING OPTIMIZATION
INITIAL_OPTIMIZATION_PATH = "initial_optimization/cv_results.csv"
BEST_IMPUTATION_PATH = "initial_optimization/best_imputation.csv"
BEST_CLF_PARAMS_PATH = "initial_optimization/best_params.csv"
INITIAL_OPTIMIZATION_TEST_PERFORMANCE_PATH = "initial_optimization/test_performance.csv"

# CORRELATION
CORRELATION_SD = "correlation/{split}/sd/{gen_model}/{num_combination}.csv"
CORRELATION_RESULTS = "correlation/{split}/results.csv"

# UTILITY EVALUATION
OPTUNA_PATH = "utility_evaluation/{split}/optuna/{gen_model}_{metric}.csv"
EVAL_LOOP_SYNTHESIZER = "utility_evaluation/{split}/gen_models/{gen_model}_{metric}.pkl"
EVAL_LOOP_BIG_SD = "utility_evaluation/{split}/big_sd/{gen_model}_{metric}.csv"
EVAL_LOOP_RESULTS = "utility_evaluation/{split}/results/clf_performance.csv"
EVAL_LOOP_CLF_PARAMS = "utility_evaluation/{split}/clf_params/{clf_name}_{gen_model}_{metric}.csv"
