
import os
import joblib
import pandas as pd
from sd_utility.classification.Classifier import Classifier
from sd_utility.evaluation.correlation_experiment.CorrelationExperimentConfig import CorrelationExperimentConfig
from sd_utility.evaluation.correlation_experiment.utils import get_all_files
from sd_utility.imputation.Imputer import Imputer
from sd_utility.log.Logger import Logger
from sd_utility.shared.CONSTANTS import BASE_SEED
from sd_utility.shared.PATHS import CORRELATION_RESULTS
from sd_utility.shared.utils.data_handling import normalize_train_test
from sd_utility.shared.utils.metrics import compute_stat_metric


class CorrelationEvaluater:
    def __init__(self, cfg : CorrelationExperimentConfig) -> None:
        """
        Intiialization method of CorrelationEvaluater
        
        Parameters
        ----------
        cfg : CorrelationExperimentConfig 
            Configuration class. 
            See documentation of CorrelationExperimentConfig. 
        """
        self.cfg = cfg 


    def _eval_sd(self,
                rd_train_imp : pd.DataFrame, 
                rd_test : pd.DataFrame, 
                sd_path : str, 
                clf_name : str, 
                rep : int) -> dict:
        """
        Private method to evaluate predictive performance on a pool synthetic dataset.
        1. Subsamples synthetic datasets.
        2. Trains optimized classifiers.
        3. Evaluates optimized classifiers on real test partition 
           imputed using the statistics of the synthetic dataset. 

        Parameters
        ----------
            rd_train_imp : pd.DataFrame
                Real data the corresponding generative model (which created the csv)
                was trained on. 
            rd_test : pd.DataFrame
                Test partition corresponding to rd_train_imp, to evaluate on. 
            sd_path : str 
                Path to the pool (big) synthetic dataset, which is evaluated. 
            clf_name : str 
                Classifier which is used for the evaluation. 
            rep : int 
                Evaluation repitition. 
                Used as reproducability seed offset, so we dont subsample 
            the same synthetic dataset multiple times. 
        
        Returns
        -------
        dict:
            Dictionary containing the evaluation metrics. 
        """
        # read pool (big) synthetic dataset to subsample from.
        sd_big = pd.read_csv(sd_path)
        # We use the +1 increment here, as we optimized classification 
        # parameters on BASE_SEED subsample and we want further evaluation 
        # to be unbiased. 
        df = sd_big.sample(n=len(rd_train_imp), random_state=BASE_SEED + 1 +rep)
        
        # Create imputer to impute real test dataset using the 
        # statistics of the synthetic dataset. 
        imp = Imputer(self.cfg.results_dir)
        train_data_imp, val_data_imp = imp.optimal_imputation(df_train = df, df_test = rd_test)
        train_data_norm, test_data_norm = normalize_train_test(df_train=train_data_imp, df_test=val_data_imp)

        # create parameter path 
        params_folder = sd_path.replace("sd","clf_params")
        params_path = params_folder.replace(".csv",f"_{clf_name}.csv")
        # need relative path here as Classifier internally concats. 
        params_path = os.path.relpath(params_path, start=self.cfg.results_dir)
        clf = Classifier(base_dir=self.cfg.results_dir,clf_name=clf_name, params_path=params_path)
        clf_metrics = clf.train_test_clf(train_data_norm, test_data_norm)

        # create empty dictionary to log the statistical similarity metrics
        stat_metrics = {}
        # normalize real data to compute statistical similarity metrics between 
        # normalized rd and normaliezd sd 
        # fit scaler on RD, which is also applied to SD -> both share scale
        rd_norm, sd_norm = normalize_train_test(df_train = rd_train_imp, df_test = train_data_imp)
        # Pairwise correlation distance, jenson-shannon divergence, wasserstein distance.
        for stat_metric in self.cfg.statistical_metrics:
            stat_metrics[stat_metric] = compute_stat_metric(sd=sd_norm, rd = rd_norm, metric_name = stat_metric)
        
        return_dict = {
            "csv_path" : sd_path, 
            "clf" : clf_name, 
            "pcd": stat_metrics["pcd"],
            "js": stat_metrics["js"],
            "ws": stat_metrics["ws"],
            "acc": clf_metrics["acc"],
            "auc": clf_metrics["auc"],
            "sens": clf_metrics["sens"],
            "spec": clf_metrics["spec"],
            "prec": clf_metrics["prec"],
        }
        # return both (preditive performance, statistical similarity) in dictionary => catch in mp method and log 
        return return_dict
    def mp_eval_all_sd(self, 
                       split : int , 
                       num_sd_samples : int, 
                       rd_train_imp : pd.DataFrame, 
                       rd_test : pd.DataFrame):
        """
        Multiprocessing method evaluate all synthetic datasets created 
        during CorrelationTrainer.mp_train_gen_models().
        Logs results. 
        Uses optimal classifier parameters created by CorrelationOptimzier.optimize_clf_params(). 
        Evaluates predictive performance and statistical similarity to the real data. 
        
        Note: CorrelationTrainer.mp_train_gen_models() must have been run before. 
        CorrelationOptimizer.optimize_clf_params() must have been run before.
        
        Parameters 
        ----------
            split : int 
                Current split. Used for logging. 
            num_sd_samples : int 
                Number of synthetic datasets to evaluate
                for each generative model. 
            rd_train_imp : pd.DataFrame
                Real, imputed, dataframe the generative model was trained on. 
            rd_test : pd.DataFrame
                Real test data, belonging to rd_train_imp. 
        """

        # create logging csv path and dir
        logging_csv = os.path.join(self.cfg.results_dir, CORRELATION_RESULTS.format(split=split))
        os.makedirs(os.path.dirname(logging_csv), exist_ok=True)
        
        # init logger
        logger = Logger(logging_csv=logging_csv)
        # loop thorugh classifiers specified in cfg
        for clf in self.cfg.classifiers:
            # get all big/pool synthetic datafiles, subsampled internally
            for sd_path in get_all_files(self.cfg.results_dir, split):
                # multiprocessing call of _eval_sd 
                # results is a dictionary of results (dict)
                # set via cfg.n_jobs_eval (seeds are per rep).
                results = joblib.Parallel(n_jobs=self.cfg.n_jobs_eval)(joblib.delayed(self._eval_sd)(
                            rd_train_imp,
                            rd_test,
                            sd_path,
                            clf, 
                            rep, 
                            
                        ) for rep in range(num_sd_samples))
                # log results
                for result in results: 
                    logger.log_correlation_results(csv_path = result["csv_path"],
                                                        clf=result["clf"],
                                                        pcd=result["pcd"],
                                                        js=result["js"],
                                                        ws=result["ws"],
                                                        acc=result["acc"],
                                                        auc=result["auc"],
                                                        sens=result["sens"],
                                                        spec=result["spec"],
                                                        prec=result["prec"])