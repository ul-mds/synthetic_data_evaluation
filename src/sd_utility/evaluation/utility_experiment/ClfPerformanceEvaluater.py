import ast
from itertools import product
import math
import os
from typing import List
import joblib
import numpy as np
import pandas as pd
import tqdm

from sd_utility.classification.Classifier import Classifier
from sd_utility.evaluation.utility_experiment.UtilityExperimentConfig import UtilityExperimentConfig
from sd_utility.generative.SDVModel import SDVModel
from sd_utility.generative.wrapper import train_optimal_gen_model_wrapper
from sd_utility.imputation.Imputer import Imputer
from sd_utility.log.Logger import Logger
from sd_utility.optimization.ClassifierOptimizer import ClassifierOptimizer, ClassifierOptimizerConfig
from sd_utility.shared.CONSTANTS import BASE_SEED
from sd_utility.shared.PATHS import EVAL_LOOP_BIG_SD, EVAL_LOOP_CLF_PARAMS, EVAL_LOOP_RESULTS, EVAL_LOOP_SYNTHESIZER, OPTUNA_PATH
from sd_utility.shared.utils.getter import get_best_imputation
from sd_utility.shared.utils.data_handling import normalize_train_test
from sd_utility.shared.utils.metrics import calculate_pairwise_correlation_difference, calculate_wasserstein_distance, compute_avg_range_coverage, compute_kscomplement, compute_outlier_coverage, compute_priv_dcr, compute_priv_dcr_overfitting, compute_priv_disclosure, compute_sdv_data_quality, compute_statistical_similarity, compute_tvcomplement
class ClfPerformanceEvaluater():
    """
    This class handles the evaluation of synthetic data utility. 

    It orchestrates the evaluation in (broadly) three steps: 
        1. Train generative models, with parameters optimized towards statistical similarity.
        2. Optimize classification parameters on both real and synthetic data. 
        3. Evaluate classification performance for all 
        generative models, across varying synthetic data sizes.

    """
    def __init__(self, cfg : UtilityExperimentConfig):
        """
        All relevant attribuets are defined in the UtilityExperimentConfig 
        """
        self.cfg = cfg 
        # initialize the synthetic data sizes. 
        self.sd_sizes = self._init_sd_sizes(self.cfg.max_sd_size, self.cfg.sd_steps)

    def _init_sd_sizes(self, max_sd_size : int, sd_steps : int) -> List[float]:
        """
        Private method to initialize the list of synthetic data sizes used during 
        utility evaluation. Defines multiplicates of the training size. 

        Parameters
        ----------
        max_sd_size : int 
            Upper threshold of the return array.

        sd_steps : int 
            Increment between values.

        Returns
        -------
        List[float]
            List containing synthetic data siez multiplicators.
            Example: max_sd_size = 7, sd_steps = 2 
            Returns: [1,3,5,7] 
        """
        return np.arange(1, max_sd_size + sd_steps, sd_steps).tolist() 
    
    # STEP 1 - TRAIN GEN MODELS USING OPTIMAL PARAMETERS FROM GMOptimizer.py.
    
    def _get_gen_model_params(self, gen_model : str, metric : str, split : int) -> dict:
        """
        Private method to retrieve a optimal parameters of a generative model, 
        which were evaluated during GMOOptimizer run. 
        
        Parameters
        ----------
        gen_model : str 
            Name of the generative model. 
            Valid options: TVAE, COPULA, CTGAN

        metric : str 
            Name of the statistical metric the model was optimized towards. 
            Valid options: pcd, ws, js, default

        split : int 
            Current split.

        Returns
        -------
        dict 
            Dictionary containing the optimal model parameters.
        
        """
        # "default" means we didnt optimize on a statistical metric, 
        # that means we want to use default parameters
        # so we just need to set the epochs accordingly for comparability. 
        if metric == "default":
            return {"epochs": self.cfg.optuna_epochs}
        
        
        hp_path = os.path.join(self.cfg.results_dir, OPTUNA_PATH.format(split=split,
                                                                        gen_model = gen_model,
                                                                        metric=metric))
        gen_model_hp_df = pd.read_csv(hp_path)

        # get best param row.
        best_row = gen_model_hp_df[gen_model_hp_df["score"]== gen_model_hp_df["score"].min()]
        
        return ast.literal_eval(best_row["params"].iloc[0])
    
    def mp_train_optimal_gen_models(self, rd_train_imp : pd.DataFrame, split : int) -> None:
        """
        Multiprocessing method to train generative models using optimal parameters. 

        Parameters 
        ----------
        rd_train_imp : pd.DataFrame
            Imputed real data to train the generative models on. 

        split : int
            Current split index.
        """
        combinations = list(product(self.cfg.generative_models, self.cfg.statistical_metrics))

        # train a model for each parameter combination
        args = [
            (rd_train_imp,
            combination[0], # gen_model
            combination[1],# stat_metric
            split,
            self._get_gen_model_params(combination[0], combination[1], split),
            self.cfg.results_dir,
            )
            for combination in combinations
        ]
        # NOTE: set to "1" for git repo
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(1, maxtasksperchild=1) as pool:
            list(tqdm.tqdm(pool.starmap(train_optimal_gen_model_wrapper, args), total=len(args)))
    
    # STEP 2 - OPTIMIZE CLF PARAMS.
    
    def _optimize_single_clf_hp(self, 
                                split : int, 
                                clf : str, 
                                train_df : pd.DataFrame, 
                                gen_model : str, 
                                metric : str):
        """
        Private method to optimize classification parameters on a given [synthetic] dataframe 
        using the ClassifierOptimizer class. 
        Logs optimal parameters.
        Parameters
        ----------
        split : int 
            Current split index. 
        
        clf : str 
            Classifier name.

        train_df : pd.DataFrame
            Data the classifier will be trained on. 

        gen_model : str 
            Generative model which was used to create the synthetic dataset (train_df). 
        
        metric : str
            Statistical similarity metric the generative model was tuned to optimize. 
        """
        # initialize Classifier optimize.
        clf_cfg = ClassifierOptimizerConfig(num_folds=5, test_size = self.cfg.test_size, random_state=BASE_SEED)
        opt = ClassifierOptimizer(df=train_df, cfg = clf_cfg)

        imputation = get_best_imputation(self.cfg.results_dir)
        # get optimized params
        params = opt.optimize(clf_name=clf,
                            imputer_name=imputation["imputation"],
                            nan_threshold=imputation["nan_threshold"],
                            return_type = "best_params")
        # log params
        logging_csv = os.path.join(self.cfg.results_dir,EVAL_LOOP_CLF_PARAMS.format(split=split, clf_name=clf, gen_model=gen_model, metric=metric))
        logger = Logger(logging_csv = logging_csv)
        logger.log_clf_params(params=params, clf=clf)
    
    def _optimize_all_clf_hp(self, split : int, rd_train_imp : pd.DataFrame, rd_train : pd.DataFrame):
        """
        Private method to optimize classifiers on all relevant datasets,
        including real and synthetic data partitions.

        Parameters
        ----------
        split : int
            Current split index

        rd_train_imp : int 
            Real imputed training data

        rd_train : int 
            Real [not imputed] training data. 
        """
        
        # params can be arbitrary here
        synthesizer = SDVModel("TVAE", training_df=rd_train_imp)

        # for gen_model/optimization target combination 
        for gen_model in self.cfg.generative_models:
            for stat_metric in self.cfg.statistical_metrics:
                # load model (STEP 1 must've been performed before.)
                # and create csv.
                synthesizer.load_synthesizer(os.path.join(self.cfg.results_dir,EVAL_LOOP_SYNTHESIZER.format(split=split, gen_model=gen_model, metric=stat_metric)))
                sd = synthesizer.generate_conditional_csv(num_rows=len(rd_train_imp), target_distribution_df=rd_train_imp) # TODO: reproducability?
                # optimize clf params.
                for clf in self.cfg.classifiers: 
                    self._optimize_single_clf_hp(split=split, clf=clf, train_df = sd, gen_model = gen_model, metric=stat_metric)
        # optimize classification parameters on real data partitions.
        # this is different from the initial optimization. As we use other data partitions. 
        for clf in self.cfg.classifiers: 
                    
                    self._optimize_single_clf_hp(split=split, clf=clf, train_df = rd_train, gen_model="real", metric="default")
                    self._optimize_single_clf_hp(split=split, clf=clf, train_df = rd_train, gen_model="real_imp", metric="default")
    
    
    # STEP 3 - EVALUATION OF SD AND RD
    
    def _sample_sd(self,
                   sd_big : pd.DataFrame,
                   rep : int, 
                   sd_size : int, 
                   rd_train_imp : pd.DataFrame) -> pd.DataFrame:
        """
        Private method to incrementally sample increasing sizes of synthetic data
        from a large pool synthetic dataset. 

        Creates synthetic data of arbitrary size by incrementally sampling
        subsets from sd_big. The process is reproducible for the same inputs. 

        Example: if `sd_sizes = [1, 3, 5]`, the method constructs:
            sd(1)
            sd(1) + sd(2)
            sd(1) + sd(2) + sd(2)
            To extend to size 7, only one additional sd(2) segment is added.

        Parameters
        ----------
        sd_big : pd.DataFrame
            Big (pool) synthetic dataset to sample subsamples from. 

        rep : int
            Repition index to control reproducability/randomness. 

        sd_size : int 
            Target (maximum) synthetic data size. 

        rd_train_imp : pd.DataFrame
            Real imputed training data, used to determine synthetic data size. 

        Returns
        -------
        pd.DataFrame
            Synthetic dataset of size sd_size, incrementally sampled from sd_big. 
        """
        base_length = len(rd_train_imp)
        # sample base_length (self.sd_size[0] = 1)
        sd_sampled = sd_big.sample(n=math.ceil(base_length*self.sd_sizes[0]), random_state=BASE_SEED+rep)

        sample_size = self.sd_sizes[0] 
        seed_increase = 0
        # incrementally add step_size big datasets
        while sample_size < sd_size:
            seed_increase +=1
            sd = sd_big.sample(n=math.ceil(base_length*self.cfg.sd_steps), random_state=BASE_SEED+seed_increase+rep)
            sample_size += self.cfg.sd_steps
            sd_sampled =pd.concat([sd_sampled,sd])
        
        return sd_sampled
    def _evaluate_sd(self, 
                    clf : str, 
                    gen_model: str, 
                    metric: str,
                    split : int, 
                    rep : int, 
                    sd_size : int, 
                    rd_train_imp : pd.DataFrame, 
                    rd_test : pd.DataFrame, 
                    rd_test_imp : pd.DataFrame) -> dict:
        """
        Sample and evalute a synthetic dataset.
        Includes: predictive performance, statistical similarity (pcd, ws) 
        and additional metrics regarding the data quality. 

        Parameters
        ----------
        clf : str
            Name of the classifier.

        gen_model : str 
            Generative model which was used to create the synthetic dataset (train_df). 

        metric : str
            Statistical similarity metric the generative model was tuned to optimize. 

        split : int
            Current split. 

        rep : int
            Current repitition index.

        sd_size : int
            Synthetic data size = |rd_train_imp| * sd_size

        rd_train_imp : pd.DataFrame
            Imputed real training data.
        
        rd_test : pd.DataFrame
            [Not imputed] real test data.

        rd_test_imp : pd.DataFrame
            Imputed real test data. 

        Returns
        -------
        dict
            Dictionary containing comprehensive evaluation of the synthetic dataset. 
        """
        # read big pool csv to subsample sd from. 
        sd_big_path = os.path.join(self.cfg.results_dir, EVAL_LOOP_BIG_SD.format(gen_model=gen_model, metric=metric, split=split))
        sd_big = pd.read_csv(sd_big_path)

        # sample synthetic data
        sd = self._sample_sd(sd_big = sd_big, rep = rep, sd_size=sd_size, rd_train_imp=rd_train_imp)

        imp = Imputer(self.cfg.results_dir)
        # we want the test data to be imputed based on the statistics of the according training data.
        # that means if the clf is trained on sd => test data should be imputed with the statistics 
        # of the synthetic data. If on real data => use statistics of real data. 
        sd_train_imp, rd_test_imp = imp.optimal_imputation(df_train = sd, df_test = rd_test)
        sd_train_norm, rd_test_norm_from_sd = normalize_train_test(df_train=sd_train_imp, df_test=rd_test_imp)
        rd_train_norm, _ = normalize_train_test(df_train=rd_train_imp, df_test=rd_test_imp)
        
        # initialize Classifier with optimized parameters (prior STEPS need to be ran before.)
        classifier = Classifier(base_dir = self.cfg.results_dir,
                                clf_name=clf,
                                params_path=EVAL_LOOP_CLF_PARAMS.format(split=split, clf_name=clf, gen_model=gen_model, metric=metric))
        
        # PREDICTIVE PERFORMANCE
        metrics = classifier.train_test_clf(train_df = sd_train_norm, test_df=rd_test_norm_from_sd)
        
        # STATISTICAL SIMILARITY
        pcd_train = calculate_pairwise_correlation_difference(rd_train_norm, sd_train_norm) 
        pcd_test = calculate_pairwise_correlation_difference(rd_test_norm_from_sd, sd_train_norm)
        ws_train = calculate_wasserstein_distance(rd_train_norm, sd_train_norm)
        ws_test = calculate_wasserstein_distance(rd_test_norm_from_sd, sd_train_norm)
        
        # ADDITIONAL EVALUATION METRICS (SDMetrics)
        sdv_data_quality = compute_sdv_data_quality(rd=rd_train_imp, sd=sd_train_imp)
        range_cov = compute_avg_range_coverage(sd_train_imp, rd_train_imp)
        mean = compute_statistical_similarity(sd_train_imp,rd_train_imp, "mean")
        median = compute_statistical_similarity(sd_train_imp,rd_train_imp, "median")
        std = compute_statistical_similarity(sd_train_imp,rd_train_imp, "std")
        tv_complement = compute_tvcomplement(sd_train_imp,rd_train_imp)
        ks_complement = compute_kscomplement(sd_train_imp,rd_train_imp)
        outlier_cov = compute_outlier_coverage(sd_train_imp, rd_train_imp)
        priv_dcr = compute_priv_dcr(sd_train_imp, rd_train_imp)
        priv_dcr_overfit = compute_priv_dcr_overfitting(sd_train_imp, rd_train_imp,rd_test_imp)
        priv_disclosure = compute_priv_disclosure(sd_train_imp, rd_train_imp)
        
        return_dict = {
            "data_type": gen_model,
            "metric": metric, 
            "data_size": sd_size,
            "clf": clf, 
            "split": split, 
            "pcd_train": pcd_train, 
            "pcd_test": pcd_test,
            "ws_train": ws_train, 
            "ws_test": ws_test,
            "sdv_data_quality": sdv_data_quality,
            "kscomplement": ks_complement,
            "tvcomplement": tv_complement, 
            "outlier_cov": outlier_cov,
            "mean": mean,
            "median":median,
            "std": std,
            "range_cov": range_cov,
            "priv_dcr": priv_dcr,
            "priv_dcr_overfit": priv_dcr_overfit,
            "priv_disclosure": priv_disclosure,
            "acc": metrics["acc"],
            "auc": metrics["auc"],
            "sens": metrics["sens"],
            "spec": metrics["spec"],
            "prec": metrics["prec"],


        }
        
        return return_dict
    
    def _evaluate_rd(self, 
                     clf : str, 
                     rd_train_imp : pd.DataFrame, 
                     rd_test_imp : pd.DataFrame, 
                     split : int) -> dict:
        """
        Evauate performance metrics of a real dataset. 
        This method is close to _evaluate_sd, but metrics
        which are constant for real data are explictly set. 

        Parameters
        ----------
        clf : str
            Name of the classifier.

        rd_train_imp : pd.DataFrame
            Imputed real training data.

        rd_test_imp : pd.DataFrame
            Imputed real test data. 
        
        split : int
            Current split. 

        Returns
        -------
        dict
            Dictionary containing comprehensive evaluation of the real dataset. 
        """
        train_data_norm, test_data_norm = normalize_train_test(df_train=rd_train_imp, df_test=rd_test_imp)
        # OPTIMIZE_CLASSIFIERS
        classifier = Classifier(base_dir = self.cfg.results_dir,clf_name=clf, params_path=EVAL_LOOP_CLF_PARAMS.format(split=split, clf_name=clf, gen_model="real", metric="default"))
        #classifier = Classifier(clf_name=clf)
        metrics = classifier.train_test_clf(train_df = train_data_norm, test_df=test_data_norm)
        pcd_test = calculate_pairwise_correlation_difference(train_data_norm, test_data_norm)
        ws_test = calculate_wasserstein_distance(train_data_norm, test_data_norm)
        # treat test data as sd and train data as rd
        sdv_data_quality = compute_sdv_data_quality(rd=rd_train_imp, sd=rd_test_imp)
        range_cov = compute_avg_range_coverage(rd_test_imp, rd_train_imp)
        mean = compute_statistical_similarity(rd_test_imp, rd_train_imp, "mean")
        median = compute_statistical_similarity(rd_test_imp, rd_train_imp, "median")
        std = compute_statistical_similarity(rd_test_imp, rd_train_imp, "std")
        tv_complement = compute_tvcomplement(rd_test_imp, rd_train_imp)
        ks_complement = compute_kscomplement(rd_test_imp, rd_train_imp)
        
        return  {
            "data_type": "real",
            "metric": "real", 
            "data_size": 1,
            "clf": clf, 
            "split": split, 
            "pcd_train": 0.0,
            "pcd_test": pcd_test,
            "ws_train": 0.0,
            "ws_test": ws_test,
            "sdv_data_quality": sdv_data_quality,
            "kscomplement": ks_complement,
            "tvcomplement": tv_complement, 
            "outlier_cov": 1.0,
            "mean": mean,
            "median":median,
            "std": std,
            "range_cov": range_cov,
            "priv_dcr": 0.0,
            "priv_dcr_overfit": 0.0,
            "priv_disclosure": 0.0,
            "acc": metrics["acc"],
            "auc": metrics["auc"],
            "sens": metrics["sens"],
            "spec": metrics["spec"],
            "prec": metrics["prec"],


        }
    
    def run(self, 
            rd_train_imp : pd.DataFrame, 
            rd_train : pd.DataFrame, 
            rd_test_imp : pd.DataFrame, 
            rd_test : pd.DataFrame, 
            split) -> None: 
        """
        Main method of the ClfPerformanceEvaluater class.
        Used as orchestration method. 
        Uses multiprocessing.

        It orchestrates the evaluation in roughly three steps: 
            1. Train generative models, with parameters optimized towards statistical similarity.
            2. Optimize classification parameters on both real and synthetic data. 
            3. Evaluate classification performance for all generative models, across varying synthetic data sizes.
            (4. Log results.)
        
        Parameters 
        ----------
        rd_train_imp : pd.DataFrame
            Real imputed training data

        rd_train : pd.DataFrame
            Real [not imputed] training data.

        rd_test_imp : pd.DataFrame
            Real imputed test data

        rd_test : pd.DataFrame
            Real [not imputed] test data.

        split : int
            Current split.
        """
        # TRAIN OPTIMAL GEN MODELS 
        self.mp_train_optimal_gen_models(rd_train_imp, split)
        # OPTIMIZE_CLASSIFIER
        self._optimize_all_clf_hp(split=split, rd_train_imp = rd_train_imp, rd_train = rd_train)
        
        # create logger
        logger = Logger(logging_csv=os.path.join(self.cfg.results_dir,EVAL_LOOP_RESULTS.format(split=split)))
        # loop through classifiers, gen_models, optimization target stat metrics, sd_sizes. 
        for clf in self.cfg.classifiers: 
            for gen_model in self.cfg.generative_models: 
                for metric in self.cfg.statistical_metrics: 
                    for sd_size in self.sd_sizes: 
                        # evaluate sd.
                        # NOTE: set to 1 for git repo
                        results = joblib.Parallel(1)(joblib.delayed(self._evaluate_sd)(
                            clf,
                            gen_model, 
                            metric, 
                            split,
                            rep,
                            sd_size,
                            rd_train_imp,
                            rd_test,
                            rd_test_imp
                        )for rep in range(self.cfg.sd_eval_reps))
                        for result in results:
                            logger.log_eval_loop_clf_performance(**result)
            
            # evaluate rd.
            result = self._evaluate_rd(clf=clf, rd_train_imp=rd_train_imp,
                                       rd_test_imp=rd_test_imp,
                                       split=split)
            
            logger.log_eval_loop_clf_performance(**result)
