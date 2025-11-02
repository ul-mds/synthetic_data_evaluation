
from sd_utility.evaluation.BaseExperiment import BaseExperiment
from sd_utility.evaluation.correlation_experiment.CorrelationEvaluater import CorrelationEvaluater
from sd_utility.evaluation.correlation_experiment.CorrelationExperimentConfig import CorrelationExperimentConfig
from sd_utility.evaluation.correlation_experiment.CorrelationOptimizer import CorrelationOptimizer
from sd_utility.evaluation.correlation_experiment.CorrelationTrainer import CorrelationTrainer

    
class CorrelationExperiment(BaseExperiment):
    def __init__(self, df, cfg:CorrelationExperimentConfig):
        """
        Initialization method of the CorrelationExperiment class. 

        Parameters
        ----------
        df : pd.DataFrame
            Real data to:
                Train generative models on. 
                Compute statistical similarity to the synthetic data. 
        
        cfg : CorrelationExperimentConfig 
            Configuration class. 
            See documentation of CorrelationExperimentConfig. 
        """
        self.cfg = cfg 
        # split and seed can be arbitrary here, as we set is in run() individually
        super().__init__(base_dir=self.cfg.results_dir,df=df, split=0, seed=0, test_size=self.cfg.test_size)
        
        self.trainer = CorrelationTrainer(cfg=cfg)
        self.optimizer = CorrelationOptimizer(cfg=cfg)
        self.evaluater = CorrelationEvaluater(cfg=cfg)

    
    def run(self):
        """
        Orchestration method of the correlation experiment. 

        For each data split (num_splits):
            1. Set seed and split index
            2. Train generative models 
                Uses CorrelationTrainer.mp_train_gen_models()
            3. Optimize classification parameters on synthetic data samples.
                Uses CorrelationOptimizer.optimize_clf_params()
            4a. Evaluate classification performance on synthetic data. 
            4b. Evaluate statistical similarity between rd and sd. 
                Uses CorrelationEvaluater.mp_eval_all_sd.
        """
        for split in range(self.cfg.num_splits):
            # increase by "split" so we dont repeat same train/test partition across splits
            self.set_seed(seed=self.cfg.starting_seed + split) 
            self.set_split(split=split)

            # mp = multiprocessing 
            self.trainer.mp_train_gen_models(self.rd_train_imp, self.split)
            self.optimizer.optimize_clf_params(self.rd_train_imp, self.split)
            self.evaluater.mp_eval_all_sd(split=split,
                                          num_sd_samples=self.cfg.num_sd_samples,
                                          rd_train_imp=self.rd_train_imp,
                                          rd_test=self.rd_test_imp)
            
            