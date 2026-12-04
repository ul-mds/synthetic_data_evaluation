import numpy as np
import optuna
from sd_utility.generative.SDVModel import SDVModel
from sd_utility.imputation.Imputer import Imputer
from sd_utility.log.Logger import Logger
from sd_utility.shared.utils.data_handling import normalize_train_test
from sd_utility.shared.utils.metrics import compute_stat_metric


class SDVOptimizer: 
    """
    Class to handle the optimization procedure (optuna) of a SDVModel instance.
    """

    def __init__(self, 
                sdv_model : SDVModel,
                optuna_epochs : int, 
                sd_eval_reps : int,
                stat_metric : str,
                logging_csv : str,
                base_dir : str,
                gan_search_space : dict = None, 
                tvae_search_space : dict = None,
                ) -> None:
        """
        Initialization method. 

        Parameters
        ----------
        sdv_model : SDVModel 
            Instance of SDVModel class, which is used to train 
            generative models during the optuna optimization procedure. 
            The attributes of this instance are relevant, e.g. the training_df and synthesizer_type
            of the SDVModel instance is used during optuna. 
        
        optuna_epochs : int 
            Number of epochs the generative model is trained for during optuna.
        
        sd_eval_reps : int 
            Number of synthetic datasets to sample and evaluate per trial. 
            Scores are averaged. 
        
        stat_metric : str 
            Statistical similarity metric to rate trials on.  

        logging_csv : str 
            Path to log the optuna results.

        base_dir : str 
            Base directory of current experimental run. 
            Note: This path must contain a subdirectory/csv containing 
            the optimal imputation procedure.

        gan_search_space : dict | None
            Parameter search space for the GAN Synthesizers.
            Defaults to None. 

        tvae_search_space : dict | None 
            Paramter search space for the TVAE Synthesizer.
            Defaults to None. 
        """
        self.sdv = sdv_model
        self.optuna_epochs = optuna_epochs
        self.sd_eval_reps = sd_eval_reps
        self.stat_metric = stat_metric
        self.search_space = self._init_search_space(gan_search_space, tvae_search_space)
        self.logging_csv = logging_csv
        self.base_dir = base_dir
    def _init_search_space(self, gan_search_space : dict | None, tvae_search_space : dict | None) -> dict:
        """
        Private method to initialize the search space based on the synthesizer type of the sdv model.

        Parameters
        ----------
        gan_search_space : dict | None
            Parameter search space for the GAN Synthesizers.
            Defaults to None. 

        tvae_search_space : dict | None 
            Paramter search space for the TVAE Synthesizer.
            Defaults to None. 

        Returns
        -------
        dict 
            Dictionary which is either equivalent to gan_search_space or tvae_search_space 
            based on self.sdv.synthesizer_type.
        """
        
        # set search space based on synthesizer type
        # no validation of synthesizer_type here -- done in SDVModel. 
        if self.sdv.synthesizer_type == "TVAE":
            return tvae_search_space
        else: # its a GAN then.
            return gan_search_space
    
    def _get_default_params(self) -> dict:
        """
        Private method to get the default parameters of the current synthesizer. 

        Returns
        -------
        dict 
            Default parameters of the self.sdv.synthesizer. 
            Epochs are altered to match the self.optuna_epochs. 
        """
        if self.sdv.synthesizer_type == "TVAE":
            return {
                "epochs": self.optuna_epochs,
                "batch_size": 500,
                "loss_factor": 2,
                "l2scale": 1e-05,
                "compress_dims": (128,128),
                "decompress_dims": (128,128),
            }
        
        # its a GAN otherwise
        return {
            "epochs": self.optuna_epochs,
            "batch_size": 500,
            "pac": 10,
            "discriminator_lr": 0.0002,
            "generator_lr": 0.0002,
            "discriminator_steps": 1,
            "verbose": "True"
        }
    
    def _suggest_params(self, trial : int) -> dict:
        """
        Private method to suggest parameters for the trial 
        during optuna (self._objective()).
        Parameters are suggested based on the class' search_space attribute.
        Return values differ based on synthesizer type.

        Parameters
        ----------
        trial : int 
            Current optuna trial.

        Returns
        -------
        dict 
            Parameter suggestion.
        """
        if self.sdv.synthesizer_type == "TVAE": 
            #epochs = trial.suggest_categorical("epochs",search_space["epoch_list"])
            batch_size = trial.suggest_categorical("batch_size", self.search_space["batch_size_list"])
            loss_factor = trial.suggest_categorical("loss_factor", self.search_space["loss_factor_list"])
            l2scale = trial.suggest_float("l2scale", self.search_space["l2_list"][0], self.search_space["l2_list"][1])
            compress_dims = trial.suggest_categorical("compress_dims", self.search_space["c_dims_list"])
            decompress_dims = trial.suggest_categorical("decompress_dims", self.search_space["d_dims_list"])
            return {
                "epochs": self.optuna_epochs,
                "batch_size": batch_size,
                "loss_factor": loss_factor,
                "l2scale": l2scale,
                "compress_dims": compress_dims,
                "decompress_dims": decompress_dims,
            }
        # otherwise its a gan
        batch_size = trial.suggest_categorical("batch_size", self.search_space["batch_size_list"])
        pac = trial.suggest_categorical("pac", self.search_space["pac_list"])
        disc_lr = trial.suggest_float("discriminator_lr", self.search_space["disc_lr_list"][0], self.search_space["disc_lr_list"][1] )
        gen_lr = trial.suggest_float("generator_lr", self.search_space["gen_lr_list"][0], self.search_space["gen_lr_list"][1] )
        disc_steps = trial.suggest_categorical("discriminator_steps", self.search_space["disc_steps_list"])
        return {
            "epochs": self.optuna_epochs,
            "batch_size": batch_size,
            "pac": pac,
            "discriminator_lr": disc_lr,
            "generator_lr": gen_lr,
            "discriminator_steps": disc_steps,
            "verbose": "True"
            
        }
    def _compute_stat_similarity(self) -> float:
        """
        Private method to compute the statistical similarity 
        of (normalized) synthetic data and real data. 
        Statistical similarity metric is based on the class attribute.

        Uses self.sdv (SDVModel) attribute to sample synthetic data. 
        The return value of this method is used to rank optuna trials. 

        Returns
        -------
        float 
            Statistical similarity between the training data (rd) of the current synthesizer 
            and synthetic data produced by that synthesizer.
        """
        sd = self.sdv.generate_conditional_csv(num_rows=len(self.sdv.df), target_distribution_df=self.sdv.df)
        rd_norm, sd_norm = normalize_train_test(df_train=self.sdv.df, df_test=sd)
        return compute_stat_metric(sd_norm, rd_norm, self.stat_metric)
    
    def _objective(self, trial) -> float:
        """
        Orchestration method to handle the optimization logic.

        Trains generative model using the suggested parameters, 
        creates synthetic data,
        computes statistical similarity to the real data,
        returns score. 

        Parameters
        ----------
        trial : int 
            Current optuna trial. 

        Raises
        ------
        Exception
            If any error occurs during generative model training. 
            Note: As the lower level methods handle errors, and exception is very unlikely here. 
            But if one occurs, we don't want the whole program to crash.
            Returns 10 in case of an error (arbitrary, high number).

        Returns 
        -------
        float 
            Average statistical similarity between real training data and 
            synthetic data produced by the generative model.
        """
        # reset all random seeds
        # so each trial (training + sd evaluation samples) is reproducible
        self.sdv.set_seed(self.sdv.seed)

        # save original to later set it back after loop has run
        df_original = self.sdv.df.copy()

        # impute training data.
        imputer = Imputer(self.base_dir)
        self.sdv.df, _ = imputer.optimal_imputation(self.sdv.df)
        # suggest params.
        params = self._suggest_params(trial=trial)

        try: 
            # alter the synthesizer to match the params
            self.sdv.synthesizer = self.sdv._init_synthesizer(synthesizer_type=self.sdv.synthesizer_type, params=params)
            self.sdv.metadata = self.sdv._init_metadata(self.sdv.df)

            self.sdv.fit()

            score_list = []
            # create self.sd_eval_reps number of sd and evaluate.
            for _ in range(self.sd_eval_reps):
                score_list.append(self._compute_stat_similarity())
            
            # log results.
            logger = Logger(self.logging_csv)
            logger.log_optuna(
                gen_model = self.sdv.synthesizer_type,
                metric = self.stat_metric,
                score = np.mean(score_list), # average scores. 
                params = params
            )
            # set df back to original, unaltered df.
            self.sdv.df = df_original
            return np.mean(score_list) # average scores
        
        except Exception as e: 
            print(f"Exception {e} during optuna run. Returning 10.")
            return 10 # arbitrary.
        
    def optimize(self, n_trials : int) -> None: 
        """
        Main method of the SDVOptimizer class. 
        Is called to start optuna. 
        Starts optuna run by training the generative model with default parameters
        (except epochs) first. Afterwards suggests trials based on statistical similarity.
        
        Parameters
        ----------
        n_trials : int 
            Number of trials (parameters) to evaluate. 
        """
        sampler = optuna.samplers.TPESampler(seed = self.sdv.seed)
        # minimize the metric
        study = optuna.create_study(direction="minimize", sampler = sampler)
        # start optimization from default parameters
        study.enqueue_trial(self._get_default_params())
        study.optimize(self._objective, n_trials=n_trials)
