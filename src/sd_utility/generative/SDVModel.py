import math
import os
import random
import numpy as np
from sdv.single_table import CTGANSynthesizer, CopulaGANSynthesizer, TVAESynthesizer
from sdv.metadata import SingleTableMetadata
import pandas as pd
from sdv.sampling import Condition
from sd_utility.shared.CONSTANTS import BASE_SEED, TARGET 


# no dataclass. SDVModel is dynamic and stateful.

class SDVModel:
    """
    Class containing all functionality needed to work with the generative models.
    Majorly uses SDV library. 
    Encompasses training of generative models, I/O and creating synthetic data. 
    """
    def __init__(self, synthesizer_type : str, training_df : pd.DataFrame, params : dict = {}, seed=BASE_SEED) -> None:
        """
        Initialization method. 

        Parameters 
        ----------
        synthesizer_type : str 
            Which synthesizer (generative model) to use.
            Valid options: 
                TVAE (Tabular Variational Autoencoder)
                CTGAN (Conditional Tabular GAN)
                COPULA (Copula-GAN)
        
        train_df : pd.Dataframe
            Data to train the generative model on. 
        
        params : dict 
            Parameters of the generative model.
            Defaults to: {}, which is equivalent to default parameters. 
        
        seed : int 
            Reproducability seed. 

    
        """
        # set class atributes
        self.df = training_df
        self.metadata = self._init_metadata(self.df) 
        self.synthesizer_type = synthesizer_type
        self.seed = seed
        self._init_seeds(seed) 
        self.synthesizer = self._init_synthesizer(self.synthesizer_type, params=params)
        self.base_dir = None
        
    
    def save_synthesizer(self, save_path : str) -> None:
        """
        Save synthesizer under specified path. 
        Creates directory if it does not exist.

        Parameters
        ----------
        save_path : str 
            Path to save the synthesizer.
            Note: should end with .pkl
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.synthesizer.save(save_path)
    
    def load_synthesizer(self, model_path : str) -> None:
        """
        Load synthesizer from specified path. 
        Handles correction of metadata after synthesizer is loaded

        Parameters
        ----------
        model_path : str 
            Path to load the synthesizer from.
            Note: should end with .pkl
        """
        self.synthesizer = self.synthesizer.load(
            filepath=model_path
        )
        self.metadata = self.synthesizer.metadata
    
    def _init_seeds(self,seed : int) -> None:
        """
        Private method to initialize all random seeds. 
        Important note: we aim to control all randomness, but as we used
        CUDA accelerated computing, the reproducability is dependent on CUDA and torch versions.
        See README.md for the versions used for the paper run. 

        Paramaters
        ----------
        seed : int
            Reproducability seed.
        """

        # local torch import avoids issues with the global torch state
        import torch  
        # limit CPU threads to 1. Reduces non-determinism caused by multi-threaded processing.
        # also reduces risk of accidental nested multiprocessing
        torch.set_num_threads(1) 
        # set CUDA to be deterministic
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        # basic random seeds.
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        # use deterministic algorithms when its possible.
        torch.use_deterministic_algorithms(True)
        # cudnn usually picks the fastes convolution algorithms for the system hardware
        # deactivate, as we aim for cross-machine reproducability. 
        torch.backends.cudnn.benchmark = False
    
    def set_seed(self,seed : int) -> None:
        """
        Method which is called externally to set all random seeds.

        Parameters
        ----------
        seed : int 
            New seed attribute. Reproducability seed. 

        """
        
        self.seed = seed 
        self._init_seeds(seed)
    
    def _init_metadata(self, df : pd.DataFrame) -> SingleTableMetadata:
        """
        Method called during class initilization to retrieve
        metadata, compatible with SDV library, automatically from a dataframe

        Paramters 
        ---------
        df : pd.DataFrame
            Dataframe to get the metadata from. 

        Returns
        -------
        SingleTableMetadata
            STM object from the SDV library. 
        """
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(df)
        return metadata 
    def _init_synthesizer(self, synthesizer_type : str, params : dict = {}) -> CTGANSynthesizer | CopulaGANSynthesizer | TVAESynthesizer:
        """
        Initializes synthesizer from the SDV library based on synthesizer_type. 
        Optionally parameters are passed to the model.

        Parameters
        ----------
        synthesizer_type : str 
            Specifies, which synthesizer is created. 
            Valid options: 
                TVAE (Tabular Variational Autoencoder)
                CTGAN (Conditional Tabular GAN)
                COPULA (Copula-GAN)
        
        params : dict 
            Parameters to be passed to the synthesizer. 
            Defaults to {}, which is equivalent to standard parameters. 

        Raises
        ------
        ValueError
            If synthesizer_type is outside of valid options. 

        Returns
        -------
        CTGANSynthesizer | CopulaGANSynthesizer | TVAESynthesizer
            sdv.SingleTable.{object} based on synthesizer_type and params. 
        """
        # check for synthesizer_type (str) and match it to sdv synthesizer.
        if synthesizer_type == "CTGAN":
            return CTGANSynthesizer(
                metadata=self.metadata,
                **params # set params 
            )
        elif synthesizer_type == "COPULA":
            return CopulaGANSynthesizer(
                metadata=self.metadata,
                **params # set params 
            )
        elif synthesizer_type == "TVAE":
            return TVAESynthesizer(
                metadata=self.metadata,
                **params # set params 
            )
        
        # raise error if synthesizer_type is invalid. 
        else:
            raise ValueError("Invalid synthesizer type. Valid types are CTGAN, COPULA, TVAE.")
    
    def fit(self) -> None:
        """
        Wrapper method to call the .fit() method from sdv.SingleTable.{XY}Synthesizer
        The fitted synthesizer is automatically saved under class' self.synthesizer attribute.
        """
        self.synthesizer.fit(self.df)

    def generate_csv(self, num_rows : int, save_path=None) -> pd.DataFrame:
        """
        Generate synthetic data csv using the sdv.SingleTable.{xy}Synthesizer.sample() method. 

        Parameters
        ----------
        num_rows : int 
            Number of rows to create.

        save_path : str (Optional)
            Path to save the synthetic data to. 

        Returns 
        -------
        pd.DataFrame
            Synthetic data of num_rows entries. 
        """
        sd = self.synthesizer.sample(num_rows)
        if save_path != None: 
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            sd.to_csv(save_path, index=False)
    
        return sd
    
    def _get_outcome_dist(self, df : pd.DataFrame) -> dict:
        """
        Private method to get the outcome distribution of a dataframe.
        Note: tailored towards binary datasets (PIMA dataset).
        Note: We need this for self.generate_conditional_csv().
        Parameters
        ----------
        df : pd.DataFrame
            Dataframe to get the outcome distribution of. 

        Returns 
        -------
        dict 
            Percentual amount of "0" outcome and "1" outcome.
            Example:
                {
                    "zero" : 40.0
                    "one" : 60.0
                }

        """
        # absolute value of Outcome=0 entries in the dataframe
        abs_zero = len(df[df[TARGET] == 0])
        # absolute value of Outcome=1 entries in the dataframe
        abs_one = len(df[df[TARGET] == 1])
        
        # percentual amount of Outcome=0 entries in the dataframe
        perc_zero = (abs_zero/len(df)) *100
        # percentual amount of Outcome=1 entries in the dataframe
        perc_one = (abs_one/len(df)) *100
        
        return {
            "zero": perc_zero,
            "one": perc_one
        }
    def generate_conditional_csv(self, num_rows : int, target_distribution_df : pd.DataFrame, save_path : str = None) -> pd.DataFrame:
        """
        Generates a synthetic data csv with pre-determined class distribution. 
        Used to replicate the class distribution of a dataframe (target_distribution_df)

        Parameters
        ----------
        num_rows : int 
            Number of entries (rows) to create. 

        target_distribution_df : pd.DataFrame
            The outcome (class) distribution of this class is replicated 
            within the generated synthetic data. 
            So if target_distribution_df has 40% "0" Outcome and 60% "1" Outcome, 
            synthetic data will have the same distribution. 

        save_path : str (Optional)
            Path to save the csv under. 

        Returns
        -------
        pd.DataFrame
            Synthetic data with length of num_rows and same class distribution as target_distribution_df. 
        
        """
        outcome_percs = self._get_outcome_dist(target_distribution_df)
        # get number of rows needed for Outcome=0 and Outcome=1
        # round zero entries downwards, one entries upwards as we need integer values for condition
        rows_zero = math.floor((num_rows*outcome_percs["zero"])/100)
        rows_one = math.ceil((num_rows*outcome_percs["one"])/100)
        
        # zero_cond is a condition which can be passed to the synthesizer to create  "rows_zero" number of rows, which all have Outcome = 0
        zero_cond = Condition(num_rows=rows_zero, column_values={'Outcome':0})
        one_cond = Condition(num_rows=rows_one, column_values={'Outcome':1})
        # sample the dataframe with the conditions (built in method sdv)
        synth_data = self.synthesizer.sample_from_conditions(conditions=[zero_cond, one_cond])
        
        # shuffle data 
        synthetic_data = synth_data.sample(frac=1).reset_index(drop=True)
        # save or return
        if save_path != None:
            
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            synthetic_data.to_csv(save_path, index=False)
                
            
        return synthetic_data
    
    