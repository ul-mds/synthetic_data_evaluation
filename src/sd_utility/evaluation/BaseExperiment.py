import pandas as pd
from sklearn.model_selection import train_test_split
from sd_utility.imputation.Imputer import Imputer
from sd_utility.shared.CONSTANTS import TARGET



class BaseExperiment:
    """
    Class to handle reproducability and data splitting consistently across subclasses. 
    Used as parent class for most experiments. 
    """
    def __init__(self, 
                 base_dir : str, 
                 df : pd.DataFrame, 
                 split : int, 
                 seed : int, 
                 test_size : float) -> None:
        """
        Initialization method. 

        Parameters
        ----------
        base_dir : str 
            Path to the base_directory used for logging. 
        
        df : pd.DataFrame 
            Dataframe. Used to create train/test partitions. 
        
        split : int 
            Specifies the current split during an experimental run.

        seed : int 
            Reproducability seed. 
            Controls randomness during data splitting. 

        test_size : float 
            Size of test partition.

        """
        self.base_dir = base_dir 
        self.split = split 
        self.seed = seed
        self.test_size = test_size

        self.full_data = df
        # init empty dataframes
        self.rd_train = None 
        self.rd_test = None 
        self.rd_train_imp = None 
        self.rd_test_imp = None 
        
        self._init_data()
    def _init_data(self) -> None:
        """
        Initialize data partitions. 
        Creates train/test partitions and their imputed counterparts,
        from the full df of the class. 
        """
        self.rd_train, self.rd_test = train_test_split(self.full_data, 
                                                       test_size = self.test_size, 
                                                       random_state=self.seed,
                                                       stratify=self.full_data[TARGET])
        imp = Imputer(self.base_dir)
        self.rd_train_imp, self.rd_test_imp = imp.optimal_imputation(self.rd_train, self.rd_test)
        
    def set_split(self, split: int) -> None:
        self.split = split 

    def set_seed(self, seed: int):
        self.seed = seed 
        # altering the seed also means we need a new train_test split. 
        self._init_data()