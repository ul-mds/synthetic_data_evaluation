

# no dataclass config needed. Only get called internally.

import ast
import os
import pandas as pd
from sklearn import metrics
from .config import CLASSIFIER_CLASSES
from sd_utility.shared.CONSTANTS import CLASSIFIERS, TARGET
from sd_utility.shared.PATHS import BEST_CLF_PARAMS_PATH
from sd_utility.shared.utils.getter import get_scale_pos_weight


class Classifier: 
    """
    Class handling training and testing of a classifier using **optimal** parameters. 
    Current implementation allows training of 
        LogisticRegression
        MultiLayerPerceptron
        XGBoost
        RandomForestClassifier
    Note: A csv containing the optimal parameters must be provided. We never use default parameters.
    The relevant class attribute (params_path) defaults to the optimal parameter csv path created during InitialOptimizer.run_initial_optimization().
    """
    def __init__(self, base_dir : str, clf_name : str, params_path : str = BEST_CLF_PARAMS_PATH) -> None:
        """
        Initialization method of Classifier class. 

        Parameters
        ----------
        base_dir : str 
            Path to base directory. 
            Used to construct optimal hyperparameter path.
        
        clf_name : str 
            Name of the classifier which is supposed to be trained and/or tested. 
            Valid Options: ["lr", "mlp", "xgb", "rfc"]
        params_path : str
            Path (without base_dir) in which the optimal hyperparameters for the classifier are logged.
            Defaults to BEST_CLF_PARAMS_PATH, which contains the parameters of the initial optimization. 

        Example: If optimal params are at results/paper/lr.csv 
        Then base_dir = results/paper
        And params_path = lr.csv
        """
        self.base_dir = base_dir
        self.clf_name = clf_name
        self._validate_clf_name()
        # Map clf_name (e.g. "lr") to clf_class (e.g. LogisticRegression) so we can call it later.
        self.clf_class = CLASSIFIER_CLASSES[clf_name]
        self.params_path = params_path
        # self._fitted_clf is filled via train_clf()
        self._fitted_clf = None 
    
    def _validate_clf_name(self):
        """
        Private validation method for the classifier name. 
        Valid options for classifiers are ["lr", "mlp", "xgb", "rfc"].

        Raises 
        ------
        ValueError
            If clf_name is not within CLASSIFIERS constant. 
        """
        if not self.clf_name in CLASSIFIERS: 
            raise ValueError(f"Invalid classifier name {self.clf_name}."
                             f"Valid Options {list(CLASSIFIERS)}")
    def _get_optimal_params(self, clf_name : str) -> dict:
        """
        Private method to extract the optimal hyperparameters of a classifier. 
        Constructs path to parameter csv through class' base_dir and params_path attribute. 

        Parameters 
        ----------
        clf_name : str 
            Classifier of which the optimal parameters should be returned. 
        
        Returns
        -------
        dict 
            Dictionary of optimal parameters found within the constructed csv path. 
            key = parameter name, value = parameter value. 
        """
        # read csv
        df = pd.read_csv(os.path.join(self.base_dir, self.params_path))
        # filter for clf name
        df = df[df["clf"] == clf_name]
        # the df only contains one row, we can thus take the first row.
        row = df.iloc[0]
        # create params dictionary
        params = ast.literal_eval(row["params"])
        return params
    
    def train_clf(self, train_df : pd.DataFrame)-> None:
        """
        Method to train the classifier on the provided dataframe.
        Fitted classifier is stored as class attribute.
        
        Parameters 
        ----------
        train_df : pd.DataFrame
            Data the classifier is trained on. 
        """
        
        self._validate_clf_name()
        params = self._get_optimal_params(self.clf_name)
        # create split 
        X = train_df.drop(columns=[TARGET])
        y = train_df[TARGET]
        # xgb has a "scale_pos_weight" attribute to balance imbalanced class distributions.
        # It is dependent on the outcome distribution within the dataframe. 
        # We therefore need to adjust.
        if self.clf_name == "xgb":
            params["scale_pos_weight"] = float(get_scale_pos_weight(y))
        # initialize classifier 
        # Example : clf = LogisticRegression(C = 0.1)
        clf = self.clf_class(**(params)) 
        clf.fit(X,y)
        # Store fitted classifier so it can be used within test_clf.
        self._fitted_clf = clf

    def test_clf(self, test_df : pd.DataFrame) -> dict:
        """
        Method to evaluate predictive performance of a fitted classifier on a test dataframe. 
        Classifier.train_clf() needs to be ran before. 

        Parameters
        ----------
        test_df : pd.DataFrame
            Dataframe, which is evaluated. 
        
        Raises
        ------
        Exception 
            If class as no _fitted_clf attribute (created during Classifier.train_clf()).

        Returns 
        -------
        dict 
            Contains the evaluation metrics acc(uracy), auc, sens(itivity), spec(ificity), prec(ision).
        """
        # Split data
        X = test_df.drop(columns=[TARGET])
        y = test_df[TARGET] 

        # Check if classifier was fitted
        if self._fitted_clf == None:
            raise Exception("Fit classifier before testing.")
        clf = self._fitted_clf
        # y_pred = binary values [0,1,0,0,1]
        y_pred = clf.predict(X)
        # y_pred_prob = probabilities [0.2,0.99, 0.3, 0.4, 0.8]
        y_pred_prob = clf.predict_proba(X)[:,1]

        # Calculate metrics
        accuracy = metrics.accuracy_score(y, y_pred) # accuracy
        auc = metrics.roc_auc_score(y, y_pred_prob) # area under curve 
        sensitivity = metrics.recall_score(y, y_pred) # sensitivity 
        tn, fp, fn, tp = metrics.confusion_matrix(y, y_pred).ravel() # confusion matrics to calculate specificity 
        specificity = tn / (tn + fp) # specificity 
        precision = metrics.precision_score(y, y_pred) # precision 

        return {
            "acc": accuracy,
            "auc": auc, 
            "sens": sensitivity,
            "spec": specificity, 
            "prec": precision
        }
    
    def train_test_clf(self, train_df : pd.DataFrame, test_df : pd.DataFrame) -> dict:
        """
        Method to train and test a classifier (class attribute) on provided dataframes.
        Convenience wrapper method to streamline training and testing.

        Parameters
        ----------
        train_df : pd.DataFrame
            Dataframe the classifier is trained on
        
        test_clf : pd.DataFrame
            Dataframe the classifier is tested on. 

        Returns
        -------
        dict 
            Contains the evaluation metrics acc(uracy), auc, sens(itivity), spec(ificity), prec(ision).
            Return value is equivalent to Classifier.test_clf().
        """
        self.train_clf(train_df=train_df)
        return self.test_clf(test_df=test_df)