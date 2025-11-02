import os, csv

class Logger:
    """
    Class responsible for logging results. 
    """
    def __init__(self, logging_csv : str) -> None:
        """ 
        Initialization method. 
        Calls _create_folder() and initialized logging_csv attribute. 
        """
        self.logging_csv = logging_csv 
        self._create_folder()
    
    def _create_folder(self) -> None:
        """
        Private method to create directory of class' logging_csv attribute. 
        """
        os.makedirs(os.path.dirname(self.logging_csv), exist_ok=True)

    def _log(self, row : dict) -> None:
        """
        Private method containing the main functionality of the Logger class. 
        Responsible for managing creation of file header and writing rows. 

        Parameters
        ----------
        row : dict 
            Dictionary representing a row which should be appended to the 
            csv under self.logging_csv. 
        
        """
        # check if file exists
        file_exists = os.path.isfile(self.logging_csv)
        with open(self.logging_csv, mode="a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            # if file doesnt exist yet we need to write header. 
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


    """
    Following methods are wrapper method, calling the _log() method. 
    They are written so the parameters are explicitly declared for 
    the experiments. 
    """
    def log_init_opt_test_performance(self, clf, split, acc, auc, sens, spec, prec):
        self._log({
            "clf":clf, 
            "split": split, 
            "acc": acc, 
            "auc": auc, 
            "sens": sens, 
            "spec": spec, 
            "prec": prec
        })
    
    def log_clf_params(self, params, clf):
        self._log({
            "params": params,
            "clf":clf, 
          
        })

    def log_correlation_results(self, 
                                csv_path,
                                clf,
                                pcd,
                                js,
                                ws,
                                acc,
                                auc,
                                sens,
                                spec,
                                prec):
        self._log({
            "csv_path":csv_path,
            "clf":clf,
            "pcd":pcd,
            "js":js,
            "ws":ws,
            "acc":acc,
            "auc":auc,
            "sens":sens,
            "spec":spec,
            "prec":prec, 

        })
    def log_optuna(self,gen_model, metric, score, params):
        self._log({
            "gen_model": gen_model, 
            "metric": metric,
            "score": score, 
            "params": params
        })

    def log_eval_loop_clf_performance(self, **kwargs):
        # Shortened for readability. 
        self._log(kwargs)
    