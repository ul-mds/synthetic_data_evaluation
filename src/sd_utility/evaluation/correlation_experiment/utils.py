

import os
from typing import List


def get_all_files(results_dir : str, split : int) -> List[str]:
    """
    Get all synthetic datasets which were created during 
    CorrelationTrainer.mp_train_gen_models() for a specified split.

    Parameters
    ----------
    results_dir : str 
        Base directory of the experimental run. 
    split : int 
        Current split which is evaluated. 

    Returns
    -------
    List[str]
        List of paths to all synthetic datasets which are found.
    """
    
    csv_paths = []
    # get base dir for current split
    base_path = os.path.join(results_dir, f"correlation/{split}/sd") 
    
    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file.endswith(".csv"):
                csv_paths.append(os.path.join(root, file))
    return csv_paths
