import sys
from pathlib import Path

root_src = Path(__file__).resolve().parents[2]
if str(root_src) not in sys.path:
    sys.path.insert(0, str(root_src))

import copy
from typing import Dict, List, Callable, Union, Any
import numpy as np
from si.data.dataset import Dataset


def log_uniform(low: float, high: float) -> Callable:
    """
    Retorna uma funcao que devolve um valor sorteado de uma 
    distribuicao log-uniforme entre low e high.
    """
    def sampler() -> float:
        log_low = np.log10(low)
        log_high = np.log10(high)
        return float(10 ** np.random.uniform(log_low, log_high))
    return sampler


def randomized_search_cv(
    model: Union[object, Callable],
    dataset: Dataset,
    hyperparameter_distributions: Dict[str, Union[List[Any], Callable]],
    scoring: Callable = None,
    cv: int = 5,
    n_iter: int = 10,
    seed: int = None
) -> Dict[str, Any]:
    """
    Executa uma pesquisa aleatoria para otimizacao de hiperparametros.
    """
    if seed is not None:
        np.random.seed(seed)
        
    n_samples = dataset.shape()[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    folds = np.array_split(indices, cv)

    results = {
        'hyperparameters': [],
        'scores': [],
        'best_hyperparameters': None,
        'best_score': -np.inf
    }

   
    for _ in range(n_iter):
       
        config = {}
        for param, dist in hyperparameter_distributions.items():
            if callable(dist):
                config[param] = dist()  
            else:
                config[param] = np.random.choice(dist)  

        results['hyperparameters'].append(config)
        fold_scores = []
        
        
        for test_idx in folds:
            train_idx = np.setdiff1d(indices, test_idx)
            train_ds = Dataset(X=dataset.X[train_idx], y=dataset.y[train_idx])
            test_ds = Dataset(X=dataset.X[test_idx], y=dataset.y[test_idx])

          
            if callable(model):
                current_model = model(**config)
            else:
                current_model = copy.deepcopy(model)
                for p, v in config.items():
                    setattr(current_model, p, v)

            current_model.fit(train_ds)

            if scoring is not None:
                preds = current_model.predict(test_ds)
                score = scoring(test_ds.y, preds)
            else:
                score = current_model.score(test_ds)
                
            fold_scores.append(score)
            
        mean_score = np.mean(fold_scores)
        results['scores'].append(mean_score)

        if mean_score > results['best_score']:
            results['best_score'] = mean_score
            results['best_hyperparameters'] = config

    return results