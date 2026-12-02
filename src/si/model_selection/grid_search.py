import sys
from pathlib import Path

root_src = Path(__file__).resolve().parents[2]
if str(root_src) not in sys.path:
    sys.path.insert(0, str(root_src))

import itertools
import copy
from typing import Dict, List, Callable, Union, Any
import numpy as np
from si.data.dataset import Dataset


def grid_search_cv(
    model: Union[object, Callable],
    dataset: Dataset,
    hyperparameter_grid: Dict[str, List[Any]],
    scoring: Callable = None,
    cv: int = 5,
    seed: int = None
) -> Dict[str, Any]:
    """
    Executa uma pesquisa em grelha exaustiva para otimizacao de hiperparametros
    usando k-fold cross-validation.

    Parameters
    ----------
    model : Union[object, Callable]
        Instancia do modelo a otimizar, ou uma funcao construtora que devolve um modelo.
    dataset : Dataset
        O dataset de treino.
    hyperparameter_grid : Dict[str, List[Any]]
        Dicionario com os nomes dos hiperparametros e as respetivas listas de valores a testar.
    scoring : Callable, default=None
        Funcao de metrica. Se None, utiliza o metodo score() do modelo.
    cv : int, default=5
        Numero de folds para a validacao cruzada.
    seed : int, default=None
        Semente aleatoria para garantir a reprodutibilidade dos folds.

    Returns
    ----------
    Dict[str, Any]
        Dicionario com 'hyperparameters', 'scores', 'best_hyperparameters' e 'best_score'.
    """
    if seed is not None:
        np.random.seed(seed)
        
    n_samples = dataset.shape()[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    folds = np.array_split(indices, cv)

    keys = list(hyperparameter_grid.keys())
    values = list(hyperparameter_grid.values())
    combinations = list(itertools.product(*values))

    results = {
        'hyperparameters': [],
        'scores': [],
        'best_hyperparameters': None,
        'best_score': -np.inf
    }

    for combo in combinations:
        config = dict(zip(keys, combo))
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
                for param, val in config.items():
                    setattr(current_model, param, val)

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