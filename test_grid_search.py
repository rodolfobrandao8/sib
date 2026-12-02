import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
from si.data.dataset import Dataset
from si.model_selection.grid_search import grid_search_cv
from si.neural_networks.neural_network import NeuralNetwork
from si.neural_networks.layers import DenseLayer
from si.neural_networks.activation import ReLUActivation, SigmoidActivation
from si.neural_networks.losses import BinaryCrossEntropy
from si.neural_networks.optimizers import SGD


def accuracy_binary(y_true, y_pred):
    preds = (y_pred >= 0.5).astype(int).flatten()
    return float(np.mean(y_true.flatten() == preds))


def build_network(learning_rate, n_hidden):
    np.random.seed(0) 
    net = NeuralNetwork(
        epochs=100,
        batch_size=16,
        optimizer=SGD,
        learning_rate=learning_rate,
        loss=BinaryCrossEntropy,
        metric=accuracy_binary,
        verbose=False
    )
    net.add(DenseLayer(n_hidden, (2,)))
    net.add(ReLUActivation())
    net.add(DenseLayer(1))
    net.add(SigmoidActivation())
    return net


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.uniform(-2, 2, size=(400, 2))
    y = (X[:, 0]**2 + X[:, 1]**2 < 1.5).astype(float)
    ds = Dataset(X, y)

    grid = {'learning_rate': [0.001, 0.01, 0.1], 'n_hidden': [2, 4, 16]}
    
    print("A iniciar o Grid Search CV... Isto pode demorar uns segundos.")
    results = grid_search_cv(
        model=build_network,
        dataset=ds,
        hyperparameter_grid=grid,
        scoring=accuracy_binary,
        cv=5,
        seed=1
    )

    print("\nResultados detalhados:")
    for h, s in zip(results['hyperparameters'], results['scores']):
        print(f"{h}: {round(s, 3)}")

    print("\nMelhor configuracao:", results['best_hyperparameters'])
    print("Melhor score:", round(results['best_score'], 3))