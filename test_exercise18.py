import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
from si.data.dataset import Dataset
from si.model_selection.split import train_test_split
from si.model_selection.randomized_search import randomized_search_cv, log_uniform
from si.neural_networks.neural_network import NeuralNetwork
from si.neural_networks.layers import DenseLayer
from si.neural_networks.activation import ReLUActivation, SigmoidActivation
from si.neural_networks.losses import BinaryCrossEntropy
from si.neural_networks.optimizers import SGD


def accuracy_binary(y_true, y_pred):
    preds = (y_pred >= 0.5).astype(int).flatten()
    return float(np.mean(y_true.flatten() == preds))


np.random.seed(42)
n_samples = 200
n_features = 32

X = np.random.randn(n_samples, n_features)
y = ((X[:, :5].sum(axis=1) + np.random.randn(n_samples) * 0.3) > 0).astype(float)
dataset = Dataset(X, y)

train_ds, test_ds = train_test_split(dataset, test_size=0.2, random_state=42)

def build_network(learning_rate, batch_size, epochs):
    np.random.seed(0)
    net = NeuralNetwork(
        epochs=epochs,
        batch_size=batch_size,
        optimizer=SGD,
        learning_rate=learning_rate,
        loss=BinaryCrossEntropy,
        metric=accuracy_binary,
        verbose=False
    )
    net.add(DenseLayer(n_units=16, input_shape=(32,)))
    net.add(ReLUActivation())
    net.add(DenseLayer(n_units=8))
    net.add(ReLUActivation())
    net.add(DenseLayer(n_units=1))
    net.add(SigmoidActivation())
    return net


if __name__ == "__main__":
    print(" A iniciar Exercicio 18: Randomized Search CV ")
    
    distributions = {
        'learning_rate': log_uniform(1e-4, 1e-1),
        'batch_size': [8, 16, 32, 64],
        'epochs': [50, 100, 200]
    }
    
    print("A procurar a melhor configuracao (20 iteracoes x 3 folds = 60 treinos)...")
    results = randomized_search_cv(
        model=build_network,
        dataset=train_ds,
        hyperparameter_distributions=distributions,
        scoring=accuracy_binary,
        cv=3,
        n_iter=20,
        seed=42
    )
    
    best_config = results['best_hyperparameters']
    print(f"\nMelhor configuracao na validacao: {best_config}")
    print(f"Score medio (k=3): {results['best_score']:.4f}")
    
    print("\nA treinar o modelo com a melhor configuracao (Refit)...")
    best_model = build_network(**best_config)
    best_model.fit(train_ds)
    test_acc_tuned = accuracy_binary(test_ds.y, best_model.predict(test_ds))
    
    print("A treinar a rede base do Exercicio 16 (lr=0.01, batch=16, epochs=100)...")
    baseline_model = build_network(learning_rate=0.01, batch_size=16, epochs=100)
    baseline_model.fit(train_ds)
    test_acc_baseline = accuracy_binary(test_ds.y, baseline_model.predict(test_ds))
    
    print("\n--- Resultados Finais no Test Set (40 amostras invisiveis) ---")
    print(f"Exatidao Baseline (Ex 16): {test_acc_baseline:.4f}")
    print(f"Exatidao Afinado (Ex 18):  {test_acc_tuned:.4f}")
    
    if test_acc_tuned > test_acc_baseline:
        print("Conclusao: Sim, o tuning ajudou a melhorar o modelo de forma substancial!")
    else:
        print("Conclusao: O tuning nao bateu o modelo inicial, talvez precisemos de mais iteracoes.")