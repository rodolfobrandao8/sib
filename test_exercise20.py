import sys
import time
import urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
from si.data.dataset import Dataset
from si.neural_networks.neural_network import NeuralNetwork
from si.neural_networks.layers import DenseLayer
from si.neural_networks.convolutional import Conv2D, MaxPooling2D, Flatten
from si.neural_networks.activation import ReLUActivation, SoftmaxActivation
from si.neural_networks.losses import CategoricalCrossEntropy
from si.neural_networks.optimizers import SGD


def accuracy_multiclass(y_true, y_pred):
    return float(np.mean(np.argmax(y_true, axis=1) == np.argmax(y_pred, axis=1)))


def one_hot(y, num_classes=10):
    res = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    res[np.arange(y.shape[0]), y] = 1.0
    return res


def load_mnist_npz():
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(exist_ok=True)
    mnist_path = data_dir / "mnist.npz"

    if not mnist_path.exists():
        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
        print("A descarregar mnist.npz (11 MB)...")
        urllib.request.urlretrieve(url, mnist_path)

    with np.load(mnist_path) as f:
        X_train, y_train = f["x_train"], f["y_train"]
        X_test, y_test = f["x_test"], f["y_test"]

    X_train = (X_train / 255.0).reshape(-1, 28, 28, 1).astype(np.float32)
    X_test = (X_test / 255.0).reshape(-1, 28, 28, 1).astype(np.float32)
    return X_train, one_hot(y_train), X_test, one_hot(y_test)


if __name__ == "__main__":
    print("A carregar dataset MNIST...")
    X_train, y_train, X_test, y_test = load_mnist_npz()

    train_ds = Dataset(X_train, y_train)
    test_ds = Dataset(X_test, y_test)

    # 1. CNN em NumPy: Conv2D(8, 3) -> ReLU -> MaxPooling2D(2) -> Flatten -> Dense(10) -> Softmax
    np.random.seed(42)
    cnn = NeuralNetwork(
        epochs=5,
        batch_size=32,
        optimizer=SGD,
        learning_rate=0.003,
        momentum=0.9,
        loss=CategoricalCrossEntropy,
        metric=accuracy_multiclass,
        verbose=True
    )
    cnn.add(Conv2D(8, 3, input_shape=(28, 28, 1)))
    cnn.add(ReLUActivation())
    cnn.add(MaxPooling2D(2))
    cnn.add(Flatten())
    cnn.add(DenseLayer(10))
    cnn.add(SoftmaxActivation())

    print("\n--- A treinar CNN (NumPy) ---")
    t0 = time.time()
    cnn.fit(train_ds)
    cnn_time = time.time() - t0
    cnn_acc = accuracy_multiclass(test_ds.y, cnn.predict(test_ds))

    # 2. Rede Densa equivalente (~13.5k parametros): Flatten -> Dense(17) -> ReLU -> Dense(10) -> Softmax
    np.random.seed(42)
    mlp = NeuralNetwork(
        epochs=5,
        batch_size=32,
        optimizer=SGD,
        learning_rate=0.003,
        momentum=0.9,
        loss=CategoricalCrossEntropy,
        metric=accuracy_multiclass,
        verbose=True
    )
    mlp.add(Flatten(input_shape=(28, 28, 1)))
    mlp.add(DenseLayer(17))
    mlp.add(ReLUActivation())
    mlp.add(DenseLayer(10))
    mlp.add(SoftmaxActivation())

    print("\n--- A treinar Rede Densa equivalente (~13.5k params) ---")
    t0 = time.time()
    mlp.fit(train_ds)
    mlp_time = time.time() - t0
    mlp_acc = accuracy_multiclass(test_ds.y, mlp.predict(test_ds))

    print("\n--- Comparacao Final (MNIST Test Set - 10 000 imagens) ---")
    print(f"CNN NumPy:        Exatidao = {cnn_acc * 100:.2f}% | Tempo = {cnn_time:.1f}s")
    print(f"Dense (~13.5k):   Exatidao = {mlp_acc * 100:.2f}% | Tempo = {mlp_time:.1f}s")
    print("PyTorch (ref.):   Exatidao = 99.17%")