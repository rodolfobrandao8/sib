import copy
from typing import Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from si.neural_networks.layers import Layer
from si.neural_networks.optimizers import Optimizer



def compute_padding(input_size: int, kernel_size: int, stride: int, padding: Union[str, int]) -> Tuple[int, int]:
    """
    Compute how many zeros to add before and after one spatial dimension.

    Parameters
    ----------
    input_size: int
        The height or the width of the input.
    kernel_size: int
        The size of the kernel (or pooling window).
    stride: int
        The step between two windows.
    padding: str or int
        'valid' (no padding), 'same' (output size = ceil(input_size / stride)) or an integer.

    Returns
    -------
    Tuple[int, int]
        The number of zeros before and after.
    """
    if padding == 'valid':
        return 0, 0
    if padding == 'same':
        output_size = int(np.ceil(input_size / stride))
        total = max((output_size - 1) * stride + kernel_size - input_size, 0)
        return total // 2, total - total // 2
    if isinstance(padding, int) and padding >= 0:
        return padding, padding
    raise ValueError("padding must be 'valid', 'same' or a non-negative integer")


def output_size(input_size: int, kernel_size: int, stride: int, pad: Tuple[int, int]) -> int:
    """Number of window positions along one dimension: (n + p_before + p_after - k) // s + 1."""
    return (input_size + pad[0] + pad[1] - kernel_size) // stride + 1


def extract_patches(X: np.ndarray, kernel_size: int, stride: int) -> np.ndarray:
    """
    Extract all the (kernel_size x kernel_size) windows of a batch of images.

    Parameters
    ----------
    X: numpy.ndarray
        Input of shape (n_examples, height, width, channels), already padded.

    Returns
    -------
    numpy.ndarray
        Patches of shape (n_examples, out_height, out_width, kernel_size, kernel_size, channels).
        This is a view: no data is copied.
    """
    windows = sliding_window_view(X, (kernel_size, kernel_size), axis=(1, 2))
    windows = windows[:, ::stride, ::stride]
    return windows.transpose(0, 1, 2, 4, 5, 3)



class Conv2D(Layer):
    """
    2D convolutional layer. Inputs and outputs are 4D tensors (n_examples, height, width, channels).
    """

    def __init__(self, n_filters: int, kernel_size: int = 3, stride: int = 1,
                 padding: Union[str, int] = 'valid', input_shape: tuple = None):
        """
        Initialize the convolutional layer.

        Parameters
        ----------
        n_filters: int
            The number of filters (kernels) = depth of the output.
        kernel_size: int
            The height and width of each kernel.
        stride: int
            The step between two consecutive windows.
        padding: str or int
            'valid', 'same' or the number of zeros to add on each side.
        input_shape: tuple
            The shape of one example (height, width, channels). Only needed for the first layer.
        """
        super().__init__()
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self._input_shape = input_shape

        self.weights = None   
        self.biases = None   
        self.w_opt = None
        self.b_opt = None

        self.input = None
        self.patches = None

    def _paddings(self):
        """Return the padding of the height and of the width: ((before, after), (before, after))."""
        h, w, _ = self.input_shape()
        pad_h = compute_padding(h, self.kernel_size, self.stride, self.padding)
        pad_w = compute_padding(w, self.kernel_size, self.stride, self.padding)
        return pad_h, pad_w

    def initialize(self, optimizer: Optimizer) -> 'Conv2D':
        """
        Initialize the kernels and the biases.
        """
        in_channels = self.input_shape()[-1]
        k = self.kernel_size
        self.weights = np.random.randn(k, k, in_channels, self.n_filters) * np.sqrt(2.0 / (k * k * in_channels))
        self.biases = np.zeros((1, self.n_filters))
        self.w_opt = copy.deepcopy(optimizer)
        self.b_opt = copy.deepcopy(optimizer)
        return self

    def parameters(self) -> int:
        """Number of learnable parameters (weights + biases)."""
        if self.weights is not None:
            return int(np.prod(self.weights.shape) + np.prod(self.biases.shape))
        in_channels = self.input_shape()[-1]
        k = self.kernel_size
        return k * k * in_channels * self.n_filters + self.n_filters

    def output_shape(self) -> tuple:
        """
        Shape of the output of one example: (out_height, out_width, n_filters).
        """
        h, w, _ = self.input_shape()
        pad_h, pad_w = self._paddings()
        oh = output_size(h, self.kernel_size, self.stride, pad_h)
        ow = output_size(w, self.kernel_size, self.stride, pad_w)
        return (oh, ow, self.n_filters)

    def forward_propagation(self, input: np.ndarray, training: bool) -> np.ndarray:
        """
        Convolve the kernels over the input.
        """
        self.input = input
        n, _, _, c = input.shape
        pad_h, pad_w = self._paddings()

        # 2. Pad input along height and width axes
        padded = np.pad(input, ((0, 0), pad_h, pad_w, (0, 0)), mode='constant')

        # 3. Extract patches -> (n, oh, ow, k, k, c)
        self.patches = extract_patches(padded, self.kernel_size, self.stride)
        _, oh, ow, k, _, _ = self.patches.shape

        # 4. Reshape windows to 2D -> (n * oh * ow, k * k * c)
        windows_2d = self.patches.reshape(n * oh * ow, k * k * c)

        # 5. Reshape weights to (k * k * c, n_filters), multiply and add biases
        kernels_2d = self.weights.reshape(k * k * c, self.n_filters)
        out_2d = windows_2d @ kernels_2d + self.biases

        # 6. Reshape result to (n, oh, ow, n_filters)
        return out_2d.reshape(n, oh, ow, self.n_filters)

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """
        Compute the gradients, update the kernels and biases, and return the error of the input.
        """
        n, oh, ow, _ = output_error.shape
        _, h, w, c = self.input.shape
        k = self.kernel_size
        s = self.stride
        pad_h, pad_w = self._paddings()

        E = output_error.reshape(n * oh * ow, self.n_filters)

        windows_2d = self.patches.reshape(n * oh * ow, k * k * c)
        weights_error = (windows_2d.T @ E).reshape(self.weights.shape)

        bias_error = np.sum(E, axis=0, keepdims=True)

        kernels_2d = self.weights.reshape(k * k * c, self.n_filters)
        windows_error = (E @ kernels_2d.T).reshape(n, oh, ow, k, k, c)

        padded_h = h + pad_h[0] + pad_h[1]
        padded_w = w + pad_w[0] + pad_w[1]
        padded_input_error = np.zeros((n, padded_h, padded_w, c), dtype=output_error.dtype)

        for i in range(k):
            for j in range(k):
                padded_input_error[:, i:i + s * oh:s, j:j + s * ow:s, :] += windows_error[:, :, :, i, j, :]

        h_end = padded_h - pad_h[1] if pad_h[1] > 0 else padded_h
        w_end = padded_w - pad_w[1] if pad_w[1] > 0 else padded_w
        input_error = padded_input_error[:, pad_h[0]:h_end, pad_w[0]:w_end, :]

        self.weights = self.w_opt.update(self.weights, weights_error)
        self.biases = self.b_opt.update(self.biases, bias_error)

        return input_error


class Flatten(Layer):
    """
    Reshape (n_examples, height, width, channels) into (n_examples, height * width * channels),
    so that a DenseLayer can follow the convolutional part.
    """

    def __init__(self, input_shape: tuple = None):
        super().__init__()
        self._input_shape = input_shape

    def parameters(self) -> int:
        return 0

    def output_shape(self) -> tuple:
        """(height * width * channels,)"""
        return (int(np.prod(self.input_shape())),)

    def forward_propagation(self, input: np.ndarray, training: bool) -> np.ndarray:
        """Reshape to (n_examples, height * width * channels)."""
        n = input.shape[0]
        return input.reshape(n, -1)

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """Reshape the error back to (n_examples, height, width, channels)."""
        n = output_error.shape[0]
        return output_error.reshape((n,) + self.input_shape())


class MaxPooling2D(Layer):
    """
    2D max pooling layer. Reduces spatial dimensions by taking the maximum over windows.
    """

    def __init__(self, pool_size: int = 2, stride: int = None, input_shape: tuple = None):
        super().__init__()
        self.pool_size = pool_size
        self.stride = stride if stride is not None else pool_size
        self._input_shape = input_shape

        self.input = None
        self.max_indices = None

    def parameters(self) -> int:
        return 0

    def output_shape(self) -> tuple:
        h, w, c = self.input_shape()
        oh = output_size(h, self.pool_size, self.stride, (0, 0))
        ow = output_size(w, self.pool_size, self.stride, (0, 0))
        return (oh, ow, c)

    def forward_propagation(self, input: np.ndarray, training: bool) -> np.ndarray:
        self.input = input
        n, _, _, c = input.shape
        p = self.pool_size

        patches = extract_patches(input, p, self.stride)
        _, oh, ow, _, _, _ = patches.shape

        windows_flat = patches.reshape(n, oh, ow, p * p, c)

        self.max_indices = np.argmax(windows_flat, axis=3)
        return np.max(windows_flat, axis=3)

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        n, oh, ow, c = output_error.shape
        p = self.pool_size
        s = self.stride

        windows_error = np.zeros((n, oh, ow, p * p, c), dtype=output_error.dtype)
        n_idx, oh_idx, ow_idx, c_idx = np.meshgrid(
            np.arange(n), np.arange(oh), np.arange(ow), np.arange(c), indexing='ij'
        )
        windows_error[n_idx, oh_idx, ow_idx, self.max_indices, c_idx] = output_error
        windows_error = windows_error.reshape(n, oh, ow, p, p, c)

        input_error = np.zeros_like(self.input, dtype=output_error.dtype)
        for i in range(p):
            for j in range(p):
                input_error[:, i:i + s * oh:s, j:j + s * ow:s, :] += windows_error[:, :, :, i, j, :]

        return input_error