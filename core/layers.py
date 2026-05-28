import numpy as np
from .tensor import Tensor


class Linear:
    def __init__(self, in_features, out_features):
        self.W = Tensor.xavier_uniform(in_features, out_features)
        self.W.requires_grad = True
        self.b = Tensor.zeros((1, out_features))
        self.b.requires_grad = True

    def forward(self, x):
        return x @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]

    def train(self):
        pass

    def eval(self):
        pass


class ReLU:
    def __init__(self):
        pass

    def forward(self, x):
        mask = (x.data > 0).astype(np.float32)
        out = Tensor(x.data * mask, requires_grad=x.requires_grad)
        if x.requires_grad:
            def backward_relu(grad):
                if x.grad is None:
                    x.grad = np.zeros_like(x.data)
                x.grad += grad.data * mask
            out._backward_fn = backward_relu
            out._prev = [x]
        return out

    def parameters(self):
        return []

    def train(self):
        pass

    def eval(self):
        pass


class Flatten:
    def __init__(self):
        pass

    def forward(self, x):
        input_shape = x.data.shape
        batch_size = input_shape[0]
        out = Tensor(x.data.reshape(batch_size, -1), requires_grad=x.requires_grad)
        if x.requires_grad:
            def backward_flatten(grad):
                if x.grad is None:
                    x.grad = np.zeros_like(x.data)
                x.grad += grad.data.reshape(input_shape)
            out._backward_fn = backward_flatten
            out._prev = [x]
        return out

    def parameters(self):
        return []

    def train(self):
        pass

    def eval(self):
        pass


class Conv2d:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)

        kh, kw = self.kernel_size
        self.W = Tensor.xavier_uniform_4d(out_channels, in_channels, kh, kw)
        self.W.requires_grad = True
        self.b = Tensor.zeros((out_channels,))
        self.b.requires_grad = True

    def forward(self, x):
        N, C, H, W = x.data.shape
        ph, pw = self.padding
        sh, sw = self.stride
        kh, kw = self.kernel_size

        H_out = (H + 2 * ph - kh) // sh + 1
        W_out = (W + 2 * pw - kw) // sw + 1

        x_padded = np.pad(x.data, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode='constant')
        cols = _im2col(x_padded, kh, kw, sh, sw)
        W_flat = self.W.data.reshape(self.out_channels, -1)

        out = cols @ W_flat.T
        out = out.reshape(N, H_out, W_out, self.out_channels).transpose(0, 3, 1, 2)
        out = out + self.b.data.reshape(1, -1, 1, 1)

        result = Tensor(out, requires_grad=x.requires_grad)

        if x.requires_grad:
            W_ref = self.W
            b_ref = self.b

            def backward_conv(grad):
                grad_data = grad.data
                N_g, C_g, H_out_g, W_out_g = grad_data.shape

                grad_flat = grad_data.transpose(0, 2, 3, 1).reshape(-1, C_g)

                dW = (grad_flat.T @ cols).reshape(W_ref.data.shape)
                db = grad_data.sum(axis=(0, 2, 3))

                if W_ref.requires_grad:
                    if W_ref.grad is None:
                        W_ref.grad = np.zeros_like(W_ref.data)
                    W_ref.grad += dW

                if b_ref.requires_grad:
                    if b_ref.grad is None:
                        b_ref.grad = np.zeros_like(b_ref.data)
                    b_ref.grad += db

                dcol = grad_flat @ W_flat
                dx_padded = _col2im(dcol, N, C, H + 2 * ph, W + 2 * pw, kh, kw, sh, sw)

                if ph > 0 or pw > 0:
                    dx = dx_padded[:, :, ph:-ph if ph > 0 else None, pw:-pw if pw > 0 else None]
                else:
                    dx = dx_padded

                if x.grad is None:
                    x.grad = np.zeros_like(x.data)
                x.grad += dx

            result._backward_fn = backward_conv
            result._prev = [x]

        return result

    def parameters(self):
        return [self.W, self.b]

    def train(self):
        pass

    def eval(self):
        pass


class MaxPool2d:
    def __init__(self, kernel_size, stride=None):
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if stride is not None else self.kernel_size
        if isinstance(self.stride, int):
            self.stride = (self.stride, self.stride)

    def forward(self, x):
        N, C, H, W = x.data.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride

        H_out = (H - kh) // sh + 1
        W_out = (W - kw) // sw + 1

        shape = (N, C, H_out, W_out, kh, kw)
        strides = (x.data.strides[0], x.data.strides[1],
                   x.data.strides[2] * sh, x.data.strides[3] * sw,
                   x.data.strides[2], x.data.strides[3])

        patches = np.lib.stride_tricks.as_strided(
            x.data, shape=shape, strides=strides, writeable=False
        )
        patches_flat = patches.reshape(N, C, H_out, W_out, -1)

        out = patches_flat.max(axis=-1)
        argmax_flat = patches_flat.argmax(axis=-1)
        argmax_h = argmax_flat // kw
        argmax_w = argmax_flat % kw

        result = Tensor(out, requires_grad=x.requires_grad)

        if x.requires_grad:
            def backward_pool(grad):
                if x.grad is None:
                    x.grad = np.zeros_like(x.data)

                n_idx = np.arange(N)[:, None, None, None]
                c_idx = np.arange(C)[None, :, None, None]
                h_idx = np.arange(H_out)[None, None, :, None] * sh + argmax_h
                w_idx = np.arange(W_out)[None, None, None, :] * sw + argmax_w

                np.add.at(x.grad, (n_idx, c_idx, h_idx, w_idx), grad.data)

            result._backward_fn = backward_pool
            result._prev = [x]

        return result

    def parameters(self):
        return []

    def train(self):
        pass

    def eval(self):
        pass


def _im2col(x, kh, kw, sh, sw):
    N, C, H, W = x.shape
    H_out = (H - kh) // sh + 1
    W_out = (W - kw) // sw + 1

    shape = (N, C, H_out, W_out, kh, kw)
    strides = (x.strides[0], x.strides[1],
               x.strides[2] * sh, x.strides[3] * sw,
               x.strides[2], x.strides[3])

    cols = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    return cols.transpose(0, 2, 3, 1, 4, 5).reshape(N * H_out * W_out, -1)


def _col2im(cols, N, C, H, W, kh, kw, sh, sw):
    H_out = (H - kh) // sh + 1
    W_out = (W - kw) // sw + 1

    cols_reshaped = cols.reshape(N, H_out, W_out, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)
    im = np.zeros((N, C, H, W), dtype=cols.dtype)

    for i in range(kh):
        for j in range(kw):
            i_end = i + H_out * sh
            j_end = j + W_out * sw
            im[:, :, i:i_end:sh, j:j_end:sw] += cols_reshaped[:, :, i, j, :, :]

    return im