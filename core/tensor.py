import numpy as np


class Tensor:
    def __init__(self, data, requires_grad=False):
        if isinstance(data, Tensor):
            self.data = data.data.copy()
            self.grad = data.grad.copy() if data.grad is not None else None
            self.requires_grad = data.requires_grad
        elif isinstance(data, np.ndarray):
            self.data = data
            self.grad = None
            self.requires_grad = requires_grad
        else:
            self.data = np.array(data, dtype=np.float32)
            self.grad = None
            self.requires_grad = requires_grad

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def zero_grad(self):
        if self.requires_grad:
            self.grad = np.zeros_like(self.data)

    def __repr__(self):
        grad_info = ", grad=True" if self.grad is not None else ""
        return f"Tensor({self.data}{grad_info})"

    @staticmethod
    def zeros(shape):
        return Tensor(np.zeros(shape, dtype=np.float32), requires_grad=False)

    @staticmethod
    def zeros_like(tensor):
        return Tensor(np.zeros_like(tensor.data), requires_grad=tensor.requires_grad)

    @staticmethod
    def ones(shape):
        return Tensor(np.ones(shape, dtype=np.float32), requires_grad=False)

    @staticmethod
    def randn(*shape):
        return Tensor(np.random.randn(*shape).astype(np.float32), requires_grad=False)

    @staticmethod
    def xavier_uniform(fan_in, fan_out):
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return Tensor(np.random.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32))

    @staticmethod
    def xavier_uniform_4d(out_channels, in_channels, kh, kw):
        fan_in = in_channels * kh * kw
        fan_out = out_channels * kh * kw
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return Tensor(
            np.random.uniform(-limit, limit, (out_channels, in_channels, kh, kw)).astype(np.float32)
        )

    @staticmethod
    def _should_build_graph(a, b=None):
        if b is not None:
            return a.requires_grad or b.requires_grad
        return a.requires_grad

    def __add__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        result = Tensor(self.data + other.data, requires_grad=self._should_build_graph(self, other))
        if result.requires_grad:
            result._backward_fn = lambda grad: self._backward_add(grad, other)
            result._prev = [self, other]
        return result

    def __radd__(self, other):
        return self.__add__(other)

    def _backward_add(self, grad, other):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            self.grad += _sum_to_shape(grad.data, self.data.shape)
        if other.requires_grad:
            if other.grad is None:
                other.grad = np.zeros_like(other.data)
            other.grad += _sum_to_shape(grad.data, other.data.shape)

    def __sub__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        result = Tensor(self.data - other.data, requires_grad=self._should_build_graph(self, other))
        if result.requires_grad:
            result._backward_fn = lambda grad: self._backward_sub(grad, other)
            result._prev = [self, other]
        return result

    def _backward_sub(self, grad, other):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            self.grad += _sum_to_shape(grad.data, self.data.shape)
        if other.requires_grad:
            if other.grad is None:
                other.grad = np.zeros_like(other.data)
            other.grad -= _sum_to_shape(grad.data, other.data.shape)

    def __mul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        result = Tensor(self.data * other.data, requires_grad=self._should_build_graph(self, other))
        if result.requires_grad:
            result._backward_fn = lambda grad: self._backward_mul(grad, other)
            result._prev = [self, other]
        return result

    def __rmul__(self, other):
        return self.__mul__(other)

    def _backward_mul(self, grad, other):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            self.grad += _sum_to_shape(grad.data * other.data, self.data.shape)
        if other.requires_grad:
            if other.grad is None:
                other.grad = np.zeros_like(other.data)
            other.grad += _sum_to_shape(grad.data * self.data, other.data.shape)

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        result = Tensor(self.data @ other.data, requires_grad=self._should_build_graph(self, other))
        if result.requires_grad:
            result._backward_fn = lambda grad: self._backward_matmul(grad, other)
            result._prev = [self, other]
        return result

    def _backward_matmul(self, grad, other):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            self.grad += grad.data @ other.data.T
        if other.requires_grad:
            if other.grad is None:
                other.grad = np.zeros_like(other.data)
            other.grad += self.data.T @ grad.data

    def __neg__(self):
        result = Tensor(-self.data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._backward_fn = lambda grad: self._backward_neg(grad)
            result._prev = [self]
        return result

    def _backward_neg(self, grad):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            self.grad -= grad.data

    def sum(self, axis=None, keepdims=False):
        result = Tensor(self.data.sum(axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
        if result.requires_grad:
            result._backward_fn = lambda grad: self._backward_sum(grad, axis, keepdims)
            result._prev = [self]
        return result

    def _backward_sum(self, grad, axis, keepdims):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            grad_data = grad.data
            if not keepdims and axis is not None:
                grad_data = np.expand_dims(grad_data, axis=axis)
            self.grad += np.broadcast_to(grad_data, self.data.shape)

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else np.prod([self.data.shape[a] for a in (axis if isinstance(axis, tuple) else (axis,))])
        result = Tensor(self.data.mean(axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
        if result.requires_grad:
            result._backward_fn = lambda grad: self._backward_mean(grad, axis, keepdims, n)
            result._prev = [self]
        return result

    def _backward_mean(self, grad, axis, keepdims, n):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            grad_data = grad.data / n
            if not keepdims and axis is not None:
                grad_data = np.expand_dims(grad_data, axis=axis)
            self.grad += np.broadcast_to(grad_data, self.data.shape)

    def max(self, axis=None, keepdims=False):
        result = Tensor(self.data.max(axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
        result._backward_fn = lambda grad: self._backward_max(grad, axis, keepdims, result)
        result._prev = [self]
        return result

    def _backward_max(self, grad, axis, keepdims, result):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            mask = (self.data == result.data)
            if not keepdims and axis is not None:
                grad_data = np.expand_dims(grad.data, axis=axis)
                mask_sum = mask.sum(axis=axis, keepdims=True)
            else:
                grad_data = grad.data
                mask_sum = mask if keepdims else mask.sum(axis=axis, keepdims=True)
            mask_sum = np.maximum(mask_sum, 1.0)
            self.grad += np.broadcast_to(grad_data, self.data.shape) * (mask / mask_sum)

    def exp(self):
        result = Tensor(np.exp(self.data), requires_grad=self.requires_grad)
        result._backward_fn = lambda grad: self._backward_exp(grad, result)
        result._prev = [self]
        return result

    def _backward_exp(self, grad, exp_result):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            self.grad += grad.data * exp_result.data

    def log(self):
        result = Tensor(np.log(np.maximum(self.data, 1e-12)), requires_grad=self.requires_grad)
        result._backward_fn = lambda grad: self._backward_log(grad)
        result._prev = [self]
        return result

    def _backward_log(self, grad):
        if self.requires_grad:
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            self.grad += grad.data / np.maximum(self.data, 1e-12)

    def backward(self):
        if self.grad is None:
            self.grad = np.ones_like(self.data)
        topo = []
        visited = set()

        def build_topo(t):
            if t not in visited:
                visited.add(t)
                for prev in getattr(t, '_prev', []):
                    build_topo(prev)
                topo.append(t)

        build_topo(self)
        for t in reversed(topo):
            if hasattr(t, '_backward_fn') and t._backward_fn is not None:
                t._backward_fn(Tensor(t.grad))

        for t in topo:
            if t is not self and hasattr(t, '_backward_fn') and t._backward_fn is not None:
                t._backward_fn = None
                t._prev = []


def _sum_to_shape(grad, target_shape):
    if grad.shape == target_shape:
        return grad
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    for i, (gs, ts) in enumerate(zip(grad.shape, target_shape)):
        if gs != ts and ts == 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad