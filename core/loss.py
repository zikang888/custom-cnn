import numpy as np
from .tensor import Tensor


class CrossEntropyLoss:
    def __init__(self):
        self._probs = None
        self._labels = None

    def forward(self, logits, labels):
        shifted = logits.data - logits.data.max(axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        self._probs = exp_vals / exp_vals.sum(axis=1, keepdims=True)

        N = logits.data.shape[0]
        loss_val = -np.log(np.maximum(self._probs[np.arange(N), labels], 1e-12)).mean()

        result = Tensor(loss_val, requires_grad=True)
        self._labels = labels
        result._backward_fn = lambda grad: self._backward_ce(grad, logits)
        result._prev = [logits]
        return result

    def _backward_ce(self, grad, logits):
        if not logits.requires_grad:
            return
        N = logits.data.shape[0]
        dlogits = self._probs.copy()
        dlogits[np.arange(N), self._labels] -= 1
        dlogits *= (grad.data / N)

        if logits.grad is None:
            logits.grad = np.zeros_like(logits.data)
        logits.grad += dlogits

    def parameters(self):
        return []