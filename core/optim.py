import numpy as np


class GD:
    def __init__(self, parameters, lr=0.01):
        self.parameters = parameters
        self.lr = lr

    def step(self):
        for p in self.parameters:
            if p.requires_grad and p.grad is not None:
                p.data -= self.lr * p.grad

    def zero_grad(self):
        for p in self.parameters:
            if p.requires_grad:
                p.grad = np.zeros_like(p.data)


class SGD:
    def __init__(self, parameters, lr=0.01, momentum=0.0):
        self.parameters = parameters
        self.lr = lr
        self.momentum = momentum
        self._velocity = {}
        for i, p in enumerate(self.parameters):
            if p.requires_grad:
                self._velocity[i] = np.zeros_like(p.data)

    def step(self):
        for i, p in enumerate(self.parameters):
            if p.requires_grad and p.grad is not None:
                if self.momentum > 0:
                    self._velocity[i] = self.momentum * self._velocity[i] - self.lr * p.grad
                    p.data += self._velocity[i]
                else:
                    p.data -= self.lr * p.grad

    def zero_grad(self):
        for p in self.parameters:
            if p.requires_grad:
                p.grad = np.zeros_like(p.data)