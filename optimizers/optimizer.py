import numpy as np

class Optimizer:
  def step(self, params, grads):
    raise NotImplementedError

class SGD(Optimizer):
  def __init__(self, lr):
    self.lr = lr
    self.type = "sgd"

  def step(self, params, grads):
    for p, g in zip(params, grads):
      p -= self.lr * g


class Adam(Optimizer):

    def __init__(
        self,
        lr,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8
    ):

        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.t = 0

        self.m = None
        self.v = None
        self.type = "adam"

    def step(self, params, grads):

        if self.m is None:

            self.m = [
                np.zeros_like(p)
                for p in params
            ]

            self.v = [
                np.zeros_like(p)
                for p in params
            ]

        self.t += 1

        for i, (p, g) in enumerate(
            zip(params, grads)
        ):

            self.m[i] = (
                self.beta1 * self.m[i]
                +
                (1.0 - self.beta1) * g
            )

            self.v[i] = (
                self.beta2 * self.v[i]
                +
                (1.0 - self.beta2) * (g * g)
            )

            m_hat = (
                self.m[i]
                /
                (1.0 - self.beta1**self.t)
            )

            v_hat = (
                self.v[i]
                /
                (1.0 - self.beta2**self.t)
            )

            p -= (
                self.lr
                *
                m_hat
                /
                (
                    np.sqrt(v_hat)
                    + self.eps
                )
            )