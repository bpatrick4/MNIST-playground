import numpy as np

class Layer:
    trainable = False

    def forward(self, x, training=False):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

    def params(self):
        return []

    def grads(self):
        return []

    def metrics(self):
        return {}

class Dense(Layer):
    trainable = True

    def __init__(self, in_features, out_features):
        scale = np.sqrt(2.0 / in_features)

        self.W = np.random.randn(
            in_features,
            out_features
        ) * scale

        self.b = np.zeros(out_features)

    def forward(self, x, training=False):
        if training:
            self.x = x

        return x @ self.W + self.b

    def backward(self, grad):
        self.dW = self.x.T @ grad
        self.db = np.sum(grad, axis=0)

        return grad @ self.W.T

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

    def metrics(self):
        return {
            "weight_norm": float(np.linalg.norm(self.W)),
            "grad_norm": float(np.linalg.norm(self.dW))
        }

class ReLU(Layer):

    def forward(self, x, training=False):
        if training:
            self.mask = x > 0

        return np.maximum(x, 0)

    def backward(self, grad):
        return grad * self.mask

class Dropout(Layer):

    def __init__(self, p=0.2):
        self.p = p

    def forward(self, x, training=False):

        if not training or self.p == 0:
            return x

        keep = 1.0 - self.p

        self.mask = (
            np.random.rand(*x.shape) < keep
        ) / keep
        
        return x * self.mask

    def backward(self, grad):
        
        if not hasattr(self, "mask"):
            return grad

        return grad * self.mask

class Flatten(Layer):

    def forward(self, x, training=False):

        if training:
            self.shape = x.shape

        return x.reshape(x.shape[0], -1)

    def backward(self, grad):
        return grad.reshape(self.shape)

class SoftmaxCrossEntropy:

    def forward(self, logits, labels):
       logits = logits - np.max(
           logits,
           axis=1,
           keepdims=True
           )

       exp = np.exp(logits)

       self.probs = exp / np.sum(
           exp,
           axis=1,
           keepdims=True
           )
       
       self.labels = labels
       
       N = logits.shape[0]
       
       loss = -np.log(
           self.probs[
               np.arange(N),
               labels] + 1e-8).mean()
       
       return loss

    def backward(self):
       N = self.probs.shape[0]
       grad = self.probs.copy()
       grad[np.arange(N), self.labels] -= 1
       
       return grad / N