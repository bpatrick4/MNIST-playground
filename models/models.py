import numpy as np
from utils.mnist_utils import Mnist
from layers.layers import Dense, ReLU, Dropout, Flatten, SoftmaxCrossEntropy
from layers.conv2D import Conv2D, BatchNorm2D, MaxPool2D

class Sequential:

    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x, training=False):

        for layer in self.layers:
            x = layer.forward(
                x,
                training=training
            )

        return x

    def backward(self, grad):

        for layer in reversed(self.layers):
            grad = layer.backward(grad)

        return grad

    def params(self):

        params = []

        for layer in self.layers:
            params.extend(
                layer.params()
            )

        return params

    def grads(self):

        grads = []

        for layer in self.layers:
            grads.extend(
                layer.grads()
            )

        return grads

    def summary(self):

        print("\nModel Summary")
        print("-" * 40)

        for i, layer in enumerate(self.layers):
            print(
                f"{i:02d}: "
                f"{layer.__class__.__name__}"
            )

        print("-" * 40)
    
    def save(self, path):

        params = {}

        idx = 0

        for layer in self.layers:

            for param in layer.params():

                params[f"param_{idx}"] = param
                idx += 1

        np.savez(path, **params)

    def load(self, path):

        weights = np.load(path)

        idx = 0

        for layer in self.layers:

            params = []

            for _ in layer.params():

                params.append(
                    weights[f"param_{idx}"]
                )

                idx += 1

            if params:

                if len(params) == 2:
                    layer.W = params[0]
                    layer.b = params[1]


# train
def train_model(model, epochs, batch_size, optimizer, X_train, Y_train ):
    # training
    criterion = SoftmaxCrossEntropy()

    for epoch in range(epochs):

        epoch_loss = 0.0
        epoch_acc = 0.0

        num_batches = 0

        for X_batch, Y_batch in Mnist.get_batches(
            X_train,
            Y_train,
            batch_size
        ):

            logits = model.forward(
                X_batch,
                training=True
            )

            loss = criterion.forward(
                logits,
                Y_batch
            )

            grad = criterion.backward()

            model.backward(grad)

            optimizer.step(
                model.params(),
                model.grads()
            )

            acc = accuracy(
                logits,
                Y_batch
            )

            epoch_loss += loss
            epoch_acc += acc

            num_batches += 1

        epoch_loss /= num_batches
        epoch_acc /= num_batches

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Acc: {epoch_acc:.4f}"
        )

# validate
def accuracy(logits, labels):

    preds = np.argmax(
        logits,
        axis=1
    )

    return np.mean(
        preds == labels
    )

# models
mlp = Sequential(
    Dense(784, 128),
    ReLU(),

    Dropout(0.2),

    Dense(128, 64),
    ReLU(),

    Dense(64, 10)
)

cnn = Sequential(
    Conv2D(
        1,
        16,
        kernel_size=3,
        padding=1
    ),

    ReLU(),

    #MaxPool2D(2),

    Conv2D(
        16,
        32,
        kernel_size=3,
        padding=1
    ),

    ReLU(),

    #MaxPool2D(2),

    Flatten(),

    Dense(32 * 7 * 7, 128),
    ReLU(),

    Dense(128, 10)
)

cnn_advanced = Sequential(
    Conv2D(1, 16, 3, padding=1),
    BatchNorm2D(16),
    ReLU(),
    MaxPool2D(2),

    Conv2D(16, 32, 3, padding=1),
    BatchNorm2D(32),
    ReLU(),
    MaxPool2D(2),

    Flatten(),

    Dense(32 * 7 * 7, 128),
    ReLU(),

    Dense(128, 10)
)