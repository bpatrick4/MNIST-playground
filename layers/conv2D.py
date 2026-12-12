import numpy as np

from layers.layers import Layer


class Conv2D(Layer):

    trainable = True

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0
    ):

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        scale = np.sqrt(
            2.0 /
            (in_channels * kernel_size * kernel_size)
        )

        self.W = (
            np.random.randn(
                out_channels,
                in_channels,
                kernel_size,
                kernel_size
            ) * scale
        )

        self.b = np.zeros(out_channels)

    def _im2col(self, x):

        N, C, H, W = x.shape

        K = self.kernel_size
        S = self.stride
        P = self.padding

        if P > 0:

            x = np.pad(
                x,
                ((0,0),(0,0),(P,P),(P,P))
            )

        H_p = x.shape[2]
        W_p = x.shape[3]

        out_h = (H_p - K) // S + 1
        out_w = (W_p - K) // S + 1

        cols = []

        for i in range(out_h):
            for j in range(out_w):

                patch = x[
                    :,
                    :,
                    i*S:i*S+K,
                    j*S:j*S+K
                ]

                cols.append(
                    patch.reshape(N, -1)
                )

        cols = np.stack(cols, axis=1)

        return cols, out_h, out_w, x

    def forward(self, x, training=False):

        cols, out_h, out_w, x_padded = (
            self._im2col(x)
        )

        if training:
            self.x_shape = x.shape
            self.cols = cols
            self.x_padded = x_padded

        W_col = self.W.reshape(
            self.out_channels,
            -1
        )

        out = cols @ W_col.T

        out += self.b

        out = out.transpose(
            0,
            2,
            1
        )

        out = out.reshape(
            x.shape[0],
            self.out_channels,
            out_h,
            out_w
        )

        return out

    def backward(self, grad):

        N = grad.shape[0]

        grad_flat = grad.reshape(
            N,
            self.out_channels,
            -1
        ).transpose(0,2,1)

        W_col = self.W.reshape(
            self.out_channels,
            -1
        )

        self.dW = np.zeros_like(self.W)

        for n in range(N):

            self.dW += (
                grad_flat[n].T
                @
                self.cols[n]
            ).reshape(
                self.W.shape
            )

        self.db = np.sum(
            grad,
            axis=(0,2,3)
        )

        dx_cols = grad_flat @ W_col

        dx_padded = np.zeros_like(
            self.x_padded
        )

        K = self.kernel_size
        S = self.stride

        _, _, H_p, W_p = (
            self.x_padded.shape
        )

        out_h = grad.shape[2]
        out_w = grad.shape[3]

        idx = 0

        for i in range(out_h):
            for j in range(out_w):

                patch = dx_cols[:,idx]

                patch = patch.reshape(
                    N,
                    self.in_channels,
                    K,
                    K
                )

                dx_padded[
                    :,
                    :,
                    i*S:i*S+K,
                    j*S:j*S+K
                ] += patch

                idx += 1
                P = self.padding

        if P > 0:
            return dx_padded[
                :,
                :,
                P:-P,
                P:-P
            ]

        return dx_padded

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

    def metrics(self):

        grad_norm = (
            float(np.linalg.norm(self.dW))
            if hasattr(self, "dW")
            else 0.0
        )

        return {
            "weight_norm": float(
                np.linalg.norm(self.W)
            ),
            "grad_norm": grad_norm
        }

class BatchNorm2D(Layer):

    trainable = True

    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.9
    ):

        self.eps = eps
        self.momentum = momentum

        self.gamma = np.ones(
            (1, num_features, 1, 1)
        )

        self.beta = np.zeros(
            (1, num_features, 1, 1)
        )

        self.running_mean = np.zeros(
            (1, num_features, 1, 1)
        )

        self.running_var = np.ones(
            (1, num_features, 1, 1)
        )

    def forward(
        self,
        x,
        training=False
    ):

        if training:

            mean = np.mean(
                x,
                axis=(0,2,3),
                keepdims=True
            )

            var = np.var(
                x,
                axis=(0,2,3),
                keepdims=True
            )

            self.running_mean = (
                self.momentum *
                self.running_mean
                +
                (1 - self.momentum)
                * mean
            )

            self.running_var = (
                self.momentum *
                self.running_var
                +
                (1 - self.momentum)
                * var
            )

            self.x = x
            self.mean = mean
            self.var = var

        else:

            mean = self.running_mean
            var = self.running_var

        x_hat = (
            x - mean
        ) / np.sqrt(
            var + self.eps
        )

        if training:
            self.x_hat = x_hat

        return (
            self.gamma * x_hat
            +
            self.beta
        )

    def backward(self, grad):

        N = (
            grad.shape[0]
            *
            grad.shape[2]
            *
            grad.shape[3]
        )

        x_hat = self.x_hat

        self.dgamma = np.sum(
            grad * x_hat,
            axis=(0,2,3),
            keepdims=True
        )

        self.dbeta = np.sum(
            grad,
            axis=(0,2,3),
            keepdims=True
        )

        dx_hat = grad * self.gamma

        sum1 = np.sum(
            dx_hat,
            axis=(0,2,3),
            keepdims=True
        )

        sum2 = np.sum(
            dx_hat * x_hat,
            axis=(0,2,3),
            keepdims=True
        )

        dx = (
            1.0 /
            (
                N *
                np.sqrt(
                    self.var + self.eps
                )
            )
        ) * (
            N * dx_hat
            - sum1
            - x_hat * sum2
        )

        return dx

    def params(self):
        return [
            self.gamma,
            self.beta
        ]

    def grads(self):
        return [
            self.dgamma,
            self.dbeta
        ]

class MaxPool2D(Layer):

    def __init__(
        self,
        kernel_size,
        stride=None
    ):

        self.kernel_size = kernel_size
        self.stride = (
            stride
            if stride is not None
            else kernel_size
        )

    def forward(
        self,
        x,
        training=False
    ):

        self.x_shape = x.shape

        N,C,H,W = x.shape

        K = self.kernel_size
        S = self.stride

        out_h = (
            (H-K)//S
        ) + 1

        out_w = (
            (W-K)//S
        ) + 1

        out = np.zeros(
            (N,C,out_h,out_w)
        )

        self.max_idx = {}

        for n in range(N):
            for c in range(C):
                for i in range(out_h):
                    for j in range(out_w):

                        h = i*S
                        w = j*S

                        region = x[
                            n,
                            c,
                            h:h+K,
                            w:w+K
                        ]

                        idx = np.argmax(
                            region
                        )

                        out[n,c,i,j] = (
                            region.flat[idx]
                        )

                        self.max_idx[
                            (n,c,i,j)
                        ] = idx

        return out

    def backward(self, grad):

        N,C,H,W = self.x_shape

        K = self.kernel_size
        S = self.stride

        dx = np.zeros(
            self.x_shape
        )

        out_h = grad.shape[2]
        out_w = grad.shape[3]

        for n in range(N):
            for c in range(C):
                for i in range(out_h):
                    for j in range(out_w):

                        idx = self.max_idx[
                            (n,c,i,j)
                        ]

                        r = idx // K
                        col = idx % K

                        dx[
                            n,
                            c,
                            i*S + r,
                            j*S + col
                        ] += grad[
                            n,
                            c,
                            i,
                            j
                        ]

        return dx