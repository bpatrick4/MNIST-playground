import numpy as np
from utils.dataset_utils import train_sets_cnn, dataset_inputs
from utils.optimizer import SGD, Adam
from models.models import train_model, cnn, cnn_advanced

X_train_cnn, Y_train_onehot, X_val_cnn1, Y_val_onehot1 = train_sets_cnn ###### val not set up yet
Y_train = np.argmax(Y_train_onehot, axis=1)
Y_val = np.argmax(Y_val_onehot1, axis=1)
train_imgs, val_imgs, _, _ = dataset_inputs
model = cnn_advanced

#training inputs
epochs = 2 ** 2         # range(2, 4)
batch_size = 2 ** 7     # range(5, 9) number of images per update
learning_rate = 0.003   # range(0.001, 0.010)
l2_lambda = 0.003       # range(0.001, 0.005)

# optimizer 
optimizer = Adam(lr=learning_rate) # Adam | SGD

train_model(model, epochs, batch_size, optimizer, X_train_cnn, Y_train)

# save model weights
model.save(f"weights\weights_cnn\e{epochs}\{optimizer.type}_batchsize-{batch_size}")
print(f"weights saved: weights\weights_cnn\e{epochs}\{optimizer.type}_batchsize-{batch_size}")