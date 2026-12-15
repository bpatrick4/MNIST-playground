import numpy as np
from utils.dataset_utils import train_sets_cnn, dataset_inputs
from optimizers.optimizer import Adam, SGD
from models.models import train_model, CNN, CNN_BN

# training data
X_train_cnn, Y_train_onehot, X_val_cnn1, Y_val_onehot1 = train_sets_cnn ###### val not set up yet
Y_train = np.argmax(Y_train_onehot, axis=1)
Y_val = np.argmax(Y_val_onehot1, axis=1)
train_imgs, val_imgs, _, _ = dataset_inputs

# training inputs
model = CNN_BN
epochs = 2 ** 3         # range(2, 4)
batch_size = 2 ** 4     # range(5, 9) number of images per update
learning_rate = 0.003   # range(0.001, 0.010)

updates_per_epoch = train_imgs / batch_size

# optimizer 
optimizer = Adam(lr=learning_rate) # Adam | SGD

# save file path
save_path = f"weights\weights_cnn\e{epochs}\_{updates_per_epoch}upe_{optimizer.type}_batchsize-{batch_size}_train-{train_imgs}imgs"

# train
print(f'training: {save_path}')
train_model(model, epochs, batch_size, optimizer, X_train_cnn, Y_train, X_val_cnn1, Y_val)

# save model weights
model.save(save_path)
print(f"weights saved: {save_path}")
