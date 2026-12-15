import numpy as np
from utils.dataset_utils import train_sets_mlp, dataset_inputs
from optimizers.optimizer import Adam, SGD
from models.models import train_model, MLP

# training data
X_train, X_val_raw, Y_train_onehot, Y_val_onehot = train_sets_mlp ###### val not set up yet
Y_train = np.argmax(Y_train_onehot, axis=1)
Y_val = np.argmax(Y_val_onehot, axis=1)
train_imgs, val_imgs, _, _ = dataset_inputs

# training inputs
model = MLP
epochs = 2 ** 3         # range(2, 4)
batch_size = 2 ** 6     # range(5, 9) number of images per update
learning_rate = 0.003   # range(0.001, 0.010)

updates_per_epoch = train_imgs / batch_size

# optimizer 
optimizer = SGD(lr=learning_rate) # Adam | SGD

# save file path
save_path = f"weights\weights_mlp\e{epochs}\_{updates_per_epoch}upe_{optimizer.type}_batchsize-{batch_size}_train-{train_imgs}imgs"

# train
print(f'Model currently training: {save_path}')
train_model(model, epochs, batch_size, optimizer, X_train, Y_train, X_val_raw, Y_val)

# save model weights
model.save(save_path)
print(f"weights saved: {save_path}")
