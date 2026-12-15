import numpy as np
from utils.dataset_utils import test_sets_cnn
from models.models import test_model, confusion_matrix, CNN, CNN_BN

# datasets
X_test_small_cnn, Y_test_small_raw = test_sets_cnn
load_path = f'weights\weights_cnn\e8\_468.75upe_adam_batchsize-64_train-30000imgs.npz'

# model 
model = CNN_BN

# load model weights
model.load(load_path)

# validate for accuracy on stored weights
acc, logits = test_model(model, X_test_small_cnn, Y_test_small_raw)
print('Test set accuracy:', acc)

# predictions for confusion matrix
preds = np.argmax(logits, axis=1)

# visualize accuracy via confusion matrix
conmat = confusion_matrix(Y_test_small_raw, preds)
print(f"confusion matrix:\n{conmat}")
