import numpy as np
from utils.dataset_utils import test_sets_mlp
from models.models import test_model, confusion_matrix, MLP

# datasets
X_test_raw, Y_test_raw = test_sets_mlp
load_path = f'weights\weights_mlp\e8\_843.75upe_adam_batchsize-64_train-54000imgs.npz'

# model 
model = MLP

# load model weights
model.load(load_path)

# validate for accuracy on stored weights
acc, logits = test_model(model, X_test_raw, Y_test_raw)
print('Test set accuracy:', acc)

# predictions for confusion matrix
preds = np.argmax(logits, axis=1)

# visualize accuracy via confusion matrix
conmat = confusion_matrix(Y_test_raw, preds)
print(f"confusion matrix:\n{conmat}")
