import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np # Added for compatibility with get/set_parameters
from typing import List

# --- IMPORTANT PLACEHOLDER ---
# This is a placeholder value. The actual input dimension is determined by 
# the number of features calculated in data_utils.py (approx. 20-30).
INPUT_DIM = 30 
NUM_CLASSES = 4 # Severity Stages: 1, 2, 3, 4 (Mild to Very Severe)
# -----------------------------

class SeverityClassifier(nn.Module):
    """
    A simple Feed-Forward Neural Network for Severity Stage Classification (4 classes).
    """
    def __init__(self, input_dim=INPUT_DIM, num_classes=NUM_CLASSES):
        super(SeverityClassifier, self).__init__()
        self.layer_1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.layer_2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.layer_out = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.layer_1(x)))
        x = F.relu(self.bn2(self.layer_2(x)))
        x = self.layer_out(x)
        return x

def get_parameters(model: nn.Module) -> List[np.ndarray]:
    """Returns the current model parameters as a list of NumPy arrays."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def set_parameters(model: nn.Module, parameters: List[np.ndarray]):
    """Sets the model parameters from a list of NumPy arrays."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)