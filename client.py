import flwr as fl
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from model import SeverityClassifier, set_parameters, get_parameters
from datautils import load_client_data, GLOBAL_FEATURES
from typing import List

# Define device
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def train(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray, epochs: int, learning_rate: float):
    model.train()

    X_tensor = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
    y_tensor = torch.tensor(y_train, dtype=torch.long).to(DEVICE)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Class weighting to handle imbalance
    class_counts = np.bincount(y_train)
    total_samples = len(y_train)
    num_classes = 4

    weights = []
    for i in range(num_classes):
        if i < len(class_counts) and class_counts[i] > 0:
            weights.append(total_samples / (num_classes * class_counts[i]))
        else:
            weights.append(1.0)

    weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)

    for _ in range(epochs):
        for inputs, targets in loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()


def evaluate(model: nn.Module, X_test: np.ndarray, y_test: np.ndarray):
    """Local evaluation function"""

    model.eval()

    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    y_tensor = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=32)

    total = 0
    correct = 0
    loss_sum = 0.0

    criterion = nn.CrossEntropyLoss(reduction='sum')

    with torch.no_grad():
        for inputs, targets in loader:
            outputs = model(inputs)

            loss_sum += criterion(outputs, targets).item()

            _, predicted = torch.max(outputs.data, 1)

            total += targets.size(0)

            correct += (predicted == targets).sum().item()

    accuracy = correct / total
    loss = loss_sum / total

    return loss, total, accuracy


class ASDClient(fl.client.NumPyClient):

    def __init__(self, cid: str):

        self.cid = cid

        self.X_train, self.X_test, self.y_train, self.y_test = load_client_data(self.cid)

        self.model = SeverityClassifier(input_dim=len(GLOBAL_FEATURES)).to(DEVICE)

    def get_parameters(self, config):

        return get_parameters(self.model)

    def fit(self, parameters, config):

        set_parameters(self.model, parameters)

        epochs = config.get("epochs", 3)

        lr = config.get("learning_rate", 0.001)

        train(self.model, self.X_train, self.y_train, epochs, lr)

        return get_parameters(self.model), len(self.X_train), {}

    def evaluate(self, parameters, config):

        set_parameters(self.model, parameters)

        loss, num_examples, accuracy = evaluate(self.model, self.X_test, self.y_test)

        # 🔥 PRINT ACCURACY
        print(f"\nClient {self.cid} Accuracy: {accuracy*100:.2f}%\n")

        return loss, num_examples, {"accuracy": accuracy}


if __name__ == "__main__":

    import sys

    if len(sys.argv) < 2:

        print("Usage: python client.py [client_id (adolescent/adult/children/young)]")

        sys.exit(1)

    client_id = sys.argv[1]

    fl.client.start_client(

        server_address="127.0.0.1:9090",

        client=ASDClient(cid=client_id),

    )