import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import copy
from augument_dataset import build_cell_dataset
from pathlib import Path

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size = 3, padding = 1)
        self.norm1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size = 3, padding = 1)
        self.norm2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveMaxPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.1)
        self.output = nn.Linear(64, 10)

    def forward(self, pixels):
        maps = self.conv1(pixels)
        maps = self.norm1(maps)
        maps = self.relu(maps)
        maps = self.pool(maps)

        maps = self.conv2(maps)
        maps = self.norm2(maps)
        maps = self.relu(maps)
        maps = self.pool(maps)

        maps = self.global_pool(maps)
        maps = self.flatten(maps)
        maps = self.dropout(maps)
        score = self.output(maps)
        return score

def train_one_epoch(model, optimizer, loader, loss_function):
    model.train()
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = loss_function(logits, y_batch)
        loss.backward()
        optimizer.step()

def evaluate(model, test_loader, loss_function):
    model.eval()
    total_loss = 0
    total_correct = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            logits = model(X_batch)
            loss = loss_function(logits, y_batch)
            total_loss += loss.item() * len(X_batch)
            predictions = logits.argmax(dim = 1)
            total_correct += (predictions == y_batch).sum().item()
    return total_loss / len(test_loader.dataset), total_correct / len(test_loader.dataset)

def train_model(X_train, y_train, X_val, y_val):
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size = 64, shuffle = True)
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size = 64, shuffle = True)
    loss_function = nn.CrossEntropyLoss()

    model = CNN()
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.003, weight_decay = 0.001)
    best_epoch = 0
    best_loss = float("inf")
    best_accuracy = 0
    best_weights = None
    patience = 30

    for epoch in range(1, 201):
        train_one_epoch(model, optimizer, train_loader, loss_function)

        train_loss, train_accuracy = evaluate(model, train_loader, loss_function)
        validation_loss, validation_accuracy = evaluate(model, val_loader, loss_function)
        if epoch % 5 == 0:
            print(f"Epoch {epoch}: train_loss={train_loss}, train_accuracy={train_accuracy},",
                  f"validation_loss={validation_loss}, validation_accuracy={validation_accuracy}")

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_accuracy = validation_accuracy
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())

        if epoch - best_epoch == patience:
            break

    print(f"Best epoch: {best_epoch}, loss={best_loss}, accuracy={best_accuracy}")
    return best_weights

def main():
    torch.manual_seed(0)
    labels_path = Path(__file__).resolve().parent / "dataset" / "labels.csv"
    boards = pd.read_csv(labels_path)
    train_boards, val_boards = train_test_split(boards, test_size = 0.2, random_state = 42)
    X_train, y_train = build_cell_dataset(train_boards, attempts = 5)
    X_val, y_val = build_cell_dataset(val_boards, attempts = 5)
    best_weights = train_model(X_train, y_train, X_val, y_val)
    weights_path = Path(__file__).resolve().parent / "models" / "best_weights.pt"
    torch.save(best_weights, weights_path)

if __name__ == "__main__":
    main()
