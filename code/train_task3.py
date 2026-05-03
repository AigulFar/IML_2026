import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.utils.data import TensorDataset
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import torch.optim as optim
from torch import sigmoid
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import random, numpy as np, torch
from submission_helper import save_task3_model


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 21)
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(21, 1)

    def forward(self, x):
        x = torch.sigmoid(self.hidden(x))
        x = self.dropout(x)
        x = self.output(x)
        return x

def train(model, device, train_loader, optimizer, epoch, loss_func):
    model.train()
    bar = tqdm(train_loader)
    iteration = 0
    overall_loss = 0
    for data, target in bar:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = loss_func(output, target)
        loss.backward()
        optimizer.step()
        iteration += 1
        overall_loss += loss.item()
        bar.set_postfix({"Loss": f"{overall_loss/iteration:.6f}"})


def test(model, device, test_loader, loss_func):
    model.eval()
    test_loss = 0
    all_preds = []
    all_targets = []
    all_probs = []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = loss_func(output, target)
            test_loss += loss.item() * data.size(0)
            prob = torch.sigmoid(output)
            pred = (prob > 0.5).long().view(-1)
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(prob.cpu().numpy().ravel())
            all_preds.extend(pred.cpu().numpy())
    test_loss /= len(test_loader.dataset)
    accuracy = (np.array(all_preds) == np.array(all_targets)).mean()
    print(f"Test loss: {test_loss:.4f}, Accuracy: {accuracy:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_targets, all_preds))
    print("\nClassification Report (Precision, Recall, F1):")
    print(classification_report(all_targets, all_preds, zero_division=0))
    print("ROC‑AUC:", roc_auc_score(all_targets, all_probs))


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    df = pd.read_csv("../datasets/task3_train.csv")
    X_train = df.drop(columns=["anomaly"]).values
    y_train = df["anomaly"].values
    df_test = pd.read_csv("../datasets/task3_test_public.csv")
    X_test = df_test.values

    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42,
                                                      stratify=y_train)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    X_train_tensor = torch.from_numpy(X_train_scaled).float()
    X_val_tensor = torch.from_numpy(X_val_scaled).float()
    X_test_tensor = torch.from_numpy(X_test_scaled).float()

    y_train_tensor = torch.from_numpy(y_train).float().view(-1, 1)
    y_val_tensor = torch.from_numpy(y_val).float().view(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    loaders = {
        'train': DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=1),

        'test': DataLoader(test_dataset, batch_size=32, shuffle=True, num_workers=1),
    }

    model = Net().to(device)
    loss_func = nn.BCEWithLogitsLoss()
    epochs = 20
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

    for epoch in range(1, epochs + 1):
        train(model, device, loaders['train'], optimizer, epoch, loss_func)
        test(model, device, loaders['test'], loss_func)

    save_task3_model(model, "../task3_model.pkl")