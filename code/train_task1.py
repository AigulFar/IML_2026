import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.utils.data import TensorDataset
from torch import optim
import random, numpy as np, torch
from submission_helper import save_task1_model



class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1, stride=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, stride=1)
        self.pooling = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)
        self.out = nn.Linear(64 * 4 * 4, 2)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pooling(x)
        x = self.relu(self.conv2(x))
        x = self.pooling(x)
        x = self.relu(self.conv3(x))
        x = self.pooling(x)
        x = x.view(x.size(0), -1)
        output = self.out(x)
        return output


def train(model, loaders, optimizer, criterion, num_epochs, device):
    model.train()
    total_step = len(loaders['train'])

    for epoch in range(num_epochs):
        running_loss = 0.0
        for i, (images, labels) in enumerate(loaders['train']):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (i + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{total_step}], Loss: {loss.item():.4f}')

        avg_loss = running_loss / total_step
        print(f'Epoch [{epoch+1}/{num_epochs}] Average Loss: {avg_loss:.4f}')

def test(model, loaders, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loaders['test']:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print(f'Test Accuracy: {accuracy:.4f} ({correct}/{total})')
    return accuracy


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_data = np.load("../datasets/train_data.npz")
    X_train, y_train = train_data["X"], train_data["y"]  # X: uint8 in [0, 255]
    test_data = np.load("../datasets/test_data_public.npz")
    X_test, y_test = test_data["X"], test_data["y"]

    X_train = np.transpose(X_train, (0, 3, 1, 2))
    X_test = np.transpose(X_test, (0, 3, 1, 2))

    X_train_tensor = torch.from_numpy(X_train).float() / 255.0
    X_test_tensor = torch.from_numpy(X_test).float() / 255.0

    y_train_tensor = torch.from_numpy(y_train).long()
    y_test_tensor = torch.from_numpy(y_test).long()

    X_train_tensor = X_train_tensor.to(device)
    y_train_tensor = y_train_tensor.to(device)
    X_test_tensor = X_test_tensor.to(device)
    y_test_tensor = y_test_tensor.to(device)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    loaders = {
        'train': DataLoader(train_dataset, batch_size=100, shuffle=True, num_workers=1),

        'test': DataLoader(test_dataset, batch_size=100, shuffle=True, num_workers=1),
    }

    cnn = CNN().to(device)
    loss_func = nn.CrossEntropyLoss()
    optimizer = optim.Adam(cnn.parameters(), lr=0.01)

    num_epochs = 10

    train(cnn, loaders, optimizer, loss_func, num_epochs, device)

    test(cnn, loaders, device)

    save_task1_model(cnn, "../task1_model.pkl")

