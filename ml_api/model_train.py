import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# === Load and Prepare Data ===
df = pd.read_csv("data/e_tongue.csv")
X = df.drop(columns=['Label'])
y = df['Label']

# === Normalize Features ===
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# === Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1,1)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1,1)

# === Define Neural Network ===
class WaterQualityNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.model(x)

# === Initialize Model, Loss (with class weights), Optimizer ===
pos_weight = torch.tensor([y_train.value_counts()[0] / y_train.value_counts()[1]])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
model = WaterQualityNN(input_dim=X_train.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# === Training Loop ===
print("Training started...")
for epoch in range(50):
    model.train()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)

    preds = (torch.sigmoid(outputs) > 0.5).float()
    acc = (preds == y_train_tensor).float().mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 5 == 0:
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_tensor)
            test_loss = criterion(test_outputs, y_test_tensor)
            test_preds = (torch.sigmoid(test_outputs) > 0.5).float()
            test_acc = (test_preds == y_test_tensor).float().mean()
        print(f"Epoch {epoch+1} - Train Loss: {loss.item():.4f}, Train Acc: {acc:.4f}, "
              f"Val Loss: {test_loss.item():.4f}, Val Acc: {test_acc:.4f}")

# === Save Model and Scaler ===
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/model.pth")
joblib.dump(scaler, "models/scaler.pkl")
print("✅ Model and scaler saved successfully.")
