import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, dropout=0.25):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        # Causal slicing: future timestep leak hobe na
        out = self.conv(x)[:, :, : x.size(2)]
        out = self.drop(self.relu(out))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class StockTCN(nn.Module):
    def __init__(self, input_size, channels=32):
        super().__init__()
        self.net = nn.Sequential(
            TCNBlock(input_size, channels, kernel_size=3, dilation=1, dropout=0.25),
            TCNBlock(channels, channels, kernel_size=3, dilation=2, dropout=0.25),
            TCNBlock(channels, channels, kernel_size=3, dilation=4, dropout=0.25),
        )
        self.fc = nn.Linear(channels, 1)

    def forward(self, x):
        # x shape: (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.transpose(1, 2)
        out = self.net(x)
        last_step = out[:, :, -1]
        return torch.sigmoid(self.fc(last_step))


def _make_sequences(X_arr, y_arr, seq_len=20):
    xs, ys = [], []
    for i in range(seq_len, len(X_arr)):
        xs.append(X_arr[i - seq_len : i])
        ys.append(y_arr[i])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def train_and_predict_tcn(X_train, y_train, X_latest, seq_len=20, epochs=15):
    torch.manual_seed(42)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train.values)
    X_lat_scaled = scaler.transform(X_latest.values)

    X_seq, y_seq = _make_sequences(X_tr_scaled, y_train.values, seq_len=seq_len)
    if len(X_seq) < 35:
        return 0.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StockTCN(input_size=X_tr_scaled.shape[1]).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=1e-2)

    X_t = torch.tensor(X_seq).to(device)
    y_t = torch.tensor(y_seq).unsqueeze(1).to(device)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimizer.step()

    tail = np.vstack([X_tr_scaled[-(seq_len - 1) :], X_lat_scaled])
    X_pred = torch.tensor(tail, dtype=torch.float32).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        return float(model(X_pred).cpu().item())