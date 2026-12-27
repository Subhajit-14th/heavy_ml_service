import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


class StockLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return torch.sigmoid(self.fc(out))


def _make_sequences(X_arr, y_arr, seq_len=15):
    xs, ys = [], []
    for i in range(seq_len, len(X_arr)):
        xs.append(X_arr[i - seq_len : i])
        ys.append(y_arr[i])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def train_and_predict_lstm(X_train, y_train, X_latest, seq_len=15, epochs=12):
    torch.manual_seed(42)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train.values)
    X_lat_scaled = scaler.transform(X_latest.values)

    X_seq, y_seq = _make_sequences(X_tr_scaled, y_train.values, seq_len=seq_len)
    if len(X_seq) < 30:
        return 0.5  # fallback jodi sequence kom thake

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StockLSTM(input_size=X_tr_scaled.shape[1]).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    X_t = torch.tensor(X_seq).to(device)
    y_t = torch.tensor(y_seq).unsqueeze(1).to(device)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimizer.step()

    # Latest sequence = last (seq_len - 1) rows + current latest_row
    tail = np.vstack([X_tr_scaled[-(seq_len - 1) :], X_lat_scaled])
    X_pred = torch.tensor(tail, dtype=torch.float32).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        prob = float(model(X_pred).cpu().item())
    return prob