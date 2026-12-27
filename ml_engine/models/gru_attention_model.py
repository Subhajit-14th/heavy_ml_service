import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


class GRUAttention(nn.Module):
    def __init__(self, input_size, hidden_size=32):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden_size * 2, 1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        gru_out, _ = self.gru(x)  # (batch, seq_len, hidden*2)
        weights = torch.softmax(self.attn(gru_out), dim=1)
        context = torch.sum(weights * gru_out, dim=1)
        context = self.dropout(context)
        return torch.sigmoid(self.fc(context))


def _make_sequences(X_arr, y_arr, seq_len=15):
    xs, ys = [], []
    for i in range(seq_len, len(X_arr)):
        xs.append(X_arr[i - seq_len : i])
        ys.append(y_arr[i])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def train_and_predict_gru_attn(X_train, y_train, X_latest, seq_len=15, epochs=15):
    torch.manual_seed(42)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train.values)
    X_lat_scaled = scaler.transform(X_latest.values)

    X_seq, y_seq = _make_sequences(X_tr_scaled, y_train.values, seq_len=seq_len)
    if len(X_seq) < 30:
        return 0.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GRUAttention(input_size=X_tr_scaled.shape[1]).to(device)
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