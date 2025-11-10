import torch
import torch.nn as nn

# -----------------------------
# Define LSTM Model (same as training)
# -----------------------------
class BiasScaleQR_LSTM(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=128, num_layers=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, 14)  # gyro_b(3), accel_b(3), gyro_s(3), accel_s(3), q_scale(1), r_scale(1)

    def forward(self, x, hidden):
        out, hidden = self.lstm(x, hidden)
        pred = self.head(out[:, -1, :])
        return pred, hidden

    def init_hidden(self, batch_size=1, device='cpu'):
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h0, c0)
