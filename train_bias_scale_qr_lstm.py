#!/usr/bin/env python3
"""
train_bias_scale_qr_lstm.py
-----------------------------------
Train an LSTM to estimate:
 - gyro bias (3)
 - accel bias (3)
 - gyro scale (3)
 - accel scale (3)
 - process noise scale q (1)
 - measurement noise scale r (1)

from synthetic IMU data.

Outputs model: bias_scale_qr_lstm.pt
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

np.random.seed(0)
torch.manual_seed(0)

############################################
# 1. Synthetic Motion Model
############################################
def simulate_3d_motion(T=40, dt=0.01):
    t = np.arange(0, T, dt)
    n = len(t)
    x = 8*np.sin(0.18*t)
    y = 8*np.cos(0.14*t)
    z = 2*np.sin(0.07*t)
    vx, vy, vz = np.gradient(x, dt), np.gradient(y, dt), np.gradient(z, dt)
    ax, ay, az = np.gradient(vx, dt), np.gradient(vy, dt), np.gradient(vz, dt)
    pos, vel, acc = np.vstack([x,y,z]).T, np.vstack([vx,vy,vz]).T, np.vstack([ax,ay,az]).T
    yaw = 0.4*np.sin(0.05*t)
    pitch = 0.3*np.sin(0.07*t)
    roll = 0.2*np.sin(0.09*t)
    quats = R.from_euler('zyx', np.vstack([yaw,pitch,roll]).T).as_quat()
    omega = np.zeros((n,3))
    for i in range(1,n):
        R1 = R.from_quat(quats[i-1]).as_matrix()
        R2 = R.from_quat(quats[i]).as_matrix()
        Rdelta = R2 @ R1.T
        omega[i] = R2.T @ (R.from_matrix(Rdelta).as_rotvec() / dt)
    omega[0] = omega[1]
    return t, pos, vel, acc, quats, omega

def world_to_body(acc_world, quat, g=np.array([0,0,-9.81])):
    Rbw = R.from_quat(quat).as_matrix()
    return Rbw.T @ (acc_world - g)

############################################
# 2. Dataset Generator
############################################
def generate_dataset(T=60, dt=0.01):
    t, pos, vel, acc_world, quats, omega = simulate_3d_motion(T, dt)
    n = len(t)
    acc_body = np.array([world_to_body(acc_world[i], quats[i]) for i in range(n)])

    gyro_bias = 0.02*np.vstack([np.sin(0.02*t), np.cos(0.03*t), 0.5*np.sin(0.025*t)]).T
    accel_bias = 0.05*np.vstack([0.5*np.sin(0.015*t), np.cos(0.02*t), 0.3*np.sin(0.017*t)]).T
    gyro_scale = 0.01*np.vstack([np.sin(0.03*t), np.cos(0.025*t), np.sin(0.02*t)]).T
    accel_scale = 0.02*np.vstack([np.cos(0.018*t), np.sin(0.023*t), np.cos(0.02*t)]).T
    q_scale = 0.2*(0.5+0.5*np.sin(0.008*t))
    r_scale = 0.3*(0.5+0.5*np.cos(0.007*t))

    imu = np.zeros((n,6))
    for i in range(n):
        imu[i,:3] = (1+accel_scale[i])*acc_body[i] + accel_bias[i] + np.random.randn(3)*0.05*(1+q_scale[i])
        imu[i,3:] = (1+gyro_scale[i])*omega[i] + gyro_bias[i] + np.random.randn(3)*0.005*(1+q_scale[i])

    labels = np.hstack([gyro_bias, accel_bias, gyro_scale, accel_scale, q_scale[:,None], r_scale[:,None]])
    return imu.astype(np.float32), labels.astype(np.float32), t

imu, labels, t = generate_dataset()
print(f"Dataset: {imu.shape}, Labels: {labels.shape}")

############################################
# 3. Prepare Windowed Data
############################################
WINDOW = 50
X, Y = [], []
for i in range(WINDOW, len(imu)):
    X.append(imu[i-WINDOW:i])
    Y.append(labels[i])
X, Y = np.array(X, np.float32), np.array(Y, np.float32)
print("Prepared windows:", X.shape, Y.shape)

split = int(0.8*len(X))
train_ds = TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split]))
val_ds = TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:]))
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=128)

############################################
# 4. Define LSTM Model
############################################
class BiasScaleQR_LSTM(nn.Module):
    def __init__(self, in_dim=6, hidden=128, layers=2, out_dim=14):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),
            nn.Linear(hidden//2, out_dim)
        )
    def forward(self, x):
        # x: [B, T, 6]
        _, (h_n, _) = self.lstm(x)
        out = self.head(h_n[-1])  # last layer hidden state
        return out

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BiasScaleQR_LSTM().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
crit = nn.MSELoss(reduction='none')

############################################
# 5. Weighted Loss Training Loop
############################################
weights = np.array(
    [1/(0.02**2)]*3 + [1/(0.05**2)]*3 + [1/(0.01**2)]*3 + [1/(0.02**2)]*3 + [1/(0.1**2), 1/(0.2**2)],
    dtype=np.float32
)
weights_t = torch.tensor(weights, device=device)

EPOCHS = 30
for ep in range(EPOCHS):
    model.train()
    tr_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        loss = (crit(pred, yb) * weights_t).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        tr_loss += loss.item()*xb.size(0)
    tr_loss /= len(train_ds)

    # val
    model.eval()
    with torch.no_grad():
        val_loss = 0
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            val_loss += ((crit(model(xb), yb)*weights_t).mean().item()*xb.size(0)))
        val_loss /= len(val_ds)
    print(f"Epoch {ep+1:02d}: Train={tr_loss:.6e}  Val={val_loss:.6e}")

torch.save(model.state_dict(), "bias_scale_qr_lstm.pt")
print("✅ Saved model: bias_scale_qr_lstm.pt")

############################################
# 6. Evaluate & Plot
############################################
model.eval()
with torch.no_grad():
    preds = model(torch.from_numpy(X[split:]).to(device)).cpu().numpy()

names = ['g_bx','g_by','g_bz','a_bx','a_by','a_bz',
         'g_sx','g_sy','g_sz','a_sx','a_sy','a_sz','q','r']

def plot_param(y_true, y_pred, idxs, title):
    plt.figure(figsize=(10,3))
    for i in idxs:
        plt.plot(y_true[:,i], label=f"{names[i]} true")
        plt.plot(y_pred[:,i], '--', label=f"{names[i]} pred")
    plt.title(title)
    plt.legend(fontsize='small')
    plt.tight_layout()
    plt.show()

plot_param(Y[split:], preds, [0,1,2], "Gyro Bias")
plot_param(Y[split:], preds, [3,4,5], "Accel Bias")
plot_param(Y[split:], preds, [6,7,8], "Gyro Scale")
plot_param(Y[split:], preds, [9,10,11], "Accel Scale")
plot_param(Y[split:], preds, [12,13], "Q/R Scales")

rmse = np.sqrt(np.mean((preds - Y[split:])**2, axis=0))
print("Per-parameter RMSE:")
for n, r in zip(names, rmse):
    print(f"  {n:8s}: {r:.6f}")
