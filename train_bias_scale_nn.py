"""
train_bias_scale_nn.py
-----------------------
Train a neural network to estimate IMU bias and scale factor errors
from synthetic drone IMU sequences.
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

np.random.seed(0)
torch.manual_seed(0)

##############################################
# 1. Synthetic Drone Trajectory Simulation
##############################################
def simulate_3d_motion(T=60, dt=0.01):
    t = np.arange(0, T, dt)
    n = len(t)
    x = 10 * np.sin(0.2 * t)
    y = 10 * np.cos(0.25 * t)
    z = 2 * np.sin(0.1 * t)
    vx, vy, vz = np.gradient(x, dt), np.gradient(y, dt), np.gradient(z, dt)
    ax, ay, az = np.gradient(vx, dt), np.gradient(vy, dt), np.gradient(vz, dt)
    pos, vel, acc = np.vstack([x, y, z]).T, np.vstack([vx, vy, vz]).T, np.vstack([ax, ay, az]).T

    yaw = 0.4 * np.sin(0.05 * t)
    pitch = 0.3 * np.sin(0.07 * t)
    roll = 0.2 * np.sin(0.09 * t)
    quats = R.from_euler('zyx', np.vstack([yaw, pitch, roll]).T).as_quat()

    omega = np.zeros((n, 3))
    for i in range(1, n):
        R1, R2 = R.from_quat(quats[i-1]), R.from_quat(quats[i])
        Rdelta = R2.as_matrix() @ R1.as_matrix().T
        ang = R.from_matrix(Rdelta).as_rotvec() / dt
        omega[i] = R2.as_matrix().T @ ang
    omega[0] = omega[1]
    return t, pos, vel, acc, quats, omega

def world_to_body(acc_world, quat, g=np.array([0,0,-9.81])):
    Rbw = R.from_quat(quat).as_matrix()
    return Rbw.T @ (acc_world - g)

##############################################
# 2. Generate Synthetic IMU Dataset
##############################################
def generate_dataset(T=60, dt=0.01):
    t, pos, vel, acc_world, quats, omega = simulate_3d_motion(T, dt)
    n = len(t)
    acc_body = np.array([world_to_body(acc_world[i], quats[i]) for i in range(n)])

    # Create time-varying biases and scale factors (slow drift)
    gyro_bias = 0.02 * np.vstack([np.sin(0.02*t), np.cos(0.03*t), 0.5*np.sin(0.025*t)]).T
    accel_bias = 0.05 * np.vstack([0.5*np.sin(0.015*t), np.cos(0.02*t), 0.3*np.sin(0.017*t)]).T
    gyro_scale = 0.01 * np.vstack([np.sin(0.03*t), np.cos(0.025*t), np.sin(0.02*t)]).T
    accel_scale = 0.02 * np.vstack([np.cos(0.018*t), np.sin(0.023*t), np.cos(0.02*t)]).T

    # Apply bias + scale + noise
    imu = np.zeros((n, 6))
    for i in range(n):
        acc_meas = (1 + accel_scale[i]) * acc_body[i] + accel_bias[i] + np.random.randn(3)*0.05
        gyro_meas = (1 + gyro_scale[i]) * omega[i] + gyro_bias[i] + np.random.randn(3)*0.005
        imu[i,:3] = acc_meas
        imu[i,3:] = gyro_meas

    labels = np.hstack([gyro_bias, accel_bias, gyro_scale, accel_scale])
    return imu, labels, t

imu, labels, t = generate_dataset(T=80, dt=0.01)
print(f"Dataset size: {imu.shape[0]} samples")

##############################################
# 3. Prepare Sliding Window Training Data
##############################################
WINDOW = 50
X, Y = [], []
for i in range(WINDOW, len(imu)):
    X.append(imu[i-WINDOW:i].flatten())
    Y.append(labels[i])
X = np.array(X, np.float32)
Y = np.array(Y, np.float32)

split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
Y_train, Y_val = Y[:split], Y[split:]

train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train))
val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val))
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=256)

##############################################
# 4. Define Neural Network
##############################################
class BiasScaleNet(nn.Module):
    def __init__(self, window, in_dim=6, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window*in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),
            nn.Linear(hidden//2, 12)
        )
    def forward(self, x): return self.net(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BiasScaleNet(WINDOW).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

##############################################
# 5. Training Loop
##############################################
EPOCHS = 25
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        loss = loss_fn(pred, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        total_loss += loss.item() * xb.size(0)
    train_loss = total_loss / len(train_ds)

    # Validation
    model.eval()
    with torch.no_grad():
        val_loss = sum(loss_fn(model(xb.to(device)), yb.to(device)).item() * xb.size(0) 
                       for xb, yb in val_loader) / len(val_ds)
    print(f"Epoch {epoch+1}/{EPOCHS} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

##############################################
# 6. Evaluate
##############################################
model.eval()
with torch.no_grad():
    Y_pred = model(torch.from_numpy(X_val).to(device)).cpu().numpy()

def plot_param(true, pred, title, idxs):
    plt.figure(figsize=(10,4))
    for i, idx in enumerate(idxs):
        plt.plot(true[:, idx], label=f"True {i}")
        plt.plot(pred[:, idx], '--', label=f"Pred {i}")
    plt.title(title)
    plt.legend()
    plt.show()

plot_param(Y_val, Y_pred, "Gyro Bias", [0,1,2])
plot_param(Y_val, Y_pred, "Accel Bias", [3,4,5])
plot_param(Y_val, Y_pred, "Gyro Scale", [6,7,8])
plot_param(Y_val, Y_pred, "Accel Scale", [9,10,11])

##############################################
# 7. Save Trained Model
##############################################
torch.save(model.state_dict(), "bias_scale_net.pt")
print("✅ Model saved as bias_scale_net.pt")
