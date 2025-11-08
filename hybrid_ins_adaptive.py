"""
hybrid_ins_adaptive.py

3D Inertial Navigation Demo (Drone)
-----------------------------------
- Quaternion-based EKF
- IMU (acc + gyro) + GPS updates
- Neural network predicts:
    • gyro bias (3)
    • accel bias (3)
    • uncertainty scales for Q and R
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import time

np.random.seed(0)
torch.manual_seed(0)

######################################
# 1. Simulate Drone Trajectory & IMU #
######################################
def simulate_3d_traj(T=40, dt=0.02):
    t = np.arange(0, T, dt)
    n = len(t)
    x = 5*np.sin(0.2*t)
    y = 5*np.cos(0.2*t)
    z = 0.5*t
    vx, vy, vz = np.gradient(x, dt), np.gradient(y, dt), np.gradient(z, dt)
    ax, ay, az = np.gradient(vx, dt), np.gradient(vy, dt), np.gradient(vz, dt)
    pos, vel, acc_world = np.vstack([x,y,z]).T, np.vstack([vx,vy,vz]).T, np.vstack([ax,ay,az]).T

    yaw = 0.5*np.sin(0.05*t)
    pitch = 0.3*np.sin(0.07*t)
    roll = 0.2*np.sin(0.09*t)
    quats = R.from_euler('zyx', np.vstack([yaw,pitch,roll]).T).as_quat()
    omega = np.zeros((n,3))
    for i in range(1,n):
        R1, R2 = R.from_quat(quats[i-1]), R.from_quat(quats[i])
        Rdelta = R2.as_matrix() @ R1.as_matrix().T
        ang = R.from_matrix(Rdelta).as_rotvec() / dt
        omega[i] = R2.as_matrix().T @ ang
    omega[0] = omega[1]
    return t, pos, vel, acc_world, quats, omega

def body_acc(acc_world, quat, g=np.array([0,0,-9.81])):
    Rbw = R.from_quat(quat).as_matrix()
    return Rbw.T @ (acc_world - g)

# simulate ground truth
T, dt = 40, 0.02
t, pos_gt, vel_gt, acc_world, quats_gt, omega_gt = simulate_3d_traj(T, dt)
n = len(t)

# true sensor biases
gyro_bias_true = 0.01*np.vstack([np.sin(0.03*t), np.cos(0.02*t), 0.5*np.sin(0.015*t)]).T
accel_bias_true = 0.03*np.vstack([0.5*np.sin(0.025*t), np.cos(0.02*t), 0.3*np.sin(0.018*t)]).T

# noisy IMU
acc_body_true = np.array([body_acc(acc_world[i], quats_gt[i]) for i in range(n)])
imu = np.zeros((n,6))
for i in range(n):
    imu[i,:3] = acc_body_true[i] + accel_bias_true[i] + np.random.randn(3)*0.15
    imu[i,3:] = omega_gt[i] + gyro_bias_true[i] + np.random.randn(3)*0.008

# GPS (noisy)
gps_period = int(1.0/dt)
gps_noise_std = 1.0
gps_pos = pos_gt + np.random.randn(*pos_gt.shape)*gps_noise_std

###############################
# 2. Train Neural Bias Network #
###############################
WINDOW = 50
INPUT_DIM = 8
OUTPUT_DIM = 8

X, Y = [], []
for i in range(WINDOW, n):
    X.append(imu[i-WINDOW:i].flatten())
    gyro_b = gyro_bias_true[i]
    accel_b = accel_bias_true[i]
    qscale, rscale = np.random.randn(2)*0.1  # dummy targets for noise scaling (not supervised)
    Y.append(np.hstack([gyro_b, accel_b, qscale, rscale]))
X, Y = np.array(X, np.float32), np.array(Y, np.float32)
split = int(0.8*len(X))
X_train, X_val = X[:split], X[split:]
Y_train, Y_val = Y[:split], Y[split:]

train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train)), batch_size=128, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val)), batch_size=256)

class BiasNoiseNet(nn.Module):
    def __init__(self, window, in_dim=6, hidden=256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(window*in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),
            nn.Linear(hidden//2, 8)
        )
    def forward(self,x): return self.fc(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BiasNoiseNet(WINDOW).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for epoch in range(15):
    model.train(); loss_sum=0
    for xb,yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        loss = loss_fn(pred[:,:6], yb[:,:6])
        opt.zero_grad(); loss.backward(); opt.step()
        loss_sum += loss.item()*xb.size(0)
    model.eval(); val_loss=0
    with torch.no_grad():
        for xb,yb in val_loader:
            pred = model(xb.to(device))
            val_loss += loss_fn(pred[:,:6], yb.to(device)[:,:6]).item()*xb.size(0)
    print(f"Epoch {epoch:02d} train={loss_sum/len(X_train):.6e} val={val_loss/len(X_val):.6e}")
model.eval()

#########################
# 3. Quaternion EKF     #
#########################
STATE_DIM=10

def quat_mul(q, r):
    v1, w1 = q[:3], q[3]
    v2, w2 = r[:3], r[3]
    v = w1*v2 + w2*v1 + np.cross(v1,v2)
    w = w1*w2 - np.dot(v1,v2)
    return np.hstack([v,w])

def quat_norm(q): return q/np.linalg.norm(q)

def integrate_quat(q, omega, dt):
    theta = np.linalg.norm(omega*dt)
    if theta<1e-8: dq=np.hstack([0.5*omega*dt,1.0])
    else:
        axis=(omega*dt)/theta
        dq=np.hstack([axis*np.sin(theta/2), np.cos(theta/2)])
    return quat_norm(quat_mul(dq,q))

def propagate(x, imu_meas, dt):
    p,v,q = x[:3], x[3:6], x[6:10]
    acc_b, omega = imu_meas[:3], imu_meas[3:]
    Rbw=R.from_quat(q).as_matrix()
    acc_w = Rbw@acc_b + np.array([0,0,-9.81])
    p2 = p + v*dt + 0.5*acc_w*dt**2
    v2 = v + acc_w*dt
    q2 = integrate_quat(q, omega, dt)
    return np.hstack([p2,v2,q2])

def num_jac(f,x,u,dt,eps=1e-6):
    fx=f(x,u,dt); n=x.size
    J=np.zeros((n,n))
    for i in range(n):
        xp=x.copy(); xp[i]+=eps
        fp=f(xp,u,dt)
        J[:,i]=(fp-fx)/eps
    return J

# Init EKF
x_est=np.zeros(STATE_DIM)
x_est[:3]=pos_gt[0]; x_est[6:10]=quats_gt[0]
P=np.diag([1,1,1,1,1,1,0.01,0.01,0.01,0.01])
Q_base=np.diag([0.01]*3+[0.05]*3+[1e-5]*4)
R_base=np.diag([gps_noise_std**2]*3)

est_hist=[]; nn_outs=[]
for i in range(n):
    if i>=WINDOW:
        xin=imu[i-WINDOW:i].flatten()[None,:].astype(np.float32)
        with torch.no_grad():
            pred=model(torch.from_numpy(xin).to(device)).cpu().numpy().ravel()
    else:
        pred=np.zeros(8)
    gyro_b, accel_b = pred[:3], pred[3:6]
    q_scale, r_scale = pred[6], pred[7]
    Q = Q_base * (1 + torch.sigmoid(torch.tensor(q_scale)).item())
    Rm = R_base * (1 + torch.sigmoid(torch.tensor(r_scale)).item())

    imu_corr=imu[i].copy()
    imu_corr[:3]-=accel_b; imu_corr[3:]-=gyro_b

    x_pred=propagate(x_est, imu_corr, dt)
    F=num_jac(propagate,x_est,imu_corr,dt)
    P=F@P@F.T+Q
    x_est=x_pred.copy(); x_est[6:10]=quat_norm(x_est[6:10])

    if i%gps_period==0:
        z=pos_gt[i]+np.random.randn(3)*gps_noise_std
        H=np.zeros((3,STATE_DIM)); H[0,0]=H[1,1]=H[2,2]=1
        y=z-H@x_est
        S=H@P@H.T+Rm
        K=P@H.T@np.linalg.inv(S)
        x_est+=K@y; P=(np.eye(STATE_DIM)-K@H)@P
        x_est[6:10]=quat_norm(x_est[6:10])

    est_hist.append(x_est.copy()); nn_outs.append(pred.copy())

est_hist=np.array(est_hist); nn_outs=np.array(nn_outs)
pos_est, vel_est, quat_est = est_hist[:,:3], est_hist[:,3:6], est_hist[:,6:10]

#####################################
# 4. Evaluate & Visualize Results   #
#####################################
pos_err=np.linalg.norm(pos_est-pos_gt,axis=1)
vel_err=np.linalg.norm(vel_est-vel_gt,axis=1)
att_err=np.zeros(n)
for i in range(n):
    r1=R.from_quat(quat_est[i]); r2=R.from_quat(quats_gt[i])
    att_err[i]=np.linalg.norm((r2*r1.inv()).as_rotvec())

print(f"RMSE: pos={np.sqrt(np.mean(pos_err**2)):.3f} m, vel={np.sqrt(np.mean(vel_err**2)):.3f} m/s, att={np.sqrt(np.mean(att_err**2)):.4f} rad")

# Plots
plt.figure(figsize=(12,5))
ax=plt.subplot(1,2,1,projection='3d')
ax.plot(pos_gt[:,0],pos_gt[:,1],pos_gt[:,2],label='GT')
ax.plot(pos_est[:,0],pos_est[:,1],pos_est[:,2],label='EKF+NN')
ax.set_title('Trajectory'); ax.legend()

plt.subplot(1,2,2)
plt.plot(t,pos_err,label='Pos error [m]')
plt.plot(t,vel_err,label='Vel error [m/s]')
plt.legend(); plt.xlabel('Time [s]')
plt.tight_layout(); plt.show()

plt.figure(figsize=(10,4))
plt.plot(t,gyro_bias_true[:,0],label='True Gyro bx')
plt.plot(t,nn_outs[:,0],label='NN Gyro bx pred',alpha=0.7)
plt.plot(t,accel_bias_true[:,0],label='True Acc bx')
plt.plot(t,nn_outs[:,3],label='NN Acc bx pred',alpha=0.7)
plt.legend(); plt.title('Bias predictions'); plt.show()
