import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import threading, time
from collections import deque
from scipy.spatial.transform import Rotation as R

# ------------------ Quaternion utilities ------------------
def quat_mul(q1, q2):
    w1,x1,y1,z1 = q1
    w2,x2,y2,z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def quat_conjugate(q): return np.array([q[0], -q[1], -q[2], -q[3]])

def quat_rotate_vector(q, v):
    qv = np.concatenate([[0], v])
    return quat_mul(quat_mul(q, qv), quat_conjugate(q))[1:]

def quat_norm(q): return q / np.linalg.norm(q)

def small_angle_to_quat(dtheta):
    angle = np.linalg.norm(dtheta)
    if angle < 1e-12:
        return np.array([1,0,0,0])
    axis = dtheta / angle
    s = np.sin(angle/2)
    return np.array([np.cos(angle/2), *(axis*s)])


# ------------------ UKF_INS (same as before, with biases and scale factors) ------------------
# Assume you already have your UKF_INS implementation imported here.
import UKF_INS

# ------------------ 3D Visualization with Covariance Ellipsoid ------------------
class RealTimeUKF3D:
    def __init__(self, dt=0.01):
        self.ukf = UKF_INS(dt)
        self.t_hist = deque(maxlen=1000)
        self.pos_hist = deque(maxlen=1000)

        # --- Matplotlib 3D setup ---
        plt.ion()
        self.fig = plt.figure(figsize=(8,8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_title("3D Position with 2σ Covariance Ellipsoid")
        self.ax.set_xlabel("X [m]"); self.ax.set_ylabel("Y [m]"); self.ax.set_zlabel("Z [m]")
        self.ax.set_box_aspect([1,1,1])
        self.ax.grid(True)

        self.line, = self.ax.plot([], [], [], 'r-', lw=2, label='Trajectory')
        self.ellipsoid = None
        self.ax.legend()
        plt.tight_layout()

    # ---------- Utility: generate 3D ellipsoid mesh ----------
    def make_ellipsoid(self, mean, cov, n_std=2.0, n_points=30):
        """Return (x, y, z) of ellipsoid representing n_std confidence region."""
        # Eigen decomposition
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(vals, 0)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:,order]
        radii = n_std * np.sqrt(vals)

        # Parametric sphere
        u = np.linspace(0, 2*np.pi, n_points)
        v = np.linspace(0, np.pi, n_points)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))
        sphere = np.stack((x, y, z), axis=-1)

        # Transform sphere -> ellipsoid
        ellipsoid = np.einsum('ij,klj->kli', vecs @ np.diag(radii), sphere) + mean
        return ellipsoid[...,0], ellipsoid[...,1], ellipsoid[...,2]

    def update_plot(self):
        pos = np.array(self.pos_hist)
        if len(pos) < 2:
            return

        # Update trajectory
        self.line.set_data(pos[:,0], pos[:,1])
        self.line.set_3d_properties(pos[:,2])
        self.ax.relim(); self.ax.autoscale_view()

        # Update covariance ellipsoid
        P = self.ukf.P[0:3, 0:3]
        mean = self.ukf.p.copy()

        X, Y, Z = self.make_ellipsoid(mean, P, n_std=2.0)
        if self.ellipsoid is not None:
            self.ellipsoid.remove()

        self.ellipsoid = self.ax.plot_surface(
            X, Y, Z, rstride=2, cstride=2,
            color='blue', alpha=0.2, linewidth=0.5, edgecolor='none'
        )

        plt.pause(0.001)

    def step(self, gyro, accel, gps=None, mag=None, mag_ref=None):
        self.ukf.predict(gyro, accel)
        if gps is not None: self.ukf.update_gps(gps)
        if mag is not None: self.ukf.update_mag(mag, mag_ref)
        self.ukf.update_accel(accel)

        self.pos_hist.append(self.ukf.p.copy())
        self.update_plot()


# ------------------ Real-time Simulation ------------------
def run_realtime_3d():
    rt = RealTimeUKF3D(dt=0.01)
    mag_ref = np.array([0.2, 0.0, 0.45])

    def imu_loop():
        rate = 0.01
        while True:
            gyro = np.array([0, 0, 0.1]) + np.random.randn(3)*0.001
            accel = np.array([0, 0, -9.81]) + np.random.randn(3)*0.05
            rt.step(gyro, accel)
            time.sleep(rate)

    def gps_loop():
        rate = 0.2
        while True:
            gps = rt.ukf.p + np.random.randn(3)*0.5
            rt.step(rt.ukf.bg, rt.ukf.ba, gps=gps)
            time.sleep(rate)

    def mag_loop():
        rate = 0.05
        while True:
            q = rt.ukf.q
            mag = quat_rotate_vector(quat_conjugate(q), mag_ref) + np.random.randn(3)*0.01
            rt.step(rt.ukf.bg, rt.ukf.ba, mag=mag, mag_ref=mag_ref)
            time.sleep(rate)

    threading.Thread(target=imu_loop, daemon=True).start()
    threading.Thread(target=gps_loop, daemon=True).start()
    threading.Thread(target=mag_loop, daemon=True).start()

    print("Running real-time UKF with 3D covariance ellipsoid... Press Ctrl+C to stop.")
    try:
        while True: time.sleep(0.1)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    run_realtime_3d()
