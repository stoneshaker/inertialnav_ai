import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

# Import or define the UKF_INS and helper functions from the previous code block
# (Assume that UKF_INS, quat_mul, quat_conjugate, quat_rotate_vector, quat_norm, small_angle_to_quat, etc. are available)

# --------------------------- Simulation + Plot Example ---------------------------
def simulate_and_plot():
    dt = 0.01
    steps = 1000
    t = np.arange(steps) * dt

    # True trajectory: circular motion in xy-plane + slow climb
    radius = 10.0
    omega = 0.2  # rad/s
    v_z = 0.2    # m/s
    true_p = np.zeros((steps, 3))
    true_v = np.zeros((steps, 3))
    true_q = np.zeros((steps, 4))

    for i in range(steps):
        angle = omega * t[i]
        true_p[i] = [radius*np.cos(angle), radius*np.sin(angle), v_z*t[i]]
        true_v[i] = [-radius*omega*np.sin(angle), radius*omega*np.cos(angle), v_z]
        yaw = angle + np.pi/2
        true_q[i] = R.from_euler('zyx', [yaw, 0, 0]).as_quat()  # [x,y,z,w]
        true_q[i] = np.roll(true_q[i], 1)  # convert to [w,x,y,z]

    # True biases and scales
    bg_true = np.array([0.01, -0.02, 0.005])
    ba_true = np.array([0.1, -0.05, 0.02])
    sg_true = np.array([1.001, 0.999, 1.0005])
    sa_true = np.array([0.999, 1.002, 1.000])
    mag_ref = np.array([0.2, 0.0, 0.45])  # inertial magnetic field

    # Simulated measurements
    gyro_meas = np.zeros((steps, 3))
    accel_meas = np.zeros((steps, 3))
    gps_pos_meas = np.zeros((steps, 3))
    mag_meas = np.zeros((steps, 3))
    g = np.array([0, 0, -9.80665])

    for i in range(steps):
        q = true_q[i]
        w_inertial = np.array([0, 0, omega])  # body rotating about z
        gyro_true = R.from_quat([q[1], q[2], q[3], q[0]]).apply(w_inertial)
        accel_inertial = np.array([-radius * omega**2 * np.cos(omega*t[i]),
                                   -radius * omega**2 * np.sin(omega*t[i]),
                                   0])
        accel_body = quat_rotate_vector(quat_conjugate(q), accel_inertial - g)
        # apply scale, bias, and noise
        gyro_meas[i] = sg_true * gyro_true + bg_true + np.random.randn(3)*1e-3
        accel_meas[i] = sa_true * accel_body + ba_true + np.random.randn(3)*0.05
        gps_pos_meas[i] = true_p[i] + np.random.randn(3)*0.5
        mag_meas[i] = sa_true * quat_rotate_vector(quat_conjugate(q), mag_ref) + np.random.randn(3)*0.01

    # -------------------- Run UKF --------------------
    ukf = UKF_INS(dt)
    est_p = np.zeros((steps, 3))
    est_v = np.zeros((steps, 3))
    est_euler = np.zeros((steps, 3))
    est_bg = np.zeros((steps, 3))
    est_ba = np.zeros((steps, 3))

    for i in range(steps):
        ukf.predict(gyro_meas[i], accel_meas[i])
        if i % 10 == 0:  # slower GPS updates
            ukf.update_gps_pos(gps_pos_meas[i])
        ukf.update_accel(accel_meas[i])
        ukf.update_mag(mag_meas[i], mag_ref)

        est_p[i] = ukf.p
        est_v[i] = ukf.v
        est_euler[i] = R.from_quat([ukf.q[1], ukf.q[2], ukf.q[3], ukf.q[0]]).as_euler('zyx', degrees=True)
        est_bg[i] = ukf.bg
        est_ba[i] = ukf.ba

    # -------------------- Plot results --------------------
    plt.figure(figsize=(12,8))
    plt.subplot(3,1,1)
    plt.plot(true_p[:,0], true_p[:,1], 'k--', label='True')
    plt.plot(est_p[:,0], est_p[:,1], 'r', label='Estimated')
    plt.xlabel('X [m]')
    plt.ylabel('Y [m]')
    plt.title('3D Position (XY plane)')
    plt.legend()
    plt.axis('equal')

    plt.subplot(3,1,2)
    plt.plot(t, true_p[:,2], 'k--', label='True Z')
    plt.plot(t, est_p[:,2], 'r', label='Estimated Z')
    plt.ylabel('Altitude [m]')
    plt.legend()

    plt.subplot(3,1,3)
    plt.plot(t, est_euler[:,0], label='Yaw [deg]')
    plt.plot(t, est_euler[:,1], label='Pitch [deg]')
    plt.plot(t, est_euler[:,2], label='Roll [deg]')
    plt.xlabel('Time [s]')
    plt.ylabel('Attitude [deg]')
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10,6))
    plt.subplot(2,1,1)
    plt.plot(t, est_bg)
    plt.title('Estimated Gyro Bias [rad/s]')
    plt.legend(['bx','by','bz'])

    plt.subplot(2,1,2)
    plt.plot(t, est_ba)
    plt.title('Estimated Accel Bias [m/s^2]')
    plt.legend(['ax','ay','az'])
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    simulate_and_plot()
