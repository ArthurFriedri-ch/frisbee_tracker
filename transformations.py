import cv2
import numpy as np

# Camera pitched down 16.5 degrees
focal_length = 24  # mm
fPixels = (6.8 * 3840) / 9.8
synthetic_k = np.array([[fPixels, 0, 1920], [0, fPixels, 1440], [0, 0, 1]])


K = np.array([
    [3232.757578153864, 0.0, 1920.1140393094238],
    [0.0, 3231.2960974956136, 1081.0908425288342],
    [0.0, 0.0, 1.0]
])
frisbee_diameter = 0.25

c_h = 1.7                     # camera height in meters
c_a = np.deg2rad(16.5)        # downward pitch in radians

# rotation matrix: pitch downward about X axis
R_down = np.array([
    [1, 0, 0],
    [0, np.cos(c_a), -np.sin(c_a)],
    [0, np.sin(c_a),  np.cos(c_a)]
])

# homogeneous transformation
T_cw = np.eye(4)
T_cw[:3, :3] = R_down
T_cw[:3, 3] = np.array([0, c_h, 0])  # camera center in world coords


def cam_to_world(p_cam):
    pc = np.append(p_cam, 1.0)
    pw = T_cw @ pc
    return pw[:3] / pw[3]

def world_to_cam(p_world):
    T_wc = np.linalg.inv(T_cw)
    pw = np.append(p_world, 1.0)
    pc = T_wc @ pw
    return pc[:3]


def distance_to_frisbee_center(diam_px):
    f_px = K[0, 0]  # assume fx
    distance = (f_px * frisbee_diameter) / diam_px
    return distance

def pixel_to_camera_ray(u, v, ):
    pixel = np.array([u, v, 1.0])
    ray_cam = np.linalg.inv(K) @ pixel
    ray_cam /= np.linalg.norm(ray_cam)
    return ray_cam


def frisbee_center_world(u, v, diam_px):
    pixel = np.array([u, v, 1.0])
    ray_cam = np.linalg.inv(K) @ pixel
    ray_cam /= np.linalg.norm(ray_cam)
    d = distance_to_frisbee_center(diam_px)
    p_cam = d * ray_cam
    print(cam_to_world(p_cam))
    return cam_to_world(p_cam)
