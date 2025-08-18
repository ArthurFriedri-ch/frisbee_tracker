import cv2
import math
import numpy as np

c_a = np.deg2rad(16.5)  # camera angle degrees
c_h = 1.7  # camera height meters
frisbee_diameter = 0.25  # m

# Camera pitched down 16.5 degrees
focal_length = 24  # mm
fPixels = (6.8 * 3840) / 9.8

synthetic_k = np.array([[fPixels, 0, 1920], [0, fPixels, 1440], [0, 0, 1]])
K = np.array([])
T_cw = np.array([])  # homogenous
T_wc = np.array([])  # homogenous


def init_camera(camera_matrix):
    global K
    global T_cw
    global T_wc
    K = camera_matrix
    T_cw = np.array(
        [[1, 0, 0, 0], [0, math.cos(c_a), -math.sin(c_a), c_h], [0, math.sin(c_a), math.cos(c_a), 0], [0, 0, 0, 1]])
    T_wc = np.linalg.inv(T_cw)


def cam_to_world(point_cam):
    pc = np.append(point_cam, 1.0)
    pw = T_cw @ pc
    return pw[:3] / pw[3]


def world_to_cam(point_world):
    pw = np.append(point_world, 1.0)
    pc = T_wc @ pw
    return pc[:3] / pc[3]


def distance_to_frisbee_center(diam_px):
    s = float(diam_px)
    q = s / (2.0 * K[0, 0])
    d = (K[0, 0] * frisbee_diameter / s) * np.sqrt(1.0 + q * q)
    return d


def pixel_to_camera_ray(u, v, K):
    K_inv = np.linalg.inv(K)
    ray = K_inv @ np.array([u, v, 1.0])
    return ray / np.linalg.norm(ray)


def frisbee_center_world(u, v, diam_px):
    ray_cam = pixel_to_camera_ray(u, v, K)
    d = distance_to_frisbee_center(diam_px)
    p_cam = d * ray_cam
    return cam_to_world(p_cam)
