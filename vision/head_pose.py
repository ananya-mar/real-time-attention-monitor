import numpy as np
import cv2
import math

def estimate_head_pose(landmarks, image_shape):
    h, w = image_shape[:2]

    image_points = np.array([
        (landmarks[1].x * w, landmarks[1].y * h),   
        (landmarks[33].x * w, landmarks[33].y * h), 
        (landmarks[263].x * w, landmarks[263].y * h), 
        (landmarks[61].x * w, landmarks[61].y * h), 
        (landmarks[291].x * w, landmarks[291].y * h), 
        (landmarks[199].x * w, landmarks[199].y * h)  
    ], dtype="double")

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (-30.0, 30.0, -30.0),
        (30.0, 30.0, -30.0),
        (-30.0, -30.0, -30.0),
        (30.0, -30.0, -30.0),
        (0.0, -60.0, -30.0)
    ])

    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    dist_coeffs = np.zeros((4,1))
    success, rvec, tvec = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs
    )

    rotation_mat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_mat)

    pitch, yaw, roll = angles
    return pitch, yaw, roll
