"""
Drawing utilities for basketball detection and evaluation visualization.

These functions were duplicated across multiple files. Centralized here.
"""

import cv2
import numpy as np

# ---- MediaPipe Pose skeleton connections ----
# 33-landmark MediaPipe pose topology
SKELETON = [
    (11, 12), (11, 23), (12, 24), (23, 24),  # shoulders, hips
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),  # left arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),  # right arm
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),  # left leg
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),  # right leg
]

# Face landmark indices (0-10) — usually excluded from drawing for clarity
FACE = set(range(0, 11))


def draw_ball(frame, ball_det, color=(0, 0, 255)):
    """Draw ball bounding box and center point.

    Args:
        frame: BGR image (modified in-place)
        ball_det: (x1, y1, x2, y2, ...) detection or None
        color: BGR color tuple
    """
    if ball_det is None:
        return
    x1, y1, x2, y2 = ball_det[:4]
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    cx = int((x1 + x2) // 2)
    cy = int((y1 + y2) // 2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.circle(frame, (cx, cy), 5, color, -1, lineType=cv2.LINE_AA)


def draw_trail(frame, trail_pts, color=(255, 0, 255)):
    """Draw ball motion trail as a polyline.

    Args:
        frame: BGR image (modified in-place)
        trail_pts: list of (x, y) points
        color: BGR color tuple
    """
    if len(trail_pts) < 2:
        return
    pts = np.array([(int(x), int(y)) for (x, y) in trail_pts], dtype=np.int32)
    cv2.polylines(frame, [pts], False, color, 2, lineType=cv2.LINE_AA)


def draw_pose(frame, kps_xy, kps_conf=None, conf_th=0.2):
    """Draw MediaPipe pose skeleton and keypoints.

    Args:
        frame: BGR image (modified in-place)
        kps_xy: list of (x, y) keypoint coordinates
        kps_conf: list of confidence values (optional)
        conf_th: confidence threshold for drawing
    """
    if kps_xy is None:
        return

    for a, b in SKELETON:
        if kps_conf is not None and (kps_conf[a] < conf_th or kps_conf[b] < conf_th):
            continue
        cv2.line(
            frame,
            tuple(map(int, kps_xy[a])),
            tuple(map(int, kps_xy[b])),
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )

    for i in range(len(kps_xy)):
        if kps_conf is not None and kps_conf[i] < conf_th:
            continue
        if i in FACE:
            continue
        x, y = map(int, kps_xy[i])
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_mode_region(
    frame,
    kps_xy,
    kps_conf,
    mode_name: str,
    conf_th=0.5,
    alpha=0.18,
    margin=20,
    upper_mid_alpha=0.5,
):
    """Draw the dribble target zone overlay.

    - low: zone below knees
    - mid: zone between hips/shoulders midpoint and knees
    - high: zone above hips/shoulders midpoint

    Args:
        frame: BGR image (modified in-place)
        kps_xy: list of (x, y) keypoint coordinates
        kps_conf: list of confidence values
        mode_name: 'low', 'mid', or 'high'
        conf_th: confidence threshold
        alpha: overlay transparency
        margin: horizontal margin in pixels
        upper_mid_alpha: interpolation factor for upper boundary
            (0=hips, 1=shoulders, 0.5=midpoint)
    """
    if kps_xy is None or kps_conf is None:
        return

    shoulder_ids = [11, 12]
    hip_ids = [23, 24]
    knee_ids = [25, 26]

    shoulder_ys, hip_ys, knee_ys = [], [], []
    for ki in shoulder_ids:
        if ki < len(kps_xy) and float(kps_conf[ki]) >= conf_th:
            shoulder_ys.append(float(kps_xy[ki][1]))
    for ki in hip_ids:
        if ki < len(kps_xy) and float(kps_conf[ki]) >= conf_th:
            hip_ys.append(float(kps_xy[ki][1]))
    for ki in knee_ids:
        if ki < len(kps_xy) and float(kps_conf[ki]) >= conf_th:
            knee_ys.append(float(kps_xy[ki][1]))

    if len(shoulder_ys) == 0 or len(hip_ys) == 0 or len(knee_ys) == 0:
        return

    shoulder_y = float(np.mean(shoulder_ys))
    hip_y = float(np.mean(hip_ys))
    knee_y = float(np.mean(knee_ys))
    upper_mid_y = (1.0 - upper_mid_alpha) * hip_y + upper_mid_alpha * shoulder_y

    h, w = frame.shape[:2]
    x1 = margin
    x2 = w - margin
    overlay = frame.copy()

    if mode_name == "low":
        y1 = int(knee_y)
        y2 = h - 1
        if y2 > y1:
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.line(
            frame, (x1, int(knee_y)), (x2, int(knee_y)), (0, 255, 255), 2, cv2.LINE_AA
        )

    elif mode_name == "mid":
        y1 = int(min(upper_mid_y, knee_y))
        y2 = int(max(upper_mid_y, knee_y))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.line(
            frame,
            (x1, int(upper_mid_y)),
            (x2, int(upper_mid_y)),
            (255, 200, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.line(
            frame, (x1, int(knee_y)), (x2, int(knee_y)), (0, 255, 255), 2, cv2.LINE_AA
        )

    elif mode_name == "high":
        y1 = 0
        y2 = int(upper_mid_y)
        if y2 > y1:
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.line(
            frame,
            (x1, int(upper_mid_y)),
            (x2, int(upper_mid_y)),
            (255, 200, 0),
            2,
            cv2.LINE_AA,
        )


def draw_event_flash(frame, final_pt, text, color):
    """Draw a temporary text overlay at a point (e.g., "Bounce", "Good").

    Args:
        frame: BGR image (modified in-place)
        final_pt: (x, y) anchor point
        text: text string to display
        color: BGR color tuple
    """
    if final_pt is None:
        return
    pt = (int(final_pt[0]), int(final_pt[1]))
    cv2.putText(
        frame,
        text,
        (pt[0] + 15, pt[1] - 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        3,
        cv2.LINE_AA,
    )
