"""Metric tennis-court calibration, net intersections and missing-point recovery."""

from dataclasses import dataclass

import cv2
import numpy as np


COURT_WIDTH = 10.97
COURT_LENGTH = 23.77
SINGLES_WIDTH = 8.23
SERVICE_DISTANCE = 6.40
_ALLEY = (COURT_WIDTH - SINGLES_WIDTH) / 2
_NET_Y = COURT_LENGTH / 2

# IDs 1..16: far/near rows, left/right as viewed in the input image.
COURT_POINTS = np.array([
    (0, 0), (COURT_WIDTH, 0), (0, COURT_LENGTH), (COURT_WIDTH, COURT_LENGTH),
    (_ALLEY, 0), (COURT_WIDTH - _ALLEY, 0),
    (_ALLEY, COURT_LENGTH), (COURT_WIDTH - _ALLEY, COURT_LENGTH),
    (_ALLEY, _NET_Y - SERVICE_DISTANCE), (COURT_WIDTH - _ALLEY, _NET_Y - SERVICE_DISTANCE),
    (_ALLEY, _NET_Y + SERVICE_DISTANCE), (COURT_WIDTH - _ALLEY, _NET_Y + SERVICE_DISTANCE),
    (COURT_WIDTH / 2, _NET_Y - SERVICE_DISTANCE), (COURT_WIDTH / 2, _NET_Y + SERVICE_DISTANCE),
    (0, _NET_Y), (COURT_WIDTH, _NET_Y),
], dtype=np.float64)

COURT_LINES = ((1, 2), (3, 4), (1, 3), (2, 4), (5, 7), (6, 8),
               (9, 10), (11, 12), (13, 14), (15, 16))


def transform_points(points, matrix):
    """Map Nx2 coordinates without clipping points outside the input image."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ np.asarray(matrix).T
    if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-10):
        raise ValueError("Points project to infinity; court calibration is degenerate")
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def line_intersection(a, b, c, d):
    """Intersect infinite lines a-b and c-d, rather than their finite segments."""
    a, b, c, d = (np.asarray(point, dtype=np.float64) for point in (a, b, c, d))
    first = np.cross(np.append(a, 1), np.append(b, 1))
    second = np.cross(np.append(c, 1), np.append(d, 1))
    norm1, norm2 = np.linalg.norm(first[:2]), np.linalg.norm(second[:2])
    if min(norm1, norm2) < 1e-8:
        raise ValueError("Cannot intersect a line defined by coincident points")
    intersection = np.cross(first / norm1, second / norm2)
    if abs(intersection[2]) < 1e-8:
        raise ValueError("Net and sideline are parallel")
    return intersection[:2] / intersection[2]


def _fit_homography(observations):
    ids = sorted(observations)
    if len(ids) < 4:
        raise ValueError("At least four usable, non-collinear court correspondences are required")
    world = COURT_POINTS[np.array(ids) - 1]
    pixels = np.array([observations[index] for index in ids], dtype=np.float64)
    if np.linalg.matrix_rank(world - world.mean(0)) < 2 or np.linalg.matrix_rank(pixels - pixels.mean(0)) < 2:
        raise ValueError("Visible keypoints lie on one line; homography cannot be estimated")
    # Minimize image-pixel reprojection error using every correspondence.
    matrix, _ = cv2.findHomography(world, pixels, method=0)
    if matrix is None or not np.isfinite(matrix).all():
        raise ValueError("No valid homography found from visible court keypoints")
    if np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Court homography is singular")
    # The entire court must remain on one side of the projective horizon.
    corners = np.column_stack((COURT_POINTS[:4], np.ones(4))) @ matrix[2]
    if not (np.all(corners > 1e-8) or np.all(corners < -1e-8)):
        raise ValueError("Estimated projective horizon crosses the court")
    errors = np.linalg.norm(transform_points(world, matrix) - pixels, axis=1)
    return matrix, ids, dict(zip(ids, errors.tolist()))


@dataclass
class CourtCalibration:
    court_to_image: np.ndarray
    observations: dict
    sources: dict
    inlier_ids: list  # Compatibility name: all correspondences used in least-squares fitting.
    errors_px: dict
    missing_ids: list
    net_correction: dict

    @property
    def image_to_court(self):
        return np.linalg.inv(self.court_to_image)

    @property
    def recovered_image_points(self):
        return transform_points(COURT_POINTS, self.court_to_image)

    def image_to_meters(self, points):
        return transform_points(points, self.image_to_court)

    def bev_transform(self, pixels_per_meter=30.0, margin=40):
        if not np.isfinite(pixels_per_meter) or pixels_per_meter <= 0 or margin < 0:
            raise ValueError("pixels_per_meter must be positive and margin must be nonnegative")
        metric_to_bev = np.array([[pixels_per_meter, 0, margin],
                                  [0, pixels_per_meter, margin], [0, 0, 1]], dtype=np.float64)
        size = (int(np.ceil(COURT_WIDTH * pixels_per_meter)) + 2 * margin,
                int(np.ceil(COURT_LENGTH * pixels_per_meter)) + 2 * margin)
        return metric_to_bev @ self.image_to_court, metric_to_bev, size

    def warp_to_bev(self, image, pixels_per_meter=30.0, margin=40):
        """Warp original pixels directly with the court homography."""
        image_to_bev, _, size = self.bev_transform(pixels_per_meter, margin)
        return cv2.warpPerspective(image, image_to_bev, size)

    def to_dict(self, pixels_per_meter=30.0, margin=40):
        image_to_bev, metric_to_bev, size = self.bev_transform(pixels_per_meter, margin)
        recovered = self.recovered_image_points
        bev = transform_points(COURT_POINTS, metric_to_bev)
        records = []
        for index in range(1, 17):
            observed = self.observations.get(index)
            records.append({
                "id": index,
                "court_xy_m": COURT_POINTS[index - 1].tolist(),
                "bev_xy_px": bev[index - 1].tolist(),
                "recovered_image_xy": recovered[index - 1].tolist(),
                "observation_source": self.sources.get(index, "recovered_from_homography"),
                "observed_image_xy": None if observed is None else observed.tolist(),
                "observed_court_xy_m": None if observed is None else transform_points([observed], self.image_to_court)[0].tolist(),
                "used_as_inlier": index in self.inlier_ids,
                "reprojection_error_px": self.errors_px.get(index),
            })
        return {
            "coordinate_system": "meters; origin=point_1; x=point_1_to_2; y=point_1_to_3",
            "dimensions_m": {"length": COURT_LENGTH, "doubles_width": COURT_WIDTH,
                             "singles_width": SINGLES_WIDTH, "net_to_service_line": SERVICE_DISTANCE},
            "image_to_court": self.image_to_court.tolist(),
            "court_to_image": self.court_to_image.tolist(),
            "image_to_bev": image_to_bev.tolist(),
            "homography_input_space": "original_image_pixels",
            "homography_fit_method": "least_squares",
            "projection_pipeline": "original pixels -> image_to_court",
            "keypoint_image_space": "original_image_pixels",
            "bev": {"width": size[0], "height": size[1], "pixels_per_meter": pixels_per_meter, "margin": margin},
            "missing_detection_ids": self.missing_ids,
            "inlier_ids": self.inlier_ids,
            "rejected_ids": sorted(i for i in self.observations if i not in self.inlier_ids
                                   and self.sources[i] != "net_intersection_recovered_sideline"),
            "inlier_rmse_px": float(np.sqrt(np.mean([self.errors_px[i] ** 2 for i in self.inlier_ids]))),
            "net_correction": self.net_correction,
            "keypoints": records,
        }


def calibrate_court(keypoints, keypoint_threshold=0.5, image_size=None):
    """Fit H by least squares using all usable floor correspondences without rejection.

    image_size is (width, height). Raw points 15/16 define only the net line;
    they are never treated as the court's left/right net intersections.
    Missing sidelines are reconstructed from a preliminary ground-point fit.
    """
    if not 0 <= keypoint_threshold <= 1:
        raise ValueError("Invalid keypoint threshold")
    visible = {}
    for point in keypoints:
        index = int(point["id"])
        if not 1 <= index <= 16:
            raise ValueError(f"Unknown court keypoint ID: {index}")
        xy = np.array([point["x"], point["y"]], dtype=np.float64)
        confidence = float(point["confidence"])
        if not np.isfinite(xy).all() or not np.isfinite(confidence) or confidence < keypoint_threshold:
            continue
        if image_size is not None and not (0 < xy[0] < image_size[0] - 1 and 0 < xy[1] < image_size[1] - 1):
            continue
        visible[index] = xy
    observations = {i: xy for i, xy in visible.items() if i <= 14}
    point_sources = {int(p["id"]): p.get("source", "detected") for p in keypoints}
    sources = {i: point_sources[i] for i in observations}
    net_info = {"status": "recovered_from_homography", "intersections": {}, "raw_line_image_xy": None}
    net_visible = 15 in visible and 16 in visible
    if net_visible:
        net_info["raw_line_image_xy"] = [visible[15].tolist(), visible[16].tolist()]
        for index, (a, b) in ((15, (1, 3)), (16, (2, 4))):
            if a in visible and b in visible:
                observations[index] = line_intersection(visible[15], visible[16], visible[a], visible[b])
                sources[index] = "net_intersection_detected_sideline"
                net_info["intersections"][index] = observations[index].tolist()
    matrix, inliers, errors = _fit_homography(observations)
    if net_visible:
        recovered = transform_points(COURT_POINTS, matrix)
        for index, (a, b) in ((15, (1, 3)), (16, (2, 4))):
            if index not in observations:
                # Use the fitted sideline if one of its endpoints is missing.
                observations[index] = line_intersection(visible[15], visible[16], recovered[a - 1], recovered[b - 1])
                sources[index] = "net_intersection_recovered_sideline"
                net_info["intersections"][index] = observations[index].tolist()
        # Recovered sidelines depend on H: do not feed their intersections back as
        # independent evidence, which can destabilize the fit when corners are missing.
        for index in (15, 16):
            errors[index] = float(np.linalg.norm(transform_points([COURT_POINTS[index - 1]], matrix)[0]
                                                - observations[index]))
        net_info["status"] = "corrected_by_sideline_intersections"
    return CourtCalibration(matrix, observations, sources, inliers, errors,
                            sorted(set(range(1, 17)) - set(visible)), net_info)


def draw_court(image, points, recovered_ids=(), observed_points=None):
    """Draw the standard court plus numbered points; blue indicates recovered points."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    points = np.asarray(points)
    for a, b in COURT_LINES:
        start = tuple(np.clip(np.rint(points[a - 1]), -1000000, 1000000).astype(int))
        end = tuple(np.clip(np.rint(points[b - 1]), -1000000, 1000000).astype(int))
        visible, start, end = cv2.clipLine((0, 0, width, height), start, end)
        if visible:
            cv2.line(canvas, start, end, (70, 210, 80) if (a, b) != (15, 16) else (255, 180, 0), 2, cv2.LINE_AA)
    for index, point in enumerate(points, start=1):
        x, y = np.rint(point).astype(int)
        if not (0 <= x < width and 0 <= y < height):
            continue
        color = (255, 170, 40) if index in recovered_ids else (0, 240, 255)
        cv2.circle(canvas, (x, y), 5, color, -1, cv2.LINE_AA)
        label = str(index)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        origin = (max(0, min(x + 7, width - tw - 2)), max(th + 2, min(y - 7, height - baseline - 2)))
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    for point in (observed_points or {}).values():
        x, y = np.rint(point).astype(int)
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(canvas, (x, y), 8, (0, 160, 255), 1, cv2.LINE_AA)
    return canvas
