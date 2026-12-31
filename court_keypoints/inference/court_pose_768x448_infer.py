"""Standalone court inference with the 16-point detector and optional net post head.

Default weights: court_keypoints/models/court_pose_768x448_18.onnx.
Use --model for an alternate 18-point or legacy 16-point ONNX.
Each box predicts one keypoint; class 0..15 maps to point ID 1..16. The legacy
filename and single-court return format are retained for engine.py. This model
does not group points from multiple courts. Training dataset: radial_points_v1.
Inference uses the reference letterbox pipeline;
no lens undistortion is applied by this standalone script.

Dependencies: numpy, opencv-python, onnxruntime (or onnxruntime-gpu).
Example: ./court predict image.jpg --device cpu
Outputs: <image>_vis.jpg and <image>_keypoints.json.
"""

import argparse
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent / "models" / "court_pose_768x448_18.onnx"
INPUT_HEIGHT, INPUT_WIDTH = 448, 768
# Ordered ground-point IDs and metric positions along each painted court line.
# Raw net endpoints 15/16 are not ground intersections and cannot anchor these lines.
GROUND_POINT_LINES = (
    ((1, 5, 6, 2), (0, 1.37, 9.60, 10.97)),
    ((3, 7, 8, 4), (0, 1.37, 9.60, 10.97)),
    ((5, 9, 11, 7), (0, 5.485, 18.285, 23.77)),
    ((6, 10, 12, 8), (0, 5.485, 18.285, 23.77)),
    ((9, 13, 10), (1.37, 5.485, 9.60)),
    ((11, 14, 12), (1.37, 5.485, 9.60)),
)


def create_session(model=DEFAULT_MODEL, device="cpu"):
    """Load the bundled YOLO26m FP32 end-to-end model on CPU or CUDA."""
    device = str(device)
    providers = ["CPUExecutionProvider"]
    if device != "cpu":
        if not device.isdecimal():
            raise ValueError("device must be 'cpu' or a nonnegative CUDA index")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDAExecutionProvider unavailable; install onnxruntime-gpu")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        providers.insert(0, ("CUDAExecutionProvider", {"device_id": int(device)}))
    session = ort.InferenceSession(str(model), providers=providers)
    if device != "cpu" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA initialization failed; use --device cpu or check CUDA/cuDNN")
    session.disable_fallback()
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].shape != [1, 3, INPUT_HEIGHT, INPUT_WIDTH] or inputs[0].type != "tensor(float)":
        raise ValueError(f"Expected FP32 input [1, 3, {INPUT_HEIGHT}, {INPUT_WIDTH}]")
    if len(outputs) not in (1, 2) or outputs[0].shape != [1, 300, 9]:
        raise ValueError("Expected independent-point pose output [1, 300, 9]")
    if len(outputs) == 2 and (outputs[1].name != "net18_posts" or outputs[1].shape != [1, 2, 9]):
        raise ValueError("Expected net18_posts [1, 2, 9] as the second output")
    count = 18 if len(outputs) == 2 else 16
    metadata = session.get_modelmeta().custom_metadata_map
    if (ast.literal_eval(metadata.get("kpt_shape", "None")) != [1, 3]
            or ast.literal_eval(metadata.get("names", "{}")) != {i: f"point_{i + 1}" for i in range(count)}):
        raise ValueError(f"Expected one keypoint per box and classes point_1 through point_{count}")
    return session


def preprocess(image):
    """Letterbox a BGR image and return RGB NCHW FP32 input, scale and padding."""
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Expected a nonempty BGR image with three channels")
    height, width = image.shape[:2]
    scale = min(INPUT_HEIGHT / height, INPUT_WIDTH / width)
    new_width, new_height = round(width * scale), round(height * scale)
    pad_x, pad_y = (INPUT_WIDTH - new_width) / 2, (INPUT_HEIGHT - new_height) / 2
    left, top = round(pad_x - 0.1), round(pad_y - 0.1)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized, top, round(pad_y + 0.1), left, round(pad_x + 0.1),
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor, scale, (left, top)


def decode_points(prediction, image_shape, scale, padding, conf=0.25):
    """Decode every point box, using the pose coordinate rather than its box center."""
    left, top = padding
    height, width = image_shape[:2]
    rows = prediction[prediction[:, 4] > conf]
    points = []
    for row in rows:
        class_id = int(row[5])
        if row[5] != class_id or not 0 <= class_id < 16:
            raise ValueError(f"Unknown point class: {row[5]}")
        box = row[:4].copy()
        box[[0, 2]] = np.clip((box[[0, 2]] - left) / scale, 0, width)
        box[[1, 3]] = np.clip((box[[1, 3]] - top) / scale, 0, height)
        points.append({
            "id": class_id + 1,
            "class_id": class_id,
            "class_name": f"point_{class_id + 1}",
            "detection_confidence": float(row[4]),
            "bbox_xyxy": box.tolist(),
            "x": float(np.clip((row[6] - left) / scale, 0, width)),
            "y": float(np.clip((row[7] - top) / scale, 0, height)),
            "confidence": float(row[8]),
        })
    return points


def recover_geometry(selected, candidates, image_shape, conf):
    """Match missing IDs to measured candidates using line order and approximate collinearity."""
    height, width = image_shape[:2]
    line_tolerance = max(4.0, height * 0.025)
    separation = max(3.0, height * 16 / 1080)
    diagnostics = {"line_tolerance_px": line_tolerance, "candidate_separation_px": separation,
                   "candidate_count": len(candidates), "assignments": [], "unresolved_ids": []}

    def xy(point):
        return np.array([point["x"], point["y"]])

    # Two passes allow a newly confirmed baseline endpoint to support a missing corner.
    for _ in range(2):
        proposals = []
        for missing in sorted(set(range(1, 15)) - set(selected)):
            supports = []
            for ids, positions in GROUND_POINT_LINES:
                if missing not in ids:
                    continue
                positions = dict(zip(ids, positions))
                known = [i for i in ids if i in selected]
                if len(known) < 2:
                    continue
                nearest = sorted(known, key=lambda i: abs(positions[i] - positions[missing]))[:2]
                a, b = sorted(nearest, key=positions.get)
                origin = xy(selected[a])
                direction = xy(selected[b]) - origin
                span = np.linalg.norm(direction)
                if span < 2 * separation:
                    continue
                direction /= span
                expected = span * (positions[missing] - positions[a]) / (positions[b] - positions[a])
                projective = False
                if len(known) >= 3:
                    t = np.array([positions[i] for i in known]) / max(positions.values())
                    s = np.array([(xy(selected[i]) - origin) @ direction for i in known])
                    design = np.column_stack((t, np.ones(len(t)), -s * t))
                    coefficients, _, rank, _ = np.linalg.lstsq(design, s, rcond=None)
                    denominators = 1 + coefficients[2] * np.array(list(positions.values())) / max(positions.values())
                    if rank == 3 and np.all(denominators > 0.05):
                        target = positions[missing] / max(positions.values())
                        expected = (coefficients[0] * target + coefficients[1]) / (1 + coefficients[2] * target)
                        projective = True
                predicted = origin + expected * direction
                # Do not turn a border/background candidate into an off-screen corner.
                if not (-line_tolerance < predicted[0] < width + line_tolerance
                        and -line_tolerance < predicted[1] < height + line_tolerance):
                    supports = []
                    break
                supports.append((a, b, origin, direction, span, expected, projective, positions))
            if not supports:
                continue
            matches = []
            for candidate in candidates:
                location = xy(candidate)
                if any(np.linalg.norm(location - xy(p)) < separation for p in selected.values()):
                    continue
                errors, position_errors, evidence = [], [], []
                for a, b, origin, direction, span, expected, projective, positions in supports:
                    delta = location - origin
                    along = float(delta @ direction)
                    distance = float(abs(delta[0] * direction[1] - delta[1] * direction[0]))
                    if distance > line_tolerance:
                        break
                    before, after = positions[missing] < positions[a], positions[missing] > positions[b]
                    if ((before and not -3 * span < along < -separation)
                            or (after and not span + separation < along < 4 * span)
                            or (not before and not after and not separation < along < span - separation)):
                        break
                    if projective and ((before and along > 0.5 * expected)
                                       or (after and along < span + 0.5 * (expected - span))):
                        break
                    position_tolerance = max(4 * line_tolerance, 0.8 * span)
                    if projective and abs(along - expected) > position_tolerance:
                        break
                    errors.append(distance / line_tolerance)
                    if projective:
                        position_errors.append(abs(along - expected) / position_tolerance)
                    evidence.append({"anchor_ids": [a, b], "line_distance_px": distance,
                                     "along_line_px": along, "approximate_expected_px": float(expected)})
                else:
                    class_score = candidate["class_scores"].get(missing, 0.0)
                    score = float(np.mean(errors)) + 0.25 * max(position_errors, default=0)
                    score -= 0.75 * np.sqrt(min(class_score / max(conf, 1e-12), 1))
                    score = float(score)
                    matches.append((score, candidate, evidence))
            matches.sort(key=lambda item: item[0])
            if not matches:
                continue
            best = matches[0]
            alternatives = [m for m in matches[1:] if np.linalg.norm(xy(m[1]) - xy(best[1])) >= separation]
            if alternatives and alternatives[0][0] - best[0] < 0.15:
                continue
            proposals.append((best[0], missing, best[1], best[2]))
        if not proposals:
            break
        for score, missing, candidate, evidence in sorted(proposals, key=lambda p: p[0]):
            if any(np.linalg.norm(xy(candidate) - xy(p)) < separation for p in selected.values()):
                continue
            selected[missing] = {**candidate, "id": missing, "class_id": missing - 1,
                                 "class_name": f"point_{missing}",
                                 "detection_confidence": candidate["class_scores"].get(missing),
                                 "source": "geometry_verified", "geometry_support": evidence}
            diagnostics["assignments"].append({"id": missing, "x": candidate["x"], "y": candidate["y"],
                                                "score": score, "support": evidence})
    diagnostics["unresolved_ids"] = sorted(set(range(1, 17)) - set(selected))
    return diagnostics


def assemble_court(points, kpt_conf=0.5, conf=0.25, image_shape=None):
    """Lock trusted IDs first, then identify low-class-score candidates geometrically."""
    selected = {}
    groups = {}
    used_locations = set()
    for point in points:
        if point["confidence"] < kpt_conf:
            continue
        if image_shape is not None and not (0 < point["x"] < image_shape[1] - 1
                                            and 0 < point["y"] < image_shape[0] - 1):
            continue
        key = tuple(round(point[k], 3) for k in ("x", "y")) + tuple(round(v, 3) for v in point["bbox_xyxy"])
        group = groups.setdefault(key, {**point, "class_scores": {}, "original_class_id": point["class_id"]})
        group["class_scores"][point["id"]] = point["detection_confidence"]
        if point["detection_confidence"] > group["detection_confidence"]:
            group.update(detection_confidence=point["detection_confidence"], original_class_id=point["class_id"])
    for point in sorted(points, key=lambda p: p["detection_confidence"], reverse=True):
        if point["detection_confidence"] <= conf or point["confidence"] < kpt_conf:
            continue
        if image_shape is not None and not (0 < point["x"] < image_shape[1] - 1
                                            and 0 < point["y"] < image_shape[0] - 1):
            continue
        location = (round(point["x"], 3), round(point["y"], 3))
        if point["id"] in selected or location in used_locations:
            continue
        selected.setdefault(point["id"], {**point, "source": "trusted_detection"})
        used_locations.add(location)
    if not selected:
        return []
    trusted_ids = sorted(selected)
    candidates = [p for p in groups.values() if p["detection_confidence"] <= conf]
    geometry = {"assignments": [], "unresolved_ids": sorted(set(range(1, 17)) - set(selected))}
    if len(selected) < 16 and image_shape is not None:
        geometry = recover_geometry(selected, candidates, image_shape, conf)
    keypoints = [
        {**{key: point[key] for key in ("id", "x", "y", "confidence", "detection_confidence", "source")},
         "valid": True, **({"geometry_support": point["geometry_support"],
                            "original_class_id": point["original_class_id"]} if "geometry_support" in point else {})}
        for _, point in sorted(selected.items())
    ]
    boxes = np.asarray([point["bbox_xyxy"] for point in selected.values()])
    return [{
        "class_id": 0,
        "class_name": "tennis_court",
        "confidence": float(np.mean([selected[i]["detection_confidence"] for i in trusted_ids])),
        "confidence_source": "mean_trusted_point_detection_confidence",
        "bbox_xyxy": [float(boxes[:, 0].min()), float(boxes[:, 1].min()),
                      float(boxes[:, 2].max()), float(boxes[:, 3].max())],
        "bbox_source": "union_of_selected_point_boxes",
        "keypoints": keypoints,
        "missing_keypoint_ids": sorted(set(range(1, 17)) - set(selected)),
        "trusted_keypoint_ids": trusted_ids,
        "geometry_verified_ids": sorted(set(selected) - set(trusted_ids)),
        "geometry_diagnostics": geometry,
        "candidate_points": candidates,
        "raw_point_detections": [p for p in points if p["detection_confidence"] > conf],
        "raw_point_coordinate_system": "original_image_pixels",
    }]


def decode_posts(raw, shape, scale, pad, conf=0.25):
    h, w = shape[:2]
    out = []
    for q in raw:
        i = int(q[5]) + 1
        if i not in (17, 18):
            raise ValueError(f"Unexpected net post ID {i}")
        x, y = (q[6:8].astype(float) - pad) / scale
        if not (0 <= x < w and 0 <= y < h and q[4] > conf):
            continue
        out.append(
            dict(
                id=i,
                x=float(x),
                y=float(y),
                valid=True,
                detection_confidence=float(q[4]),
                source="net_post_head",
            )
        )
    return out


def predict(session, image, conf=0.25, kpt_conf=0.5, max_det=1):
    """Return zero or one court; max_det limits courts, never independent point boxes."""
    if not 0 <= conf <= 1 or not 0 <= kpt_conf <= 1 or max_det < 1:
        raise ValueError("Confidence thresholds must be in [0, 1] and max_det must be positive")
    tensor, scale, padding = preprocess(image)
    outputs = session.run(None, {session.get_inputs()[0].name: tensor})
    prediction = outputs[0][0]
    # End-to-end detections need no NMS; retain all point IDs before court assembly.
    courts = assemble_court(decode_points(prediction, image.shape, scale, padding, 0), kpt_conf, conf, image.shape)
    if courts and len(outputs) == 2:
        # Post predictions never participate in the original 16-point geometry fit.
        posts = decode_posts(outputs[1][0], image.shape, scale, padding, conf)
        courts[0]["keypoints"].extend(posts)
        found = {p["id"] for p in posts}
        courts[0]["missing_keypoint_ids"].extend(i for i in (17, 18) if i not in found)
    return courts


def visualize(image, detections, draw_point_boxes=False):
    """Draw numbered valid points; optionally show raw boxes on the original image."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for index, detection in enumerate(detections, start=1):
        if draw_point_boxes:
            for point in detection["raw_point_detections"]:
                x1, y1, x2, y2 = point["bbox_xyxy"]
                start = (min(width - 1, max(0, round(x1))), min(height - 1, max(0, round(y1))))
                end = (min(width - 1, max(0, round(x2))), min(height - 1, max(0, round(y2))))
                cv2.rectangle(canvas, start, end, (0, 200, 0), 1, cv2.LINE_AA)
        for point in detection["keypoints"]:
            if not point["valid"]:
                continue
            center = (
                min(width - 1, max(0, round(point["x"]))),
                min(height - 1, max(0, round(point["y"]))),
            )
            cv2.circle(canvas, center, 5, (0, 0, 0), -1, cv2.LINE_AA)
            color = (255, 0, 255) if point.get("source") == "geometry_verified" else (0, 255, 255)
            cv2.circle(canvas, center, 3, color, -1, cv2.LINE_AA)
            label = str(point["id"]) if len(detections) == 1 else f"{index}:{point['id']}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            origin = (
                max(0, min(center[0] + 7, width - tw - 2)),
                max(th + 2, min(center[1] - 7, height - baseline - 2)),
            )
            for text_color, thickness in [((0, 0, 0), 3), (color, 1)]:
                cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, thickness, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to one input image")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu", help="cpu or CUDA index, e.g. 0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "onnx_results")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--kpt-conf", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=1, help="Legacy court limit; outputs at most one court")
    parser.add_argument("--draw-point-boxes", action="store_true", help="Overlay the independent point detections")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")
    if not args.model.is_file() or args.model.suffix.lower() != ".onnx":
        parser.error(f"ONNX model missing: {args.model}")
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be cpu or a nonnegative CUDA index")
    if not 0 <= args.conf <= 1 or not 0 <= args.kpt_conf <= 1 or args.max_det < 1:
        parser.error("Confidence thresholds must be in [0, 1] and --max-det must be positive")
    image = cv2.imread(str(args.image.resolve()))
    if image is None:
        parser.error(f"Cannot decode image: {args.image}")

    session = create_session(args.model.resolve(), args.device)
    detections = predict(session, image, args.conf, args.kpt_conf, args.max_det)
    canvas = visualize(image, detections, args.draw_point_boxes)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / f"{args.image.stem}_vis.jpg"
    json_path = output_dir / f"{args.image.stem}_keypoints.json"
    payload = {
        "image": str(args.image.resolve()),
        "width": image.shape[1],
        "height": image.shape[0],
        "coordinate_system": "original_image_pixels; origin=top_left; x=right; y=down",
        "model": str(args.model.resolve()),
        "model_description": session.get_modelmeta().custom_metadata_map.get("description"),
        "providers": session.get_providers(),
        "input_shape": session.get_inputs()[0].shape,
        "cuda_device": None if args.device == "cpu" else int(args.device),
        "confidence_threshold": args.conf,
        "keypoint_threshold": args.kpt_conf,
        "detections": detections,
    }
    if not cv2.imwrite(str(image_path), canvas):
        raise OSError(f"Failed to write visualization: {image_path}")
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Providers: {session.get_providers()}")
    print(f"Model: {payload['model_description']}")
    print(f"Courts detected: {len(detections)}")
    if not detections:
        print("No court above the confidence threshold; JSON detections is empty.")
    print(f"Visualization: {image_path}")
    print(f"Keypoints JSON: {json_path}")


if __name__ == "__main__":
    main()
