import cv2
import math
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

MODEL_PATH = "face_landmarker.task"

base_options = BaseOptions(model_asset_path=MODEL_PATH)
options = FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=True,
)
landmarker = FaceLandmarker.create_from_options(options)

SNAP_TO_EDGES = True
RESAMPLE_POINTS = 100
SHAPE_NAMES = ["Oval", "Round", "Square", "Rectangle", "Heart", "Diamond"]

FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
    176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
]


def get_dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def to_px(landmark, w, h):
    return int(landmark.x * w), int(landmark.y * h)


def angles_from_matrix(mat):
    r = np.asarray(mat).reshape(4, 4)[:3, :3]
    roll = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    pitch = math.degrees(math.atan2(-r[2, 0], math.hypot(r[2, 1], r[2, 2])))
    yaw = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return roll, pitch, yaw


def extract_contour(face_landmarks, w, h):
    return np.array([to_px(face_landmarks[idx], w, h) for idx in FACE_OVAL_INDICES], dtype=np.float32)


def snap_to_edges(points, gray_image):
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    snapped = []
    n = len(points)

    centroid = np.mean(points, axis=0)
    y_min = np.min(points[:, 1])
    y_max = np.max(points[:, 1])
    y_range = y_max - y_min
    forehead_cutoff = y_min + y_range * 0.30

    for i in range(n):
        pt = points[i]
        prev_pt = points[(i - 1) % n]
        next_pt = points[(i + 1) % n]
        tangent = np.array([next_pt[0] - prev_pt[0], next_pt[1] - prev_pt[1]], dtype=np.float64)
        tn = np.linalg.norm(tangent)
        if tn < 1e-6:
            snapped.append(pt)
            continue
        tangent /= tn
        normal = np.array([-tangent[1], tangent[0]])

        to_centroid = np.array([centroid[0] - pt[0], centroid[1] - pt[1]], dtype=np.float64)
        if np.dot(normal, to_centroid) > 0:
            normal = -normal

        is_forehead = pt[1] < forehead_cutoff

        if is_forehead:
            radius = 60
            search_dirs = [1]
            fallback_dirs = [-1]
            fallback_radius = 15
        else:
            radius = 15
            search_dirs = [-1, 1]
            fallback_dirs = []
            fallback_radius = 0

        best_dist = float("inf")
        best_pt = pt

        for sign in search_dirs:
            for d in range(1, radius + 1):
                sx = int(round(pt[0] + sign * d * normal[0]))
                sy = int(round(pt[1] + sign * d * normal[1]))
                if 0 <= sx < edges.shape[1] and 0 <= sy < edges.shape[0]:
                    if edges[sy, sx] > 0:
                        best_dist = d
                        best_pt = (float(sx), float(sy))
                        break
            if best_dist != float("inf"):
                break

        if best_dist == float("inf"):
            for sign in fallback_dirs:
                for d in range(1, fallback_radius + 1):
                    sx = int(round(pt[0] + sign * d * normal[0]))
                    sy = int(round(pt[1] + sign * d * normal[1]))
                    if 0 <= sx < edges.shape[1] and 0 <= sy < edges.shape[0]:
                        if edges[sy, sx] > 0:
                            best_dist = d
                            best_pt = (float(sx), float(sy))
                            break
                if best_dist != float("inf"):
                    break

        snapped.append(best_pt)

    return np.array(snapped, dtype=np.float32)


def normalize_contour(points):
    points = points.astype(np.float64)
    idx_top = np.argmin(points[:, 1])
    idx_bottom = np.argmax(points[:, 1])
    top = points[idx_top]
    bottom = points[idx_bottom]

    dy = bottom[1] - top[1]
    dx = bottom[0] - top[0]
    angle = math.degrees(math.atan2(dx, dy))

    centroid = np.mean(points, axis=0)
    centered = points - centroid

    angle_rad = math.radians(-angle)
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
    rotated = centered @ rot.T

    face_height = np.max(rotated[:, 1]) - np.min(rotated[:, 1])
    if face_height > 0:
        rotated /= face_height

    return rotated


def resample_contour(points, n_points):
    points = np.asarray(points, dtype=np.float64)
    diffs = np.diff(points, axis=0)
    segment_lengths = np.sqrt(np.sum(diffs ** 2, axis=1))
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = cumulative[-1]

    if total < 1e-8:
        return np.tile(points[0], (n_points, 1))

    target_positions = np.linspace(0, total, n_points, endpoint=False)
    idx = np.searchsorted(cumulative, target_positions, side="right") - 1
    idx = np.clip(idx, 0, len(points) - 2)

    seg_start = cumulative[idx]
    seg_len = np.where(segment_lengths[idx] > 1e-8, segment_lengths[idx], 1e-8)
    t = np.clip((target_positions - seg_start) / seg_len, 0, 1)

    resampled = points[idx] + t[:, np.newaxis] * (points[idx + 1] - points[idx])
    return resampled.astype(np.float32)


def oval_width(y):
    return 0.35 * np.sqrt(np.maximum(0, 1 - (y / 0.52) ** 2))


def round_width(y):
    return 0.43 * np.sqrt(np.maximum(0, 1 - (y / 0.50) ** 2))


def square_width(y):
    w = np.full_like(y, 0.40, dtype=np.float64)
    chin = y > 0.38
    w[chin] = 0.40 - 0.35 * ((y[chin] - 0.38) / 0.12)
    return np.maximum(w, 0.06)


def rectangle_width(y):
    w = np.full_like(y, 0.32, dtype=np.float64)
    chin = y > 0.35
    w[chin] = 0.32 - 0.27 * ((y[chin] - 0.35) / 0.15)
    return np.maximum(w, 0.05)


def heart_width(y):
    gauss = 0.04 + 0.35 * np.exp(-((y + 0.08) ** 2) / (2 * 0.15 ** 2))
    forehead_floor = 0.28 - 0.20 * np.abs(y + 0.5)
    return np.maximum(gauss, forehead_floor)


def diamond_width(y):
    return 0.12 + 0.28 * np.exp(-(y ** 2) / (2 * 0.18 ** 2))


WIDTH_FUNCS = {
    "Oval": oval_width,
    "Round": round_width,
    "Square": square_width,
    "Rectangle": rectangle_width,
    "Heart": heart_width,
    "Diamond": diamond_width,
}


def generate_reference_contour(w_func, n_points=100):
    half = n_points // 2
    y_dense = np.linspace(-0.5, 0.5, 500, dtype=np.float64)
    x_dense = w_func(y_dense)
    right_dense = np.column_stack([x_dense, y_dense])
    left_dense = np.column_stack([-x_dense[::-1], y_dense[::-1]])
    dense = np.vstack([right_dense, left_dense])
    return resample_contour(dense, n_points)


REFERENCE_CONTOURS = {
    name: generate_reference_contour(WIDTH_FUNCS[name], RESAMPLE_POINTS)
    for name in SHAPE_NAMES
}


def chamfer_distance(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    diff_ab = a[:, np.newaxis, :] - b[np.newaxis, :, :]
    dists_ab = np.sqrt(np.sum(diff_ab ** 2, axis=2))
    ab = np.mean(np.min(dists_ab, axis=1))

    diff_ba = b[:, np.newaxis, :] - a[np.newaxis, :, :]
    dists_ba = np.sqrt(np.sum(diff_ba ** 2, axis=2))
    ba = np.mean(np.min(dists_ba, axis=1))

    return ab + ba


def classify(contour):
    errors = {}
    for name in SHAPE_NAMES:
        errors[name] = chamfer_distance(contour, REFERENCE_CONTOURS[name])

    scores = {name: 1.0 / max(e, 1e-8) for name, e in errors.items()}
    total = sum(scores.values())
    confidences = {name: (s / total) * 100 for name, s in scores.items()}
    best = max(confidences, key=confidences.get)
    return best, confidences


def draw_contour(image, points, color=(0, 255, 0), thickness=2):
    pts = np.round(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [pts], True, color, thickness)


if __name__ == "__main__":
    print("Starting camera... Press 'q' to quit.")

    cap = None
    for idx in range(3):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            break
    if cap is None or not cap.isOpened():
        print("Could not open any camera. Exiting.")
        exit(1)

    frame_count = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval_ms = int(1000.0 / fps)

    while True:
        success, image = cap.read()
        if not success:
            break

        frame_count += 1
        timestamp_ms = frame_count * frame_interval_ms

        image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
        h, w, _ = image.shape
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if result.face_landmarks:
            face_landmarks = result.face_landmarks[0]

            roll = pitch = yaw = 0.0
            if result.facial_transformation_matrixes:
                roll, pitch, yaw = angles_from_matrix(
                    result.facial_transformation_matrixes[0]
                )

            is_straight = abs(roll) < 12 and abs(pitch) < 15 and abs(yaw) < 15

            if not is_straight:
                cv2.putText(
                    image, "Please look straight at the camera!",
                    (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                )
                cv2.imshow("Face Shape Detector", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            raw_contour = extract_contour(face_landmarks, w, h)
            contour = raw_contour

            if SNAP_TO_EDGES:
                contour = snap_to_edges(raw_contour, gray)

            normalized = normalize_contour(contour)
            resampled = resample_contour(normalized, RESAMPLE_POINTS)

            best_shape, confidences = classify(resampled)

            draw_contour(image, contour, (0, 255, 0), 2)

            snap_label = "ON" if SNAP_TO_EDGES else "OFF"
            cv2.putText(
                image, f"Snap: {snap_label} | Match: {best_shape} ({confidences[best_shape]:.1f}%)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )

            y_offset = 60
            for shape in SHAPE_NAMES:
                conf = confidences[shape]
                color = (0, 255, 0) if shape == best_shape else (255, 255, 255)
                cv2.putText(
                    image, f"{shape}: {conf:.1f}%",
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                )
                y_offset += 20

        cv2.imshow("Face Shape Detector", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
