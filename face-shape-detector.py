import cv2
import math
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

# --- 1. INITIALIZATION ---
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

# --- 2. HELPER FUNCTIONS ---
def get_dist(p1, p2):
    """Euclidean distance between two points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def to_px(landmark, w, h):
    """Convert a normalized MediaPipe landmark to pixel coordinates."""
    return int(landmark.x * w), int(landmark.y * h)


def get_rotated_poly(cx, cy, width, height, angle, shape_type):
    """Generate points for a shape and rotate them to match the face tilt."""
    pts = []
    if shape_type == "Diamond":
        pts = np.array(
            [[cx, cy - height // 2], [cx + width // 2, cy],
             [cx, cy + height // 2], [cx - width // 2, cy]],
            dtype=np.float32,
        )
    elif shape_type == "Heart":
        pts = np.array(
            [
                [cx, cy + height // 2],
                [cx - width // 2, cy - height // 6],
                [cx - width // 4, cy - height // 2],
                [cx, cy - height // 4],
                [cx + width // 4, cy - height // 2],
                [cx + width // 2, cy - height // 6],
            ],
            dtype=np.float32,
        )
    elif shape_type in ["Square", "Rectangle"]:
        rect = ((cx, cy), (width, height), angle)
        box = cv2.boxPoints(rect)
        return np.asarray(box, dtype=np.int32).reshape(-1, 1, 2)

    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    pts_rotated = cv2.transform(pts.reshape(1, -1, 2), M)[0]
    return np.asarray(pts_rotated, dtype=np.int32).reshape(-1, 1, 2)


def angles_from_matrix(mat):
    """Extract roll, pitch, yaw (degrees) from a 4x4 pose matrix."""
    r = np.asarray(mat).reshape(4, 4)[:3, :3]
    roll = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    pitch = math.degrees(math.atan2(-r[2, 0], math.hypot(r[2, 1], r[2, 2])))
    yaw = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return roll, pitch, yaw


# --- 3. IDEAL RATIO PROFILES ---
# f1: Length/Cheeks, f2: Forehead/Cheeks, f3: Jaw/Cheeks, f4: Jaw/Forehead
IDEAL_PROFILES = {
    "Oval":      [1.50, 1.00, 0.85, 0.85],
    "Round":     [1.10, 1.00, 0.85, 0.85],
    "Square":    [1.15, 1.00, 1.00, 1.00],
    "Rectangle": [1.55, 1.00, 1.00, 1.00],
    "Heart":     [1.50, 1.15, 0.70, 0.61],
    "Diamond":   [1.50, 0.80, 0.80, 1.00],
}

if __name__ == "__main__":
    print("Starting camera... Press 'q' to quit.")

    # Try a few camera indices so headless/no-camera situations fail gracefully.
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

        # Mirror view and convert BGR -> RGB for MediaPipe.
        image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
        h, w, _ = image.shape

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # Convert back for OpenCV drawing.
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if result.face_landmarks:
            face_landmarks = result.face_landmarks[0]
            pt = lambda idx: to_px(face_landmarks[idx], w, h)

            L10 = pt(10)      # Top of forehead
            L152 = pt(152)    # Bottom of chin
            L21 = pt(21)      # Left forehead edge
            L251 = pt(251)    # Right forehead edge
            L127 = pt(127)    # Left cheekbone
            L356 = pt(356)    # Right cheekbone
            L172 = pt(172)    # Left jaw outer
            L397 = pt(397)    # Right jaw outer

            # --- POSE VALIDATION ---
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

            # --- MEASUREMENTS & RATIOS ---
            face_length = get_dist(L10, L152)
            forehead_w = get_dist(L21, L251)
            cheek_w = get_dist(L127, L356)
            jaw_w = get_dist(L172, L397)

            if cheek_w == 0 or forehead_w == 0:
                cv2.imshow("Face Shape Detector", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            f1 = face_length / cheek_w
            f2 = forehead_w / cheek_w
            f3 = jaw_w / cheek_w
            f4 = jaw_w / forehead_w
            features = [f1, f2, f3, f4]

            # --- CONFIDENCE CALCULATION ---
            errors = {}
            for shape, ideal in IDEAL_PROFILES.items():
                error = math.sqrt(sum((a - b) ** 2 for a, b in zip(features, ideal)))
                errors[shape] = error

            # Softmax of negative squared error -> 0-100% probabilities.
            exp_scores = {shape: math.exp(-error) for shape, error in errors.items()}
            total = sum(exp_scores.values())
            confidences = {
                shape: (score / total) * 100 for shape, score in exp_scores.items()
            }
            best_shape = max(confidences, key=confidences.get)

            # --- VISUAL OVERLAY ---
            cx = (L10[0] + L152[0]) // 2
            cy = (L10[1] + L152[1]) // 2
            overlay_w = int(cheek_w * 1.15)
            overlay_h = int(face_length * 1.05)

            if best_shape in ["Oval", "Round"]:
                axes = (overlay_w // 2, overlay_h // 2)
                cv2.ellipse(image, (cx, cy), axes, roll, 0, 360, (0, 255, 0), 2)
            else:
                pts = get_rotated_poly(cx, cy, overlay_w, overlay_h, roll, best_shape)
                cv2.polylines(image, [pts], True, (0, 255, 0), 2)

            # --- UI TEXT ---
            cv2.putText(
                image, f"Match: {best_shape} ({confidences[best_shape]:.1f}%)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )

            y_offset = 60
            for shape, conf in confidences.items():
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
