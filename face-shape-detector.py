import cv2
import mediapipe as mp
import math
import numpy as np

# --- 1. INITIALIZATION ---
mp_face_mesh = mp.solutions.face_mesh
# refine_landmarks=True gives us better eye and lip contours if needed later
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

cap = cv2.VideoCapture(0)

# --- 2. HELPER FUNCTIONS ---
def get_dist(p1, p2):
    """Calculate Euclidean distance between two points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def get_rotated_poly(cx, cy, width, height, angle, shape_type):
    """Generate points for a shape and rotate them to match the face tilt."""
    pts = []
    if shape_type == "Diamond":
        pts = np.array([[cx, cy - height//2], [cx + width//2, cy], 
                        [cx, cy + height//2], [cx - width//2, cy]], dtype=np.float32)
    elif shape_type == "Heart":
        # A rough heart approximation
        pts = np.array([
            [cx, cy + height//2], [cx - width//2, cy - height//6],
            [cx - width//4, cy - height//2], [cx, cy - height//4],
            [cx + width//4, cy - height//2], [cx + width//2, cy - height//6]
        ], dtype=np.float32)
    elif shape_type in ["Square", "Rectangle"]:
        rect = ((cx, cy), (width, height), angle)
        box = cv2.boxPoints(rect)
        return np.int0(box) # boxPoints handles its own rotation
    
    # Apply 2D rotation matrix for custom polygons
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    pts_rotated = cv2.transform(pts.reshape(1, -1, 2), M)[0]
    return np.int0(pts_rotated)

# --- 3. IDEAL RATIO PROFILES ---
# f1: Length/Cheeks, f2: Forehead/Cheeks, f3: Jaw/Cheeks
IDEAL_PROFILES = {
    "Oval":      [1.5, 1.0, 0.8],
    "Round":     [1.1, 1.0, 0.8],
    "Square":    [1.1, 1.0, 1.0],
    "Rectangle": [1.5, 1.0, 1.0],
    "Heart":     [1.5, 1.2, 0.7],
    "Diamond":   [1.5, 0.8, 0.8]
}

print("Starting camera... Press 'q' to quit.")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    # Flip for mirror view and convert color
    image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
    h, w, c = image.shape
    
    results = face_mesh.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # Convert back for OpenCV drawing

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Extract Key Landmarks (normalized to pixel coordinates)
            def pt(idx):
                lm = face_landmarks.landmark[idx]
                return int(lm.x * w), int(lm.y * h)

            L10, L152 = pt(10), pt(152)       # Top of forehead, Bottom of chin
            L54, L284 = pt(54), pt(284)       # Left temple, Right temple
            L234, L454 = pt(234), pt(454)     # Left cheek edge, Right cheek edge
            L132, L361 = pt(132), pt(361)     # Left jaw angle, Right jaw angle
            L33, L263 = pt(33), pt(263)       # Left eye outer, Right eye outer

            # --- POSE VALIDATION ---
            # Calculate Tilt (Roll) using eyes
            dy = L263[1] - L33[1]
            dx = L263[0] - L33[0]
            angle = math.degrees(math.atan2(dy, dx))
            
            # Calculate Turn (Yaw) using eye-to-cheek distances
            dist_L = get_dist(L33, L234)
            dist_R = get_dist(L263, L454)
            yaw_diff = abs(dist_L - dist_R) / max(dist_L, dist_R)
            is_straight = abs(angle) < 12 and yaw_diff < 0.25

            if not is_straight:
                cv2.putText(image, "Please look straight at the camera!", (10, h - 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow('Face Shape Detector', image)
                if cv2.waitKey(5) & 0xFF == ord('q'): break
                continue

            # --- MEASUREMENTS & RATIOS ---
            face_length = get_dist(L10, L152)
            forehead_w = get_dist(L54, L284)
            cheek_w = get_dist(L234, L454)
            jaw_w = get_dist(L132, L361)

            f1 = face_length / cheek_w
            f2 = forehead_w / cheek_w
            f3 = jaw_w / cheek_w
            features = [f1, f2, f3]

            # --- CONFIDENCE CALCULATION ---
            errors = {}
            for shape, ideal in IDEAL_PROFILES.items():
                # Euclidean distance between actual ratios and ideal ratios
                error = math.sqrt(sum((a - b) ** 2 for a, b in zip(features, ideal)))
                errors[shape] = error
            
            # Invert error to get confidence percentage
            confidences = {}
            total_inv_error = sum(1 / (e + 0.001) for e in errors.values())
            for shape, error in errors.items():
                confidences[shape] = ((1 / (error + 0.001)) / total_inv_error) * 100
            
            best_shape = max(confidences, key=confidences.get)

            # --- VISUAL OVERLAY ---
            # Center point of the face
            cx = (L10[0] + L152[0]) // 2
            cy = (L10[1] + L152[1]) // 2
            
            # Scale the overlay slightly larger than the actual face for visibility
            overlay_w = int(cheek_w * 1.15)
            overlay_h = int(face_length * 1.05)

            if best_shape in ["Oval", "Round"]:
                axes = (overlay_w // 2, overlay_h // 2)
                cv2.ellipse(image, (cx, cy), axes, angle, 0, 360, (0, 255, 0), 2)
            else:
                pts = get_rotated_poly(cx, cy, overlay_w, overlay_h, angle, best_shape)
                cv2.polylines(image, [pts], True, (0, 255, 0), 2)

            # --- UI TEXT ---
            cv2.putText(image, f"Match: {best_shape} ({confidences[best_shape]:.1f}%)", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            y_offset = 60
            for shape, conf in confidences.items():
                color = (0, 255, 0) if shape == best_shape else (255, 255, 255)
                cv2.putText(image, f"{shape}: {conf:.1f}%", (10, y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                y_offset += 20

    cv2.imshow('Face Shape Detector', image)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()