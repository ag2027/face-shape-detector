# Face Shape Detection: Contour Polygon + Chamfer Distance

## Summary
Replace the current "width signature" approach (which uses all 478 interior landmarks and hardcoded ideal signatures) with a geometry-based classifier: extract the face-oval contour landmarks, optionally snap them to Canny edge boundaries, normalize, and match against reference shape contours via **Chamfer distance**.

## Root Cause Analysis
1. **Interior landmarks dilute the contour signal** — the width signature includes eyes, nose, mouth points, not just face outline
2. **Oval is the mathematical "average"** — its ideal signature sits mid-range, so Euclidean distance favors it for almost any non-extreme face
3. **No actual boundary extraction** — the code never identifies the face silhouette; it just bins x-coordinates

## Decisions Made
- **Distance metric**: Chamfer Distance (best balance of local shape discrimination and real-time performance)
- **Boundary source**: MediaPipe face-oval landmarks + Canny edge snapping (hybrid, as user requested)
- **Replace entirely**: Remove width-signature approach; no fallback to old classifier

---

## Tasks

### 1. Define face-oval contour landmark indices
MediaPipe's 478-landmark model provides 36 face-oval points that form a closed loop:
```
[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
```
Path: counterclockwise from top-forehead (10) → right temple/jaw → chin (152) → left jaw/temple → back to forehead.

- Define `FACE_OVAL_INDICES` constant
- Extract these 36 points as `[(x1,y1), ..., (x36,y36)]` in pixel coordinates

### 2. Add optional Canny edge snapping
For each contour landmark, search along the surface normal for the nearest Canny edge pixel:
- Compute Canny edge map on the grayscale face region
- For each contour point `p_i`, compute the local tangent direction from neighbors `p_{i-1}` and `p_{i+1}`, then the normal
- Search ±15px along the normal for the nearest edge pixel
- If found and within threshold, replace `p_i` with the snapped pixel
- If no edge found, keep original landmark (graceful degradation)

This step is **configurable** — add a `SNAP_TO_EDGES = True` flag so it can be toggled without code changes.

### 3. Contour normalization
Before matching, normalize the extracted contour:
- **Center**: subtract centroid so contour is centered at (0,0)
- **Scale**: divide by face length (distance from forehead-top `lm[0]` to chin `lm[18]`) → scale-invariant
- **Rotate**: rotate so the forehead→chin axis is vertical → rotation-invariant (within ±12° already enforced by pose check)

### 4. Define reference shape contours
Create normalized reference contours for each of the 6 shapes. Each is a 36-point set in normalized coordinates (face_length=1, centered, vertical). Define parametric generators, not hardcoded point lists:

| Shape    | Key geometry |
|----------|-------------|
| Oval     | Ellipse, aspect ratio ~0.68 |
| Round    | Wider ellipse, aspect ratio ~0.85 |
| Square   | Straight jaw corners, flat chin bottom, width ≈ length |
| Rectangle| Like square but elongated (length > width by ~20%) |
| Heart    | Wide at cheekbones/temples, narrow pointed chin, widest band above midpoint |
| Diamond  | Widest at exact midpoint (cheekbones), narrow forehead and narrow pointed chin |

Generate each reference contour as 36 points matching the same arc-length distribution as MediaPipe landmarks (denser sampling around the jaw/chin).

### 5. Implement Chamfer distance classification
For an extracted contour `C` and each reference contour `R`:
```
chamfer(C, R) = (1/|C|) * Σ min_dist(c_i, R) + (1/|R|) * Σ min_dist(r_j, C)
```
- `min_dist(point, contour)` = Euclidean distance to nearest point in the contour
- Use OpenCV's `cv2.matchShapes` as baseline, but the primary classifier is Chamfer
- Convert distances to confidence percentages via softmax (same as current code)

### 6. Remove old width-signature code
- Delete `extract_width_signature()` function
- Delete `IDEAL_SIGNATURES` dictionary
- Delete `get_rotated_poly()` function (was only used for shape overlay drawing)
- Delete the overlay drawing logic (ellipse/polylines based on `best_shape`)

### 7. Add contour visualization overlay
Draw the extracted (and optionally snapped) contour polygon on the camera feed:
- Green 2px polyline showing the extracted face outline
- Small circles at each landmark position (optional, toggleable)
- This gives visual feedback on whether the contour is correct

### 8. Update UI labels and layout
- Keep: shape name + confidence percentage display
- Keep: per-shape confidence breakdown
- Keep: pose validation ("look straight" warning)
- Remove: old shape overlay (replaced by contour visualization)
- Add: label showing "Snap: ON/OFF" indicator

---

## Edge Cases & Failure Modes
- **No face detected**: skip frame (already handled)
- **Non-straight pose**: skip classification, warn user (already handled)
- **Edge snapping fails** (no edges nearby): keep original landmark, classification still works
- **Partial occlusion**: MediaPipe still returns landmarks if face is >50% visible; classification degrades gracefully
- **Poor lighting**: edge map may be sparse → snapping finds fewer points → gracefully falls back to raw landmarks

## Validation
1. Run on real camera with your own face — expect Oval/Round distribution to shift away from Oval bias
2. Test with multiple people to verify shape discrimination
3. Visually inspect contour overlay matches actual face edges
4. Toggle `SNAP_TO_EDGES` on/off and compare confidence distributions
