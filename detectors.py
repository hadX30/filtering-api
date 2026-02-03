import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os

class Detectors:
    def __init__(self):
        # Initialize MediaPipe Face Landmarker
        model_path = 'face_landmarker.task'
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file {model_path} not found. Please download it.")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(base_options=base_options,
                                               output_face_blendshapes=False,
                                               output_facial_transformation_matrixes=False,
                                               num_faces=5,
                                               min_face_detection_confidence=0.5)
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def is_blurry(self, image, threshold=100) -> (bool, float):
        """
        Check if identifying image is blurry using the variance of the Laplacian.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        return score < threshold, score

    def _detect_faces(self, image):
        """
        Detect faces in the image and return detection result.
        This allows reuse of face detection across multiple checks.
        """
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        return self.landmarker.detect(mp_image)

    def _compute_face_brightness(self, image, face_detection_result):
        """
        Compute average brightness of face regions.
        Returns None if no valid face regions found.
        """
        if not face_detection_result.face_landmarks:
            return None
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        face_brightnesses = []
        
        for landmarks in face_detection_result.face_landmarks:
            # Get bounding box of face using min/max of landmark coordinates
            x_coords = [lm.x for lm in landmarks]
            y_coords = [lm.y for lm in landmarks]
            
            # Convert normalized coordinates to pixel coordinates
            x_min = int(min(x_coords) * w)
            x_max = int(max(x_coords) * w)
            y_min = int(min(y_coords) * h)
            y_max = int(max(y_coords) * h)
            
            # Ensure coordinates are within image bounds
            x_min = max(0, x_min)
            x_max = min(w, x_max)
            y_min = max(0, y_min)
            y_max = min(h, y_max)
            
            # Extract face region and compute mean brightness
            if x_max > x_min and y_max > y_min:
                face_region = gray[y_min:y_max, x_min:x_max]
                face_brightnesses.append(np.mean(face_region))
        
        return np.mean(face_brightnesses) if face_brightnesses else None

    def check_exposure(self, image, over_thresh=200, under_thresh=50, face_detection_result=None):
        """
        Check if image is overexposed or underexposed using face-aware brightness or percentile-based method.
        
        Args:
            image: Input image
            over_thresh: Threshold for overexposure (0-255)
            under_thresh: Threshold for underexposure (0-255)
            face_detection_result: Pre-computed face detection result (optional)
        
        Returns:
            (status, score) where status is 'normal', 'overexposed', or 'underexposed'
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Strategy 1: Face-aware exposure (priority)
        if face_detection_result is None:
            face_detection_result = self._detect_faces(image)
        
        face_brightness = self._compute_face_brightness(image, face_detection_result)
        if face_brightness is not None:
            # Use face brightness for exposure check
            if face_brightness > over_thresh:
                return 'overexposed', face_brightness
            elif face_brightness < under_thresh:
                return 'underexposed', face_brightness
            return 'normal', face_brightness
        
        # Strategy 2: Percentile-based fallback (for images without faces)
        # Use percentiles to ignore outliers (e.g., large dark suits or bright backgrounds)
        p10 = np.percentile(gray, 10)  # 10th percentile
        p90 = np.percentile(gray, 90)  # 90th percentile
        
        # Check if most of the image is too dark
        if p90 < under_thresh:
            return 'underexposed', p90
        # Check if most of the image is too bright
        elif p10 > over_thresh:
            return 'overexposed', p10
        
        # Return mean as the score for normal images
        return 'normal', np.mean(gray)

    def compute_skew(self, image) -> float:
        """
        Compute skew angle using Probabilistic Hough Transform.
        Only returns an angle if there is strong consensus (peak) around the horizon.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Use Canny
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # HoughLinesP to get precise segments
        min_line_length = image.shape[1] / 3.0 # Lines must be at least 1/3 of image width
        max_line_gap = 20
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=min_line_length, maxLineGap=max_line_gap)

        if lines is None:
            return 0.0

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Calculate angle in degrees
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            
            # We assume the user is trying to take a horizontal photo.
            # So we only care about angles close to 0 (horizon).
            if abs(angle) < 45:
                angles.append(angle)
        
        if not angles:
            return 0.0
            
        # Filter: keep angles close to the median
        median_angle = np.median(angles)
        valid_angles = [a for a in angles if abs(a - median_angle) < 5.0]
        
        if len(valid_angles) < 2: # Need at least 2 consistent lines
            return 0.0
            
        return np.mean(valid_angles)

    def detect_closed_eyes(self, image, threshold=0.15, face_detection_result=None) -> bool:
        """
        Detect if eyes are closed using MediaPipe Face Mesh landmarks.
        
        Args:
            image: Input image
            threshold: EAR threshold (below this value, eyes are considered closed)
            face_detection_result: Pre-computed face detection result (optional)
        
        Returns:
            True if any person has both eyes closed, False otherwise
        """
        if face_detection_result is None:
            detection_result = self._detect_faces(image)
        else:
            detection_result = face_detection_result
        
        if not detection_result.face_landmarks:
            return False # No face found -> Assume OK (don't reject)

        for landmarks in detection_result.face_landmarks:
            # Indices for eyes (Standard 468 landmarks)
            # Left Eye: 33, 160, 158, 133, 153, 144
            # Right Eye: 362, 385, 387, 263, 373, 380
            LEFT_EYE = [33, 160, 158, 133, 153, 144]
            RIGHT_EYE = [362, 385, 387, 263, 373, 380]

            left_ear = self._calculate_ear(landmarks, LEFT_EYE)
            right_ear = self._calculate_ear(landmarks, RIGHT_EYE)

            # Check if BOTH eyes are closed? Or ANY?
            # Usually for a photo, if anyone has eyes closed, it might be bad.
            # But let's say: if a person has BOTH eyes closed, it's bad.
            # If one eye is closed, maybe winking?
            # User said "closed eyes pics".
            
            if left_ear < threshold and right_ear < threshold:
                 return True
        
        return False

    def _calculate_ear(self, landmarks, indices):
        # MediaPipe landmarks are objects with x, y, z normalized
        def dist(i1, i2):
            p1 = landmarks[i1]
            p2 = landmarks[i2]
            # using x and y only (normalized)
            return np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p2.x, p2.y]))

        # Vertical distances
        v1 = dist(indices[1], indices[5])
        v2 = dist(indices[2], indices[4])
        
        # Horizontal distance
        h = dist(indices[0], indices[3])
        
        if h == 0: return 0.0

        ear = (v1 + v2) / (2.0 * h)
        return ear
