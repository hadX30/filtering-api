import os
import cv2
from detectors import Detectors
from correctors import Correctors
import shutil
from datetime import datetime

class ImageProcessor:
    def __init__(self, input_dir, output_dir, blur_thresh=100, exp_over=200, exp_under=50, eye_thresh=0.15):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.blur_thresh = blur_thresh
        self.exp_over = exp_over
        self.exp_under = exp_under
        self.eye_thresh = eye_thresh
        
        self.detectors = Detectors()
        self.correctors = Correctors()
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        # Create subdirectories for organized output check failures
        self.reject_dir = os.path.join(output_dir, 'rejected')
        os.makedirs(self.reject_dir, exist_ok=True)
        # Directory for successfully processed/corrected images
        self.success_dir = os.path.join(output_dir, 'clean')
        os.makedirs(self.success_dir, exist_ok=True)
        
        # Setup log file with datetime
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_path = os.path.join(output_dir, f'run_{timestamp}.log')
        with open(self.log_path, 'w') as f:
            f.write(f"--- Processing Run: {input_dir} ---\n")
            f.write(f"Parameters: Blur<{blur_thresh}, Exp>{exp_over}|<{exp_under}, Eye %<{eye_thresh}\n")
            f.write("-" * 50 + "\n")

    def log(self, message):
        print(message)
        with open(self.log_path, 'a') as f:
            f.write(message + "\n")

    def process_all(self):
        images = [f for f in os.listdir(self.input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        images.sort()
        
        self.log(f"Found {len(images)} images to process...")
        
        for img_name in images:
            img_path = os.path.join(self.input_dir, img_name)
            self.process_image(img_path, img_name)

    def process_image(self, img_path, img_name):
        try:
            image = cv2.imread(img_path)
            if image is None:
                self.log(f"[ERROR] Could not load {img_name}")
                return

            rejection_reasons = []

            # Detect faces once and reuse for both exposure and eye checks
            face_result = self.detectors._detect_faces(image)

            # 1. Blur Detection
            is_blurry, blur_score = self.detectors.is_blurry(image, self.blur_thresh)
            if is_blurry:
                rejection_reasons.append(f"Blurry (score: {blur_score:.2f})")

            # 2. Exposure Detection (using face detection result)
            exposure_status, exp_score = self.detectors.check_exposure(
                image, self.exp_over, self.exp_under, face_detection_result=face_result
            )
            if exposure_status != 'normal':
                rejection_reasons.append(f"{exposure_status.capitalize()} (score: {exp_score:.2f})")

            # 3. Closed Eye Detection (using face detection result)
            if self.detectors.detect_closed_eyes(image, self.eye_thresh, face_detection_result=face_result):
                rejection_reasons.append("Closed Eyes")

            # If rejected, save to rejection folder with reason in filename or log
            if rejection_reasons:
                reason_str = ', '.join(rejection_reasons)
                self.log(f"[REJECT] {img_name}: {reason_str}")
                shutil.copy(img_path, os.path.join(self.reject_dir, img_name))
                return

            # 4. Skew Detection & Correction
            skew_angle = self.detectors.compute_skew(image)
            fix_msg = ""
            
            if abs(skew_angle) > 5.0:
                rejection_reasons.append(f"Excessive Skew ({skew_angle:.2f} deg > 5.0 deg)")
            
            # Re-check rejection reasons after skew check
            if rejection_reasons:
                reason_str = ', '.join(rejection_reasons)
                self.log(f"[REJECT] {img_name}: {reason_str}")
                shutil.copy(img_path, os.path.join(self.reject_dir, img_name))
                return

            if abs(skew_angle) > 0.5: # Threshold to apply correction
                fix_msg = f" -> Deskewed & Zoomed ({skew_angle:.2f} deg)"
                image = self.correctors.deskew(image, skew_angle)
            
            # Save processed image to success folder
            save_path = os.path.join(self.success_dir, img_name)
            cv2.imwrite(save_path, image)
            self.log(f"[ACCEPT] {img_name}{fix_msg}")

        except Exception as e:
            self.log(f"[ERROR] {img_name}: {str(e)}")
