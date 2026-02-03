import cv2
import numpy as np

class Correctors:
    def deskew(self, image, angle):
        """
        Rotate the image to correct skew and zoom/crop to remove black borders.
        """
        if angle == 0:
            return image
            
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Calculate rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Perform rotation
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
        
        # Crop/Zoom to remove black borders
        # For small angles, we can estimate the crop.
        # We need to crop enough to remove the black wedges.
        
        # Convert angle to radians
        rad = np.deg2rad(abs(angle))
        
        # Calculate new width/height that fits inside the rotated image without borders
        # Formula for largest rectangle in rotated rectangle:
        # side = w / (cos(a) + sin(a) * w/h) ... simplified estimation for cropping:
        
        sin_a = np.sin(rad)
        cos_a = np.cos(rad)
        
        # New dimensions to crop from the center
        # We want to keep the aspect ratio roughly the same or just crop to valid area.
        # A safe crop approach:
        
        n_w = int(w * cos_a - h * sin_a)
        n_h = int(h * cos_a - w * sin_a)
        
        # Ensure we don't go negative (shouldn't for small angles < 45)
        n_w = max(1, n_w)
        n_h = max(1, n_h)
        
        # Calculate crop coordinates
        start_x = (w - n_w) // 2
        start_y = (h - n_h) // 2
        
        cropped = rotated[start_y:start_y+n_h, start_x:start_x+n_w]
        
        # Optional: Resize back to original size? User asked for "zooming", which might imply scaling back up.
        zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)
        
        return zoomed
