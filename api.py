"""
ITAR Image Filter API

REST API for image quality analysis and correction.
Exposes the image filtering functionality via HTTP endpoints.
"""

import io
import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import base64

from detectors import Detectors
from correctors import Correctors

app = FastAPI(
    title="ITAR Image Filter API",
    description="API for automated image quality filtering and correction for event photography",
    version="1.0.0"
)

# Initialize detectors and correctors once at startup
detectors = None
correctors = None


@app.on_event("startup")
async def startup_event():
    """Initialize the ML models on startup."""
    global detectors, correctors
    try:
        detectors = Detectors()
        correctors = Correctors()
    except FileNotFoundError as e:
        print(f"Warning: {e}")
        print("Some features may not be available.")


class AnalysisResult(BaseModel):
    """Response model for image analysis."""
    filename: str
    status: str  # 'accepted' or 'rejected'
    blur: dict
    exposure: dict
    closed_eyes: bool
    skew: dict
    rejection_reasons: List[str]
    correction_applied: Optional[str] = None


class ProcessingConfig(BaseModel):
    """Configuration for image processing thresholds."""
    blur_thresh: float = 20.0
    exp_over: float = 150.0
    exp_under: float = 75.0
    eye_thresh: float = 0.15
    max_skew: float = 5.0


def read_image_from_upload(file: UploadFile) -> np.ndarray:
    """Read an uploaded file into an OpenCV image."""
    contents = file.file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {file.filename}")
    return image


def encode_image_to_bytes(image: np.ndarray, format: str = ".jpg") -> bytes:
    """Encode an OpenCV image to bytes."""
    success, encoded = cv2.imencode(format, image)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode image")
    return encoded.tobytes()


@app.get("/")
async def root():
    """Health check and API info."""
    return {
        "service": "ITAR Image Filter API",
        "status": "running",
        "version": "1.0.0",
        "endpoints": {
            "/analyze": "POST - Analyze a single image",
            "/process": "POST - Process and optionally correct an image",
            "/batch/analyze": "POST - Analyze multiple images",
            "/config": "GET - Get default configuration"
        }
    }


@app.get("/config")
async def get_config():
    """Get default processing configuration."""
    return ProcessingConfig()


@app.post("/analyze", response_model=AnalysisResult)
async def analyze_image(
    file: UploadFile = File(...),
    blur_thresh: float = Query(20.0, description="Blur detection threshold"),
    exp_over: float = Query(150.0, description="Overexposure threshold"),
    exp_under: float = Query(75.0, description="Underexposure threshold"),
    eye_thresh: float = Query(0.15, description="Eye aspect ratio threshold"),
    max_skew: float = Query(5.0, description="Maximum acceptable skew angle")
):
    """
    Analyze a single image for quality issues.

    Returns detailed analysis including:
    - Blur detection (score and status)
    - Exposure analysis (normal/over/under)
    - Closed eye detection
    - Skew angle measurement
    - Overall acceptance status
    """
    if detectors is None:
        raise HTTPException(status_code=503, detail="Detectors not initialized. Check if face_landmarker.task exists.")

    image = read_image_from_upload(file)
    rejection_reasons = []

    # Detect faces once for reuse
    face_result = detectors._detect_faces(image)

    # 1. Blur Detection
    is_blurry, blur_score = detectors.is_blurry(image, blur_thresh)
    blur_info = {"is_blurry": is_blurry, "score": round(blur_score, 2), "threshold": blur_thresh}
    if is_blurry:
        rejection_reasons.append(f"Blurry (score: {blur_score:.2f})")

    # 2. Exposure Detection
    exposure_status, exp_score = detectors.check_exposure(
        image, exp_over, exp_under, face_detection_result=face_result
    )
    exposure_info = {
        "status": exposure_status,
        "score": round(exp_score, 2),
        "over_threshold": exp_over,
        "under_threshold": exp_under
    }
    if exposure_status != 'normal':
        rejection_reasons.append(f"{exposure_status.capitalize()} (score: {exp_score:.2f})")

    # 3. Closed Eye Detection
    has_closed_eyes = detectors.detect_closed_eyes(image, eye_thresh, face_detection_result=face_result)
    if has_closed_eyes:
        rejection_reasons.append("Closed Eyes")

    # 4. Skew Detection
    skew_angle = detectors.compute_skew(image)
    skew_info = {
        "angle": round(skew_angle, 2),
        "exceeds_limit": abs(skew_angle) > max_skew,
        "correctable": 0.5 < abs(skew_angle) <= max_skew,
        "max_allowed": max_skew
    }
    if abs(skew_angle) > max_skew:
        rejection_reasons.append(f"Excessive Skew ({skew_angle:.2f}° > {max_skew}°)")

    # Determine overall status
    status = "rejected" if rejection_reasons else "accepted"
    correction_applied = None
    if status == "accepted" and skew_info["correctable"]:
        correction_applied = f"Deskew ({skew_angle:.2f}°)"

    return AnalysisResult(
        filename=file.filename,
        status=status,
        blur=blur_info,
        exposure=exposure_info,
        closed_eyes=has_closed_eyes,
        skew=skew_info,
        rejection_reasons=rejection_reasons,
        correction_applied=correction_applied
    )


@app.post("/process")
async def process_image(
    file: UploadFile = File(...),
    blur_thresh: float = Query(20.0, description="Blur detection threshold"),
    exp_over: float = Query(150.0, description="Overexposure threshold"),
    exp_under: float = Query(75.0, description="Underexposure threshold"),
    eye_thresh: float = Query(0.15, description="Eye aspect ratio threshold"),
    max_skew: float = Query(5.0, description="Maximum acceptable skew angle"),
    return_image: bool = Query(True, description="Return processed image if accepted"),
    output_format: str = Query("jpg", description="Output format: jpg or png")
):
    """
    Process a single image: analyze and optionally correct.

    If the image passes all quality checks:
    - Returns the (possibly corrected) image if return_image=True
    - Returns analysis JSON if return_image=False

    If the image fails quality checks:
    - Returns 422 with rejection reasons
    """
    if detectors is None:
        raise HTTPException(status_code=503, detail="Detectors not initialized. Check if face_landmarker.task exists.")

    image = read_image_from_upload(file)
    rejection_reasons = []

    # Detect faces once for reuse
    face_result = detectors._detect_faces(image)

    # 1. Blur Detection
    is_blurry, blur_score = detectors.is_blurry(image, blur_thresh)
    if is_blurry:
        rejection_reasons.append(f"Blurry (score: {blur_score:.2f})")

    # 2. Exposure Detection
    exposure_status, exp_score = detectors.check_exposure(
        image, exp_over, exp_under, face_detection_result=face_result
    )
    if exposure_status != 'normal':
        rejection_reasons.append(f"{exposure_status.capitalize()} (score: {exp_score:.2f})")

    # 3. Closed Eye Detection
    if detectors.detect_closed_eyes(image, eye_thresh, face_detection_result=face_result):
        rejection_reasons.append("Closed Eyes")

    # Early rejection
    if rejection_reasons:
        raise HTTPException(
            status_code=422,
            detail={
                "filename": file.filename,
                "status": "rejected",
                "reasons": rejection_reasons
            }
        )

    # 4. Skew Detection
    skew_angle = detectors.compute_skew(image)
    correction_applied = None

    if abs(skew_angle) > max_skew:
        raise HTTPException(
            status_code=422,
            detail={
                "filename": file.filename,
                "status": "rejected",
                "reasons": [f"Excessive Skew ({skew_angle:.2f}° > {max_skew}°)"]
            }
        )

    # Apply correction if needed
    if abs(skew_angle) > 0.5:
        image = correctors.deskew(image, skew_angle)
        correction_applied = f"Deskewed ({skew_angle:.2f}°)"

    # Return result
    if return_image:
        ext = f".{output_format.lower()}"
        media_type = "image/jpeg" if output_format.lower() == "jpg" else "image/png"
        img_bytes = encode_image_to_bytes(image, ext)

        headers = {
            "X-Correction-Applied": correction_applied or "none",
            "X-Original-Filename": file.filename
        }

        return StreamingResponse(
            io.BytesIO(img_bytes),
            media_type=media_type,
            headers=headers
        )
    else:
        return {
            "filename": file.filename,
            "status": "accepted",
            "correction_applied": correction_applied
        }


@app.post("/batch/analyze")
async def batch_analyze(
    files: List[UploadFile] = File(...),
    blur_thresh: float = Query(20.0, description="Blur detection threshold"),
    exp_over: float = Query(150.0, description="Overexposure threshold"),
    exp_under: float = Query(75.0, description="Underexposure threshold"),
    eye_thresh: float = Query(0.15, description="Eye aspect ratio threshold"),
    max_skew: float = Query(5.0, description="Maximum acceptable skew angle")
):
    """
    Analyze multiple images in batch.

    Returns a summary with:
    - Individual results for each image
    - Statistics (total, accepted, rejected counts)
    """
    if detectors is None:
        raise HTTPException(status_code=503, detail="Detectors not initialized. Check if face_landmarker.task exists.")

    results = []
    accepted_count = 0
    rejected_count = 0
    error_count = 0

    for file in files:
        try:
            # Reset file position for each read
            file.file.seek(0)

            image = read_image_from_upload(file)
            rejection_reasons = []

            # Detect faces once for reuse
            face_result = detectors._detect_faces(image)

            # Run all checks
            is_blurry, blur_score = detectors.is_blurry(image, blur_thresh)
            if is_blurry:
                rejection_reasons.append(f"Blurry ({blur_score:.2f})")

            exposure_status, exp_score = detectors.check_exposure(
                image, exp_over, exp_under, face_detection_result=face_result
            )
            if exposure_status != 'normal':
                rejection_reasons.append(f"{exposure_status.capitalize()} ({exp_score:.2f})")

            if detectors.detect_closed_eyes(image, eye_thresh, face_detection_result=face_result):
                rejection_reasons.append("Closed Eyes")

            skew_angle = detectors.compute_skew(image)
            if abs(skew_angle) > max_skew:
                rejection_reasons.append(f"Excessive Skew ({skew_angle:.2f}°)")

            status = "rejected" if rejection_reasons else "accepted"
            if status == "accepted":
                accepted_count += 1
            else:
                rejected_count += 1

            results.append({
                "filename": file.filename,
                "status": status,
                "reasons": rejection_reasons,
                "blur_score": round(blur_score, 2),
                "exposure": {"status": exposure_status, "score": round(exp_score, 2)},
                "skew_angle": round(skew_angle, 2)
            })

        except Exception as e:
            error_count += 1
            results.append({
                "filename": file.filename,
                "status": "error",
                "error": str(e)
            })

    return {
        "summary": {
            "total": len(files),
            "accepted": accepted_count,
            "rejected": rejected_count,
            "errors": error_count
        },
        "results": results
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
