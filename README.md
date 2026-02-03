# Image Filter & Corrector

An automated tool designed for event photographers to efficiently filter and correct large batches of photos. It helps streamline the post-processing workflow by automatically identifying problematic images (blur, exposure issues, closed eyes) and applying basic corrections like deskewing.

## 🚀 Features & Techniques

### 1. Intelligent Filtering
The tool automatically analyzes images and sorts them based on quality. Images that do not meet the defined criteria are moved to a `rejected` folder.

- **Blur Detection**:
  - Uses the **Variance of Laplacian** method to detect motion blur or focus issues.
  - Images with a variance score below the threshold (default: 20.0) are flagged as blurry.

- **Exposure Analysis**:
  - Calculates the **Mean Brightness** of the image to detect lighting issues.
  - Flags images as:
    - **Overexposed** (too bright, > 200)
    - **Underexposed** (too dark, < 50)

- **Closed Eye Detection**:
  - Utilizes **MediaPipe Face Landmarker** to detect facial landmarks with high precision.
  - Computes the **Eye Aspect Ratio (EAR)** to determine if eyes are closed.
  - Flags images where subjects appear to have both eyes closed (e.g., blinking).

### 2. Automatic Correction
Images that pass the initial quality checks are processed for further improvements:

- **Skew Correction (Deskewing)**:
  - Detects the horizon/skew angle using **Probabilistic Hough Transform** on edge-detected images.
  - Automatically rotates the image to straighten the horizon.
  - Smartly crops and zooms the rotated image to remove black borders while maintaining the original aspect ratio.
  - **Note**: Images with excessive skew (> 5 degrees) are rejected to avoid extreme cropping artifacts.

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd image-filter
    ```

2.  **Install dependencies:**
    Ensure you have Python installed (3.8+ recommended), then run:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Model File:**
    Ensure the `face_landmarker.task` file is present in the root directory. This model is required for the closed eye detection feature. If it is missing, you will need to download the MediaPipe Face Landmarker task file.

## 💻 Usage

Run the main script to process your images. The script will generate a new timestamped output directory for each run.

### Basic Usage
To process images in the default `images` directory and save results to `processed_images`:

```bash
python main.py
```

### Advanced Usage (Custom Arguments)
You can customize the input/output directories and detection thresholds to fine-tune the filtering process:

```bash
python main.py --input_dir /path/to/raw_photos \
               --output_dir /path/to/save_results \
               --blur_thresh 25.0 \
               --ear_thresh 0.18
```

### Command Line Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--input_dir` | str | `images` | Directory containing input images. |
| `--output_dir` | str | `processed_images` | Base directory for output. A timestamped folder will be created inside. |
| `--blur_thresh` | float | `20.0` | Laplacian variance threshold. Lower = stricter (more blurry images rejected). |
| `--exp_over` | float | `200.0` | Threshold for overexposure (0-255). |
| `--exp_under` | float | `50.0` | Threshold for underexposure (0-255). |
| `--ear_thresh` | float | `0.15` | Eye Aspect Ratio threshold. Below this, eyes are considered closed. |

## 📂 Output Structure

After running the script, you will find a new directory in your specified output folder (e.g., `processed_images_2024-01-26_10-30-00`). Inside, the images are organized as follows:

- **`clean/`**: Contains images that passed all checks. If skew was detected (but < 5 degrees), the corrected version is saved here.
- **`rejected/`**: Contains images that failed one or more checks.
- **`run_YYYY-MM-DD_HH-MM-SS.log`**: A log file detailing the analysis result for every image, including rejection reasons and correction details.
