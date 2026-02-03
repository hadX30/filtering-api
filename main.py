import argparse
import os
from datetime import datetime
from processor import ImageProcessor

def main():
    parser = argparse.ArgumentParser(description="Image Quality Filter and Corrector")
    
    parser.add_argument('--input_dir', type=str, default='images', help='Directory containing input images')
    parser.add_argument('--output_dir', type=str, default='processed_images', help='Directory to save processed images')
    
    parser.add_argument('--blur_thresh', type=float, default=20.0, help='Laplacian variance threshold for blur detection')
    parser.add_argument('--exp_over', type=float, default=150.0, help='Threshold for overexposure')
    parser.add_argument('--exp_under', type=float, default=75.0, help='Threshold for underexposure')
    parser.add_argument('--eye_thresh', type=float, default=0.15, help='Eye Aspect Ratio threshold (below this is closed)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' not found.")
        return

    # Append datetime to output directory to ensure unique run folders
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    args.output_dir = f"{args.output_dir}_{timestamp}"

    print("Starting Image Processor...")
    print(f"Input: {args.input_dir}")
    print(f"Output: {args.output_dir}")
    
    processor = ImageProcessor(
        input_dir=args.input_dir, 
        output_dir=args.output_dir,

        blur_thresh=args.blur_thresh,
        exp_over=args.exp_over,
        exp_under=args.exp_under,
        eye_thresh=args.eye_thresh
    )
    
    processor.process_all()
    print("Processing complete.")

if __name__ == "__main__":
    main()
