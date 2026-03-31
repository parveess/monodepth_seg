import argparse
import cv2
import os
import json
import numpy as np
from monodepth_seg.pipeline import DepthSegmentationPipeline

def main():
    parser = argparse.ArgumentParser(description="Monocular Depth & Segmentation Pipeline")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--output_dir", type=str, default="output", help="Directory to save results")
    args = parser.parse_args()
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        
    pipeline = DepthSegmentationPipeline()
    print(f"Running inference on {args.image}...")
    results = pipeline.run_inference(args.image)
    
    # Save visualizations
    base_name = os.path.basename(args.image).split('.')[0]
    
    # Combined view: [Original | Depth | Overlay]
    original = cv2.imread(args.image)
    combined = np.hstack((original, results['depth_color'], results['overlay_img']))
    
    cv2.imwrite(os.path.join(args.output_dir, f"{base_name}_combined.jpg"), combined)
    cv2.imwrite(os.path.join(args.output_dir, f"{base_name}_depth.png"), results['depth_norm'])
    
    # Save statistics
    with open(os.path.join(args.output_dir, f"{base_name}_stats.json"), 'w') as f:
        json.dump(results['stats'], f, indent=4)
        
    print(f"Results saved to {args.output_dir}/")
    print("Depth Statistics (Mean values per class):")
    for cls, data in results['stats'].items():
        print(f"  - {cls}: {data['mean']:.2f}")

if __name__ == "__main__":
    main()
