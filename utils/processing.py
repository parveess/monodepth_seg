import cv2
import numpy as np
import torch

def normalize_depth(depth_map):
    """Normalize relative depth for visualization (0-255)."""
    depth_min = depth_map.min()
    depth_max = depth_map.max()
    depth_norm = (depth_map - depth_min) / (depth_max - depth_min)
    return (depth_norm * 255).astype(np.uint8)

def compute_per_class_stats(depth_map, seg_mask, classes):
    """Calculate depth statistics (mean, std, min, max) for each segmented class."""
    stats = {}
    unique_ids = np.unique(seg_mask)
    
    for class_id in unique_ids:
        if class_id == 0: # Skip background if needed
            continue
            
        mask = (seg_mask == class_id)
        class_depths = depth_map[mask]
        
        if len(class_depths) > 0:
            class_name = classes[class_id] if class_id < len(classes) else f"ID_{class_id}"
            stats[class_name] = {
                "mean": float(np.mean(class_depths)),
                "std": float(np.std(class_depths)),
                "min": float(np.min(class_depths)),
                "max": float(np.max(class_depths)),
                "median": float(np.median(class_depths))
            }
            
    return stats

def create_color_overlay(image, depth_norm, seg_mask):
    """Create a blended visualization of depth and segmentation."""
    depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
    
    # Overlay segmentation contours
    contours_img = image.copy()
    unique_ids = np.unique(seg_mask)
    for class_id in unique_ids:
        if class_id == 0: continue
        mask = (seg_mask == class_id).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(contours_img, contours, -1, (0, 255, 0), 2)
        
    return depth_color, contours_img
