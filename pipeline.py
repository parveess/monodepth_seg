import torch
import cv2
import numpy as np
from PIL import Image
from monodepth_seg.models.loaders import load_midas, load_deeplabv3, VOC_CLASSES
from monodepth_seg.utils.processing import normalize_depth, compute_per_class_stats, create_color_overlay

class DepthSegmentationPipeline:
    def __init__(self, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.midas, self.midas_transform = load_midas()
        self.midas.to(self.device).eval()
        
        self.seg_model, self.seg_preprocess = load_deeplabv3()
        self.seg_model.to(self.device).eval()
        
    def run_inference(self, image_path):
        """Perform depth and segmentation on a single image."""
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        
        # 1. Depth Inference
        input_batch = self.midas_transform(img_rgb).to(self.device)
        with torch.no_grad():
            prediction = self.midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        
        depth_map = prediction.cpu().numpy()
        depth_norm = normalize_depth(depth_map)
        
        # 2. Segmentation Inference
        input_image = Image.fromarray(img_rgb)
        input_tensor = self.seg_preprocess(input_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.seg_model(input_tensor)['out'][0]
        output_predictions = output.argmax(0).cpu().numpy()
        
        # Resize segmentation mask back to original image size
        seg_mask = cv2.resize(output_predictions.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        
        # 3. Fusion and Stats
        stats = compute_per_class_stats(depth_map, seg_mask, VOC_CLASSES)
        depth_color, overlay_img = create_color_overlay(img, depth_norm, seg_mask)
        
        return {
            "depth_map": depth_map,
            "depth_norm": depth_norm,
            "seg_mask": seg_mask,
            "depth_color": depth_color,
            "overlay_img": overlay_img,
            "stats": stats
        }

if __name__ == "__main__":
    # Example usage:
    # pipeline = DepthSegmentationPipeline()
    # results = pipeline.run_inference("test.jpg")
    pass
