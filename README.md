# Monocular Depth Estimation with Scene Segmentation

A unified pipeline fusing **MiDaS (DPT-Large)** for relative depth estimation and **DeepLabV3+ (ResNet-101)** for semantic segmentation.

## Features
- Unified inference pipeline for depth and segmentation.
- Per-class depth statistics (mean, median, min, max, std).
- Jet-colored depth visualization and segmentation-overlay.
- ONNX export and dynamic quantization script included for 2x speedup.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
### 1. Run Pipeline
To process an image and get per-class depth statistics:
```bash
PYTHONPATH=. python3 monodepth_seg/main.py --image path/to/image.jpg
```

### 2. Export & Optimize (ONNX)
To convert PyTorch models to quantized ONNX models:
```bash
PYTHONPATH=. python3 monodepth_seg/optimize.py
```

## Project Structure
- `monodepth_seg/pipeline.py`: The core fusion class.
- `monodepth_seg/models/`: Loading logic for MiDaS and DeepLabV3.
- `monodepth_seg/utils/`: Pre-processing, normalization, and stats logic.
- `monodepth_seg/optimize.py`: Script for ONNX conversion and quantization.
