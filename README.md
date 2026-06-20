# YOLOv3 - You Only Look Once v3

## Overview
YOLOv3 is a real-time object detection model using Darknet-53 backbone with multi-scale detection.

## Key Features
- 3 detection scales (13×13, 26×26, 52×52)
- 9 anchor boxes (3 per scale)
- 45+ FPS on GPU
- 80 COCO classes

## Architecture
- Backbone: Darknet-53 (53 conv layers with residual blocks)
- Detection heads at 3 scales
- 9 anchor boxes learned via k-means clustering

## API (port 8004)
```bash
uvicorn api.main:app --port 8004
```
Endpoints: /health, /model-info, /detect, /detect/random, /classes, /anchors

## Paper
Redmon, J., & Farhadi, A. (2018). YOLOv3: An incremental improvement.
