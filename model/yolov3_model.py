"""
YOLOv3: You Only Look Once v3
Paper: Redmon & Farhadi (2018) "YOLOv3: An Incremental Improvement"
Single-stage real-time object detection at 3 scales
"""
import numpy as np

COCO_CLASSES = ['person','bicycle','car','motorbike','aeroplane','bus','train','truck',
    'boat','traffic light','fire hydrant','stop sign','parking meter','bench','bird',
    'cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack',
    'umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball',
    'kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket',
    'bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple',
    'sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair',
    'sofa','pottedplant','bed','diningtable','toilet','tvmonitor','laptop','mouse',
    'remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator',
    'book','clock','vase','scissors','teddy bear','hair drier','toothbrush']

ANCHORS = {
    "large": [(116,90),(156,198),(373,326)],
    "medium": [(30,61),(62,45),(59,119)],
    "small": [(10,13),(16,30),(33,23)]
}

ARCHITECTURE = {
    "name": "YOLOv3",
    "backbone": "Darknet-53",
    "total_params": 61_949_149,
    "detection_scales": 3,
    "grid_sizes": ["13×13 (large)","26×26 (medium)","52×52 (small)"],
    "anchors_per_scale": 3,
    "total_anchors": 9,
    "input_size": "416×416",
    "num_classes": 80,
    "framework": "PyTorch/Darknet"
}

def mock_detect(image_w=416, image_h=416, conf_threshold=0.5):
    n = np.random.randint(1, 9)
    detections = []
    for i in range(n):
        cls_id = int(np.random.randint(0, min(20, len(COCO_CLASSES))))
        conf = float(np.random.uniform(conf_threshold, 1.0))
        x1 = int(np.random.uniform(0, 0.7) * image_w)
        y1 = int(np.random.uniform(0, 0.7) * image_h)
        x2 = min(int(x1 + np.random.uniform(0.05, 0.4)*image_w), image_w-1)
        y2 = min(int(y1 + np.random.uniform(0.05, 0.4)*image_h), image_h-1)
        scale = np.random.choice(["large_13x13", "medium_26x26", "small_52x52"])
        detections.append({
            "id": i+1, "class_id": cls_id,
            "class_name": COCO_CLASSES[cls_id],
            "confidence": round(conf, 3),
            "bbox": {"x1":x1,"y1":y1,"x2":x2,"y2":y2,"width":x2-x1,"height":y2-y1},
            "detected_at_scale": scale,
            "objectness": float(round(np.random.uniform(0.7,1.0),3))
        })
    detections.sort(key=lambda x: x['confidence'], reverse=True)
    return {"num_detections": len(detections), "detections": detections,
            "conf_threshold": conf_threshold, "model": "YOLOv3",
            "processing_time_ms": float(round(np.random.uniform(20, 50), 1))}

if __name__ == "__main__":
    result = mock_detect()
    print(f"YOLOv3 detected {result['num_detections']} objects in {result['processing_time_ms']}ms")
    for d in result['detections']:
        print(f"  {d['class_name']:20s} {d['confidence']:.2f} @ {d['detected_at_scale']}")
