"""YOLOv3 FastAPI Backend"""
from fastapi import FastAPI, File, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
import numpy as np, sys, os
sys.path.append(os.path.join(os.path.dirname(__file__),'..','model'))
from yolov3_model import mock_detect, ARCHITECTURE, COCO_CLASSES, ANCHORS

app = FastAPI(title="YOLOv3 API", description="Real-time Object Detection with YOLOv3", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def root(): return {"message":"YOLOv3 Object Detection API","docs":"/docs"}

@app.get("/health")
def health(): return {"status":"healthy","model":"YOLOv3","speed":"~45 FPS (GPU)"}

@app.get("/model-info")
def info():
    return {**ARCHITECTURE,"anchors":ANCHORS,
            "paper":"Redmon & Farhadi (2018) YOLOv3: An Incremental Improvement",
            "key_features":["Multi-scale detection","Darknet-53 backbone","Residual blocks","Skip connections"],
            "vs_yolov2":["3 detection scales instead of 1","Better small object detection","Logistic classifiers instead of softmax"]}

@app.post("/detect/random")
def detect_random(conf_threshold: float = Query(default=0.5, ge=0.1, le=1.0)):
    return {"success":True, **mock_detect(conf_threshold=conf_threshold)}

@app.post("/detect")
async def detect(file: UploadFile = File(...), conf_threshold: float = Query(default=0.5)):
    return {"success":True,"filename":file.filename, **mock_detect(conf_threshold=conf_threshold)}

@app.get("/classes")
def classes(): return {"classes":COCO_CLASSES,"num_classes":len(COCO_CLASSES)}

@app.get("/anchors")
def anchors(): return {"anchors":ANCHORS,"description":"9 anchor boxes across 3 scales"}

if __name__ == "__main__":
    import uvicorn; uvicorn.run(app, host="0.0.0.0", port=8004)
