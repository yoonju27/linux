from ultralytics import YOLO

# 모델 로드
model = YOLO("yolo26n.pt")

# ONNX로 export
model.export(format="onnx")