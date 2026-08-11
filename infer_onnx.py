"""
ONNX Runtime을 이용한 YOLO 추론 + OpenCV 시각화
COCO bus.jpg 샘플 이미지 사용
"""

import os
import urllib.request

import cv2
import numpy as np
import onnxruntime as ort


# --------------------------------------------------------------------------
# 설정 (본인 환경에 맞게 수정)
# --------------------------------------------------------------------------
ONNX_PATH = "yolo26n.onnx"   # 본인 onnx 파일 경로
IMG_SIZE = 640                # export 시 사용한 imgsz와 동일해야 함
CONF_THRESH = 0.25
IOU_THRESH = 0.45

# COCO 80 클래스 이름
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


# --------------------------------------------------------------------------
# 1. 샘플 이미지 준비
# --------------------------------------------------------------------------
def prepare_bus_image(save_path="bus.jpg"):
    if os.path.exists(save_path):
        print(f"[INFO] 이미 존재하는 이미지 사용: {save_path}")
        return save_path

    urls = [
        "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
        "https://ultralytics.com/images/bus.jpg",
    ]
    for url in urls:
        try:
            print(f"[INFO] 다운로드 시도: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp, open(save_path, "wb") as f:
                f.write(resp.read())
            print(f"[INFO] 다운로드 성공: {save_path}")
            return save_path
        except Exception as e:
            print(f"[WARN] 다운로드 실패 ({url}): {e}")

    raise RuntimeError("bus.jpg 다운로드에 모두 실패했습니다. 직접 파일을 준비해 IMG_PATH를 지정하세요.")


# --------------------------------------------------------------------------
# 2. 전처리 (letterbox resize)
# --------------------------------------------------------------------------
def letterbox(img, new_shape=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = new_shape - new_unpad[0], new_shape - new_unpad[1]
    dw /= 2
    dh /= 2

    resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (left, top)


def preprocess(img, img_size=640):
    img_padded, ratio, (pad_x, pad_y) = letterbox(img, img_size)
    img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_chw = np.transpose(img_norm, (2, 0, 1))  # HWC -> CHW
    img_batch = np.expand_dims(img_chw, axis=0)  # add batch dim
    return np.ascontiguousarray(img_batch), ratio, (pad_x, pad_y)


# --------------------------------------------------------------------------
# 3. 후처리 (박스 디코딩 + NMS)
# --------------------------------------------------------------------------
def xywh2xyxy(boxes):
    xyxy = np.copy(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
    return xyxy


def postprocess(output, ratio, pad, orig_shape, conf_thresh=0.25, iou_thresh=0.45):
    # output shape: (1, 4+num_classes, num_boxes) -> (num_boxes, 4+num_classes)
    preds = output[0]
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # (num_boxes, 4+num_classes)로 정렬

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(class_scores)), class_ids]

    mask = confidences > conf_thresh
    boxes_xywh = boxes_xywh[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    if len(boxes_xywh) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

    boxes_xyxy = xywh2xyxy(boxes_xywh)

    # letterbox 패딩/스케일 복원 (원본 이미지 좌표로 변환)
    pad_x, pad_y = pad
    boxes_xyxy[:, [0, 2]] -= pad_x
    boxes_xyxy[:, [1, 3]] -= pad_y
    boxes_xyxy /= ratio

    h, w = orig_shape[:2]
    boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, w)
    boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, h)

    # NMS (cv2.dnn.NMSBoxes는 xywh 형식을 받으므로 변환)
    boxes_for_nms = boxes_xyxy.copy()
    boxes_for_nms[:, 2] -= boxes_for_nms[:, 0]
    boxes_for_nms[:, 3] -= boxes_for_nms[:, 1]

    indices = cv2.dnn.NMSBoxes(
        boxes_for_nms.tolist(), confidences.tolist(), conf_thresh, iou_thresh
    )
    if len(indices) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

    indices = np.array(indices).flatten()
    return boxes_xyxy[indices], confidences[indices], class_ids[indices]


# --------------------------------------------------------------------------
# 4. 시각화
# --------------------------------------------------------------------------
def draw_detections(img, boxes, confidences, class_ids, class_names=COCO_CLASSES):
    for box, conf, cls_id in zip(boxes, confidences, class_ids):
        x1, y1, x2, y2 = map(int, box)
        label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        text = f"{label} {conf:.2f}"

        color = (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(img, text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return img


# --------------------------------------------------------------------------
# 5. 메인 실행
# --------------------------------------------------------------------------
if __name__ == "__main__":
    img_path = prepare_bus_image()
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 불러올 수 없습니다: {img_path}")

    # ONNX Runtime 세션 생성
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # 전처리
    input_tensor, ratio, pad = preprocess(img, IMG_SIZE)

    # 추론
    outputs = session.run([output_name], {input_name: input_tensor})
    output = outputs[0]

    # 후처리
    boxes, confidences, class_ids = postprocess(
        output, ratio, pad, img.shape, conf_thresh=CONF_THRESH, iou_thresh=IOU_THRESH
    )

    print(f"[INFO] 검출 개수: {len(boxes)}")
    for box, conf, cls_id in zip(boxes, confidences, class_ids):
        name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
        print(f"  - {name}: conf={conf:.3f}, box={box.astype(int).tolist()}")

    # 시각화
    result_img = draw_detections(img.copy(), boxes, confidences, class_ids)
    cv2.imshow("YOLO ONNX Runtime Inference", result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()