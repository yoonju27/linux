"""
YOLO PyTorch(.pt) vs ONNX(.onnx) 결과 동등성 검증 (COCO 샘플 이미지 자동 준비 포함)
"""

import os
import glob
import urllib.request
import numpy as np


# --------------------------------------------------------------------------
# 0. 테스트 이미지 준비 (COCO 샘플 다운로드, 실패 시 더미 이미지 생성)
# --------------------------------------------------------------------------
def prepare_sample_image(save_dir="test_images"):
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "coco_sample.jpg")

    if os.path.exists(save_path):
        print(f"[INFO] 이미 존재하는 샘플 이미지 사용: {save_path}")
        return save_path

    urls = [
        "http://images.cocodataset.org/val2017/000000039769.jpg",
        "https://images.cocodataset.org/val2017/000000039769.jpg",
        "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
    ]

    for url in urls:
        try:
            print(f"[INFO] 다운로드 시도: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as response, open(save_path, "wb") as f:
                f.write(response.read())
            print(f"[INFO] 다운로드 성공: {save_path}")
            return save_path
        except Exception as e:
            print(f"[WARN] 다운로드 실패 ({url}): {e}")

    # 전부 실패하면 더미 이미지 생성 (완전 오프라인 환경 대응)
    print("[WARN] 모든 다운로드 실패. 랜덤 더미 이미지를 생성합니다.")
    try:
        from PIL import Image
    except ImportError:
        os.system("pip install pillow --break-system-packages -q")
        from PIL import Image

    dummy = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    Image.fromarray(dummy).save(save_path)
    print(f"[INFO] 더미 이미지 생성 완료: {save_path}")
    return save_path


# --------------------------------------------------------------------------
# 1. 매칭/비교 유틸
# --------------------------------------------------------------------------
def box_iou(box1, box2):
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    lt = np.maximum(box1[:, None, :2], box2[None, :, :2])
    rb = np.minimum(box1[:, None, 2:], box2[None, :, 2:])
    wh = np.clip(rb - lt, a_min=0, a_max=None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_detections(boxes_a, boxes_b, iou_thresh=0.5):
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return [], list(range(len(boxes_a))), list(range(len(boxes_b)))

    iou_mat = box_iou(boxes_a, boxes_b)
    matches, used_a, used_b = [], set(), set()
    flat_idx = np.dstack(np.unravel_index(np.argsort(-iou_mat, axis=None), iou_mat.shape))[0]

    for i, j in flat_idx:
        i, j = int(i), int(j)
        if i in used_a or j in used_b:
            continue
        if iou_mat[i, j] < iou_thresh:
            break
        matches.append((i, j))
        used_a.add(i)
        used_b.add(j)

    unmatched_a = [i for i in range(len(boxes_a)) if i not in used_a]
    unmatched_b = [j for j in range(len(boxes_b)) if j not in used_b]
    return matches, unmatched_a, unmatched_b


def extract_dets(result):
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    return boxes, confs, classes


# --------------------------------------------------------------------------
# 2. 메인 비교 로직
# --------------------------------------------------------------------------
def compare_models(pt_path, onnx_path, source, imgsz=640, conf=0.25, iou=0.5, match_iou=0.5, device="cpu"):
    from ultralytics import YOLO

    print(f"[INFO] PyTorch 모델 로드: {pt_path}")
    model_pt = YOLO(pt_path)

    print(f"[INFO] ONNX 모델 로드: {onnx_path}")
    model_onnx = YOLO(onnx_path)

    if os.path.isdir(source):
        image_paths = sorted(
            glob.glob(os.path.join(source, "*.jpg"))
            + glob.glob(os.path.join(source, "*.png"))
            + glob.glob(os.path.join(source, "*.jpeg"))
        )
    elif os.path.isfile(source):
        image_paths = [source]
    else:
        image_paths = sorted(glob.glob(source))

    if not image_paths:
        raise FileNotFoundError(f"이미지가 없습니다: {source}")

    print(f"[INFO] 총 {len(image_paths)}장 비교 시작 (imgsz={imgsz}, conf={conf}, iou={iou})\n")

    all_coord_errors, all_conf_errors = [], []
    total_class_mismatch = total_matched = total_unmatched_pt = total_unmatched_onnx = 0

    for img_path in image_paths:
        res_pt = model_pt.predict(source=img_path, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
        res_onnx = model_onnx.predict(source=img_path, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]

        boxes_pt, confs_pt, cls_pt = extract_dets(res_pt)
        boxes_onnx, confs_onnx, cls_onnx = extract_dets(res_onnx)

        matches, unmatched_pt, unmatched_onnx = match_detections(boxes_pt, boxes_onnx, iou_thresh=match_iou)

        img_coord_errors, img_conf_errors, img_class_mismatch = [], [], 0

        for i, j in matches:
            coord_err = np.mean(np.abs(boxes_pt[i] - boxes_onnx[j]))
            conf_err = abs(confs_pt[i] - confs_onnx[j])
            img_coord_errors.append(coord_err)
            img_conf_errors.append(conf_err)
            if cls_pt[i] != cls_onnx[j]:
                img_class_mismatch += 1

        all_coord_errors.extend(img_coord_errors)
        all_conf_errors.extend(img_conf_errors)
        total_class_mismatch += img_class_mismatch
        total_matched += len(matches)
        total_unmatched_pt += len(unmatched_pt)
        total_unmatched_onnx += len(unmatched_onnx)

        mean_coord = np.mean(img_coord_errors) if img_coord_errors else float("nan")
        mean_conf = np.mean(img_conf_errors) if img_conf_errors else float("nan")
        print(
            f"- {os.path.basename(img_path)}: 매칭 {len(matches)}개 | "
            f"좌표오차(px) 평균 {mean_coord:.3f} | 신뢰도오차 평균 {mean_conf:.4f} | "
            f"클래스불일치 {img_class_mismatch} | 미매칭(pt/onnx) {len(unmatched_pt)}/{len(unmatched_onnx)}"
        )

    # 전체 요약
    print("\n" + "=" * 60)
    print("전체 요약 (Overall Summary)")
    print("=" * 60)
    print(f"총 매칭된 검출 수            : {total_matched}")
    print(f"pt에만 존재 (onnx 누락)      : {total_unmatched_pt}")
    print(f"onnx에만 존재 (onnx 추가검출) : {total_unmatched_onnx}")
    print(f"클래스 불일치 개수            : {total_class_mismatch}")

    if all_coord_errors:
        arr = np.array(all_coord_errors)
        print(f"\n박스 좌표 오차 (픽셀, L1 평균 기준)")
        print(f"  평균: {arr.mean():.4f} | 최대: {arr.max():.4f} | 표준편차: {arr.std():.4f}")
    else:
        print("\n박스 좌표 오차: 매칭된 검출 없음")

    if all_conf_errors:
        arr = np.array(all_conf_errors)
        print(f"\n신뢰도 오차")
        print(f"  평균: {arr.mean():.5f} | 최대: {arr.max():.5f} | 표준편차: {arr.std():.5f}")
    else:
        print("\n신뢰도 오차: 매칭된 검출 없음")

    print("=" * 60)


# --------------------------------------------------------------------------
# 3. 실행부 — 여기 pt/onnx 경로만 본인 파일명으로 바꾸세요
# --------------------------------------------------------------------------
if __name__ == "__main__":
    PT_PATH = "yolo26n.pt"       # 본인 파일 경로로 수정
    ONNX_PATH = "yolo26n.onnx"   # 본인 파일 경로로 수정

    sample_img = prepare_sample_image()

    compare_models(
        pt_path=PT_PATH,
        onnx_path=ONNX_PATH,
        source=sample_img,
        imgsz=640,
        conf=0.25,
        iou=0.5,
        match_iou=0.5,
        device="cpu",
    )