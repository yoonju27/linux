"""
YOLO PyTorch(.pt) vs ONNX(.onnx) 추론 속도 벤치마크
"""

import os
import time
import urllib.request

import cv2
import numpy as np


# --------------------------------------------------------------------------
# 설정 (본인 환경에 맞게 수정)
# --------------------------------------------------------------------------
PT_PATH = "yolo26n.pt"
ONNX_PATH = "yolo26n.onnx"
IMG_SIZE = 640
CONF_THRESH = 0.25
IOU_THRESH = 0.45
N_WARMUP = 5          # 워밍업 횟수 (측정 제외)
N_RUNS = 50           # 실제 측정 반복 횟수
DEVICE = "cpu"        # pt 모델용, "cuda:0" 등으로 변경 가능
ONNX_PROVIDER = "CPUExecutionProvider"  # GPU면 "CUDAExecutionProvider"


# --------------------------------------------------------------------------
# 0. 샘플 이미지 준비 (bus.jpg)
# --------------------------------------------------------------------------
def prepare_bus_image(save_path="bus.jpg"):
    if os.path.exists(save_path):
        return save_path
    urls = [
        "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
        "https://ultralytics.com/images/bus.jpg",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp, open(save_path, "wb") as f:
                f.write(resp.read())
            return save_path
        except Exception as e:
            print(f"[WARN] 다운로드 실패 ({url}): {e}")
    raise RuntimeError("샘플 이미지 다운로드 실패. 직접 이미지를 준비하세요.")


# --------------------------------------------------------------------------
# 1. PyTorch 벤치마크 (ultralytics 사용)
# --------------------------------------------------------------------------
def benchmark_pt(pt_path, img_path, imgsz, conf, iou, device, n_warmup, n_runs):
    from ultralytics import YOLO

    print(f"[INFO] PyTorch 모델 로드: {pt_path}")
    model = YOLO(pt_path)

    # 워밍업
    for _ in range(n_warmup):
        model.predict(source=img_path, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)

    # 측정
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.predict(source=img_path, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms

    return np.array(times)


# --------------------------------------------------------------------------
# 2. ONNX Runtime 벤치마크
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
    return padded


def preprocess(img, img_size=640):
    img_padded = letterbox(img, img_size)
    img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_chw = np.transpose(img_norm, (2, 0, 1))
    img_batch = np.expand_dims(img_chw, axis=0)
    return np.ascontiguousarray(img_batch)


def benchmark_onnx(onnx_path, img_path, imgsz, provider, n_warmup, n_runs, include_preprocess=True):
    import onnxruntime as ort

    print(f"[INFO] ONNX 모델 로드: {onnx_path} (provider={provider})")
    session = ort.InferenceSession(onnx_path, providers=[provider])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    img = cv2.imread(img_path)
    input_tensor = preprocess(img, imgsz)  # 고정 입력 (순수 추론 속도만 측정하고 싶을 때)

    # 워밍업
    for _ in range(n_warmup):
        if include_preprocess:
            t = preprocess(img, imgsz)
            session.run([output_name], {input_name: t})
        else:
            session.run([output_name], {input_name: input_tensor})

    # 측정
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        if include_preprocess:
            t = preprocess(img, imgsz)  # 전처리 포함 (pt의 predict()와 공정 비교하려면 포함 권장)
            session.run([output_name], {input_name: t})
        else:
            session.run([output_name], {input_name: input_tensor})  # 순수 모델 forward만
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms

    return np.array(times)


# --------------------------------------------------------------------------
# 3. 결과 출력
# --------------------------------------------------------------------------
def print_stats(name, times):
    print(f"\n[{name}]")
    print(f"  평균   : {times.mean():.2f} ms")
    print(f"  중앙값 : {np.median(times):.2f} ms")
    print(f"  표준편차: {times.std():.2f} ms")
    print(f"  최소/최대: {times.min():.2f} / {times.max():.2f} ms")
    print(f"  FPS(평균 기준): {1000 / times.mean():.2f}")


# --------------------------------------------------------------------------
# 4. 메인 실행
# --------------------------------------------------------------------------
if __name__ == "__main__":
    img_path = prepare_bus_image()

    print(f"[INFO] 워밍업 {N_WARMUP}회, 측정 {N_RUNS}회 (imgsz={IMG_SIZE})\n")

    pt_times = benchmark_pt(
        PT_PATH, img_path, IMG_SIZE, CONF_THRESH, IOU_THRESH, DEVICE, N_WARMUP, N_RUNS
    )
    onnx_times = benchmark_onnx(
        ONNX_PATH, img_path, IMG_SIZE, ONNX_PROVIDER, N_WARMUP, N_RUNS, include_preprocess=True
    )

    print_stats("PyTorch (.pt)", pt_times)
    print_stats("ONNX Runtime (.onnx)", onnx_times)

    speedup = pt_times.mean() / onnx_times.mean()
    print(f"\n[요약] ONNX가 PyTorch 대비 {speedup:.2f}배 {'빠름' if speedup > 1 else '느림'}")