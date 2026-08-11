"""
YOLO ONNX 모델 추론 속도 벤치마크 (Headless, CPU 전용)
- 시각화/팝업 없이 Latency & FPS만 측정
"""

import os
import time
import urllib.request

import cv2
import numpy as np
import onnxruntime as ort


# --------------------------------------------------------------------------
# 설정
# --------------------------------------------------------------------------
ONNX_PATH = "yolo26n.onnx"   # 본인 onnx 파일 경로로 수정
INPUT_SIZE = 640              # 전처리 해상도 (여기만 바꾸면 됨)
N_WARMUP = 5
N_TOTAL_RUNS = 100            # 웜업 포함 총 실행 횟수
IMG_PATH = "bus.jpg"


# --------------------------------------------------------------------------
# 1. 샘플 이미지 준비 (bus.jpg)
# --------------------------------------------------------------------------
def prepare_bus_image(save_path=IMG_PATH):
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

    raise RuntimeError("bus.jpg 다운로드 실패. 직접 이미지를 준비해 IMG_PATH를 지정하세요.")


# --------------------------------------------------------------------------
# 2. 전처리 (letterbox resize -> RGB -> Float32 -> Normalize -> CHW)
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


def preprocess(img, input_size=INPUT_SIZE):
    img_padded = letterbox(img, input_size)
    img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_chw = np.transpose(img_norm, (2, 0, 1))
    img_batch = np.expand_dims(img_chw, axis=0)
    return np.ascontiguousarray(img_batch)


# --------------------------------------------------------------------------
# 3. 벤치마크 실행
# --------------------------------------------------------------------------
def run_benchmark(onnx_path, img_path, input_size, n_warmup, n_total_runs):
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 불러올 수 없습니다: {img_path}")

    input_tensor = preprocess(img, input_size)

    latencies_ms = []

    for i in range(n_total_runs):
        t0 = time.perf_counter()
        session.run([output_name], {input_name: input_tensor})
        t1 = time.perf_counter()

        elapsed_ms = (t1 - t0) * 1000
        if i >= n_warmup:
            latencies_ms.append(elapsed_ms)

    return np.array(latencies_ms)


# --------------------------------------------------------------------------
# 4. 결과 출력 (콘솔 박스 포맷)
# --------------------------------------------------------------------------
def print_result_box(latencies_ms, input_size, n_measured):
    mean_latency = latencies_ms.mean()
    p50 = np.percentile(latencies_ms, 50)
    p95 = np.percentile(latencies_ms, 95)
    fps = 1000 / mean_latency

    lines = [
        "YOLO ONNX Runtime Benchmark (CPU, Headless)",
        "-" * 44,
        f"Input Size        : {input_size} x {input_size}",
        f"Measured Runs      : {n_measured}",
        f"Mean Latency        : {mean_latency:.2f} ms",
        f"p50 Latency (Median) : {p50:.2f} ms",
        f"p95 Latency (Tail)    : {p95:.2f} ms",
        f"FPS                : {fps:.2f}",
    ]

    width = max(len(line) for line in lines) + 4
    print("+" + "-" * width + "+")
    for idx, line in enumerate(lines):
        print("| " + line.ljust(width - 2) + " |")
        if idx == 0:
            print("+" + "-" * width + "+")
    print("+" + "-" * width + "+")


# --------------------------------------------------------------------------
# 5. 메인
# --------------------------------------------------------------------------
if __name__ == "__main__":
    img_path = prepare_bus_image()

    latencies_ms = run_benchmark(
        onnx_path=ONNX_PATH,
        img_path=img_path,
        input_size=INPUT_SIZE,
        n_warmup=N_WARMUP,
        n_total_runs=N_TOTAL_RUNS,
    )

    print_result_box(latencies_ms, INPUT_SIZE, len(latencies_ms))