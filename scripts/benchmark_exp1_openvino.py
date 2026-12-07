import glob
import json
import statistics
import time
import cv2
import numpy as np
import openvino as ov

MODEL_PATH = "/config/model_cache/yolov9t-320-fp16.xml"
N_FRAMES = 50
WARMUP = 15
REPS = 5
COOLDOWN_MAX_S = 90
COOLDOWN_TARGET_C = 64.0

# Buscar frames reais (incluindo subpastas de clips/thumbs do Frigate)
jpgs = sorted(glob.glob("/media/frigate/clips/**/*.jpg", recursive=True))[:N_FRAMES]
tensors = []
for p in jpgs:
    img = cv2.imread(p)
    if img is None:
        continue
    img = cv2.resize(img, (320, 320))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    arr = img.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW (1,3,320,320)
    tensors.append(arr)

if len(tensors) < 10:
    rng = np.random.default_rng(42)
    tensors = [rng.random((1, 3, 320, 320), dtype=np.float32) for _ in range(N_FRAMES)]
    frame_source = f"synthetic_fp32_seed42 ({len(tensors)} tensors)"
else:
    frame_source = f"real_frigate_snapshots ({len(tensors)} unique)"


def read_temp():
    for path in ("/sys/class/thermal/thermal_zone0/temp", "/sys/class/thermal/thermal_zone1/temp"):
        try:
            v = float(open(path).read().strip())
            return round(v / 1000.0 if v > 200 else v, 1)
        except Exception:
            pass
    return None


def cooldown(max_s=COOLDOWN_MAX_S, target_c=COOLDOWN_TARGET_C):
    t0 = time.time()
    while (time.time() - t0) < max_s:
        tc = read_temp()
        if tc is not None and tc <= target_c and (time.time() - t0) >= 15:
            break
        time.sleep(3)
    return round(time.time() - t0, 1), read_temp()


def pct(vals, p):
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


core = ov.Core()
avail_devices = core.available_devices
model = core.read_model(MODEL_PATH)

results = {
    "openvino_version": ov.__version__,
    "model": MODEL_PATH,
    "available_devices": avail_devices,
    "execution_order": ["CPU", "GPU"],
    "frame_source": frame_source,
    "n_frames_per_rep": len(tensors),
    "warmup": WARMUP,
    "reps": REPS,
    "cooldown_between_runs": {},
    "benchmarks": {},
}

# Ordem invertida: CPU primeiro (mais fria!), depois cooldown, depois GPU
for idx_dev, dev in enumerate(["CPU", "GPU"]):
    if idx_dev > 0:
        waited_s, temp_after_cd = cooldown()
        results["cooldown_between_runs"] = {
            "waited_s": waited_s,
            "temp_after_cooldown_c": temp_after_cd,
        }
    if dev not in avail_devices:
        results["benchmarks"][dev] = {"error": f"{dev} not in {avail_devices}"}
        continue

    dev_name = core.get_property(dev, "FULL_DEVICE_NAME")
    compiled = core.compile_model(model, dev)
    infer_req = compiled.create_infer_request()
    input_layer = compiled.input(0)

    temp_before_warmup = read_temp()
    for i in range(WARMUP):
        infer_req.infer({input_layer: tensors[i % len(tensors)]})

    temp_before = read_temp()
    all_ms = []
    rep_means = []
    for _ in range(REPS):
        rep_ms = []
        for arr in tensors:
            t0 = time.perf_counter()
            infer_req.infer({input_layer: arr})
            dt = (time.perf_counter() - t0) * 1000.0
            rep_ms.append(dt)
            all_ms.append(dt)
        rep_means.append(round(statistics.mean(rep_ms), 2))
    temp_after = read_temp()

    mean_ms = statistics.mean(all_ms)
    results["benchmarks"][dev] = {
        "full_device_name": dev_name,
        "total_inferences": len(all_ms),
        "mean_ms": round(mean_ms, 2),
        "sd_ms": round(statistics.stdev(all_ms), 2),
        "p50_ms": round(pct(all_ms, 50), 2),
        "p95_ms": round(pct(all_ms, 95), 2),
        "min_ms": round(min(all_ms), 2),
        "max_ms": round(max(all_ms), 2),
        "fps_theoretical": round(1000.0 / mean_ms, 2),
        "rep_means_ms": rep_means,
        "temp_before_warmup_c": temp_before_warmup,
        "temp_before_c": temp_before,
        "temp_after_c": temp_after,
    }

print(json.dumps(results, indent=2))
