#!/usr/bin/env python3
"""
Coletor continuo de telemetria e eventos do Frigate + Host (HAOS)
para o artigo de mestrado (PPGTIC/UFSC - IA na Borda em Hardware Legado).

Coleta:
  1) telemetria_sistema.csv (a cada 60s): latencia de inferencia, CPU/iGPU/RAM,
     temperatura, FPS por camera, reducao do pipeline em cascata, reconexoes/stalls.
  2) eventos_frigate.jsonl (a cada 5 min): metadados incrementais de eventos unicos
     para preservacao alem da janela de retencao do Frigate.
  3) Publica sensores temporarios sensor.artigo_* na API REST do Home Assistant
     para acompanhamento em tempo real na aba "Artigo IA" do painel Casa Pro.
"""

import csv
import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime, timezone

OUT_DIR = "/share/artigo_edge_ai"
CSV_PATH = os.path.join(OUT_DIR, "telemetria_sistema.csv")
EVENTS_PATH = os.path.join(OUT_DIR, "eventos_frigate.jsonl")
SEEN_PATH = os.path.join(OUT_DIR, ".seen_events.json")
TOKEN_PATH = os.path.join(OUT_DIR, ".ha_token")
HA_URL = "http://127.0.0.1:8123"

STATS_INTERVAL_S = 60
EVENTS_EVERY_N_TICKS = 5  # a cada 5 minutos
TARGET_HOURS = 72.0
CAMERAS = ["cam109", "camera_garagem", "camera_quintal"]


def fetch_frigate_json(endpoint: str):
    cmd = [
        "sudo", "docker", "exec", "app_ccab4aaf_frigate",
        "curl", "-sS", "--max-time", "8", f"http://localhost:5000{endpoint}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
    if res.returncode != 0 or not res.stdout.strip():
        return None
    return json.loads(res.stdout)


def read_cpu_temp_c():
    for path in (
        "/sys/class/thermal/thermal_zone0/temp",
        "/sys/class/thermal/thermal_zone1/temp",
    ):
        try:
            with open(path, "r", encoding="utf-8") as f:
                val = float(f.read().strip())
                return round(val / 1000.0 if val > 200 else val, 1)
        except Exception:
            continue
    return ""


def read_mem_mb():
    info = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
        total = info.get("MemTotal", 0) / 1024.0
        avail = info.get("MemAvailable", 0) / 1024.0
        return round(total - avail, 1), round(avail, 1)
    except Exception:
        return "", ""


def read_loadavg():
    try:
        with open("/proc/loadavg", "r", encoding="utf-8") as f:
            p = f.read().split()
            return float(p[0]), float(p[1])
    except Exception:
        return "", ""


def parse_pct(val):
    if val is None:
        return ""
    s = str(val).replace("%", "").strip()
    if s in ("", "-"):
        return ""
    try:
        return float(s)
    except ValueError:
        return ""


def build_header():
    cols = [
        "timestamp_iso", "epoch", "cpu_temp_c",
        "host_mem_used_mb", "host_mem_avail_mb", "host_load_1m", "host_load_5m",
        "frigate_uptime_s", "frigate_full_cpu_pct", "frigate_full_mem_pct",
        "detector_name", "detector_inference_ms", "detector_cpu_pct", "detector_mem_pct",
        "igpu_total_pct", "igpu_compute_pct", "igpu_dec_pct",
        "total_camera_fps", "total_process_fps", "total_skipped_fps", "total_detection_fps",
        "cascade_reduction_pct",
    ]
    for c in CAMERAS:
        cols.extend([
            f"{c}_cam_fps", f"{c}_det_fps", f"{c}_skip_fps",
            f"{c}_ffmpeg_cpu", f"{c}_detect_cpu",
            f"{c}_quality", f"{c}_reconnects_1h", f"{c}_stalls_1h",
        ])
    return cols


def collect_stats_row():
    stats = fetch_frigate_json("/api/stats")
    if not stats:
        return None, None

    now = datetime.now(timezone.utc).astimezone()
    mem_used, mem_avail = read_mem_mb()
    load1, load5 = read_loadavg()

    full_sys = (stats.get("cpu_usages") or {}).get("frigate.full_system") or {}
    detectors = stats.get("detectors") or {}
    det_name = next(iter(detectors.keys()), "")
    det = detectors.get(det_name) or {}

    gpus = stats.get("gpu_usages") or {}
    gpu = next(iter(gpus.values()), {}) if gpus else {}

    tot_cam = float(stats.get("camera_fps") or 0.0)
    tot_proc = float(stats.get("process_fps") or 0.0)
    tot_skip = float(stats.get("skipped_fps") or 0.0)
    tot_det = float(stats.get("detection_fps") or 0.0)
    cascade_red = round((1.0 - (tot_det / tot_cam)) * 100.0, 2) if tot_cam > 0 else 0.0

    temp_c = read_cpu_temp_c()
    frigate_cpu = parse_pct(full_sys.get("cpu"))
    frigate_mem = parse_pct(full_sys.get("mem"))
    inf_ms = det.get("inference_speed", "")
    igpu_tot = parse_pct(gpu.get("gpu"))
    igpu_comp = parse_pct(gpu.get("compute"))
    igpu_dec = parse_pct(gpu.get("dec"))

    row = [
        now.isoformat(timespec="seconds"),
        int(time.time()),
        temp_c,
        mem_used, mem_avail, load1, load5,
        (stats.get("service") or {}).get("uptime", ""),
        frigate_cpu, frigate_mem,
        det_name, inf_ms, parse_pct(det.get("cpu")), parse_pct(det.get("mem")),
        igpu_tot, igpu_comp, igpu_dec,
        tot_cam, tot_proc, tot_skip, tot_det, cascade_red,
    ]

    cams = stats.get("cameras") or {}
    cam_summary = {}
    total_stalls = 0
    total_reconn = 0
    for c in CAMERAS:
        cd = cams.get(c) or {}
        st = int(cd.get("stalls_last_hour") or 0)
        rc = int(cd.get("reconnects_last_hour") or 0)
        total_stalls += st
        total_reconn += rc
        cam_summary[c] = {
            "quality": cd.get("connection_quality", "unknown"),
            "stalls_1h": st,
            "reconnects_1h": rc,
            "fps": cd.get("camera_fps", 0),
        }
        row.extend([
            cd.get("camera_fps", ""),
            cd.get("detection_fps", ""),
            cd.get("skipped_fps", ""),
            parse_pct(cd.get("ffmpeg_cpu")),
            parse_pct(cd.get("detect_cpu")),
            cd.get("connection_quality", ""),
            rc, st,
        ])

    meta = {
        "timestamp": now.strftime("%d/%m %H:%M:%S"),
        "temp_c": temp_c,
        "frigate_cpu": frigate_cpu,
        "inf_ms": inf_ms,
        "igpu_tot": igpu_tot,
        "igpu_comp": igpu_comp,
        "igpu_dec": igpu_dec,
        "tot_cam": tot_cam,
        "tot_det": tot_det,
        "tot_skip": tot_skip,
        "cascade_red": cascade_red,
        "total_stalls": total_stalls,
        "total_reconn": total_reconn,
        "cams": cam_summary,
    }
    return row, meta


def sync_events():
    seen = set()
    if os.path.exists(SEEN_PATH):
        try:
            with open(SEEN_PATH, "r", encoding="utf-8") as f:
                seen = set(json.load(f))
        except Exception:
            seen = set()

    events = fetch_frigate_json("/api/events?limit=2000")
    if not isinstance(events, list):
        return len(seen)

    added = 0
    with open(EVENTS_PATH, "a", encoding="utf-8") as f:
        for ev in events:
            eid = ev.get("id")
            if not eid or eid in seen:
                continue
            if ev.get("end_time") is None:
                continue
            data = ev.get("data") or {}
            start_t = ev.get("start_time")
            end_t = ev.get("end_time")
            record = {
                "id": eid,
                "camera": ev.get("camera"),
                "label": ev.get("label"),
                "start_time": start_t,
                "end_time": end_t,
                "duration_s": round(end_t - start_t, 2) if (start_t and end_t) else None,
                "start_iso": datetime.fromtimestamp(start_t).isoformat(timespec="seconds") if start_t else None,
                "zones": ev.get("zones") or [],
                "score": data.get("score"),
                "top_score": data.get("top_score"),
                "max_severity": data.get("max_severity"),
                "has_clip": ev.get("has_clip"),
                "has_snapshot": ev.get("has_snapshot"),
                "false_positive": ev.get("false_positive"),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            seen.add(eid)
            added += 1

    if added > 0:
        with open(SEEN_PATH, "w", encoding="utf-8") as f:
            json.dump(sorted(seen), f)
    return len(seen)


def compute_csv_summary():
    inf_vals = []
    casc_vals = []
    n_rows = 0
    try:
        with open(CSV_PATH, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                n_rows += 1
                try:
                    if r.get("detector_inference_ms"):
                        inf_vals.append(float(r["detector_inference_ms"]))
                except ValueError:
                    pass
                try:
                    if r.get("cascade_reduction_pct"):
                        casc_vals.append(float(r["cascade_reduction_pct"]))
                except ValueError:
                    pass
    except Exception:
        pass

    def pct(vals, p):
        if not vals:
            return None
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
        return round(s[idx], 2)

    return {
        "amostras": n_rows,
        "horas": round(n_rows / 60.0, 2),
        "progresso_72h": round(min(100.0, (n_rows / (TARGET_HOURS * 60.0)) * 100.0), 1),
        "inf_media_ms": round(sum(inf_vals) / len(inf_vals), 2) if inf_vals else None,
        "inf_p50_ms": pct(inf_vals, 50),
        "inf_p95_ms": pct(inf_vals, 95),
        "cascata_media_pct": round(sum(casc_vals) / len(casc_vals), 1) if casc_vals else None,
    }


def count_events_by_camera():
    counts = {}
    total = 0
    try:
        with open(EVENTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                total += 1
                try:
                    cam = json.loads(line).get("camera") or "desconhecida"
                    counts[cam] = counts.get(cam, 0) + 1
                except Exception:
                    pass
    except Exception:
        pass
    return total, counts


def push_ha_state(token: str, entity_id: str, state, attributes: dict):
    url = f"{HA_URL}/api/states/{entity_id}"
    payload = json.dumps({"state": str(state), "attributes": attributes}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        resp.read()


def publish_to_ha(meta: dict):
    if not os.path.exists(TOKEN_PATH):
        return
    with open(TOKEN_PATH, "r", encoding="utf-8") as f:
        token = f.read().strip()
    if not token:
        return

    summary = compute_csv_summary()
    ev_total, ev_by_cam = count_events_by_camera()

    sensors = [
        ("sensor.artigo_coletor_progresso_72h", summary["progresso_72h"], {
            "friendly_name": "Artigo — Progresso Coleta (72h)",
            "unit_of_measurement": "%",
            "icon": "mdi:progress-clock",
            "state_class": "measurement",
            "amostras": summary["amostras"],
            "horas_coletadas": summary["horas"],
            "meta_horas": int(TARGET_HOURS),
            "ultima_coleta": meta["timestamp"],
            "status": "Ativo",
        }),
        ("sensor.artigo_coletor_horas", summary["horas"], {
            "friendly_name": "Artigo — Horas Coletadas",
            "unit_of_measurement": "h",
            "icon": "mdi:clock-check-outline",
            "state_class": "measurement",
            "amostras": summary["amostras"],
        }),
        ("sensor.artigo_eventos_arquivados", ev_total, {
            "friendly_name": "Artigo — Eventos Arquivados",
            "unit_of_measurement": "eventos",
            "icon": "mdi:database-check-outline",
            "state_class": "measurement",
            "por_camera": ev_by_cam,
        }),
        ("sensor.artigo_inferencia_ms", meta["inf_ms"], {
            "friendly_name": "Artigo — Inferência OpenVINO iGPU",
            "unit_of_measurement": "ms",
            "icon": "mdi:lightning-bolt",
            "state_class": "measurement",
            "media_ms": summary["inf_media_ms"],
            "p50_ms": summary["inf_p50_ms"],
            "p95_ms": summary["inf_p95_ms"],
        }),
        ("sensor.artigo_reducao_cascata", meta["cascade_red"], {
            "friendly_name": "Artigo — Redução em Cascata",
            "unit_of_measurement": "%",
            "icon": "mdi:filter-check-outline",
            "state_class": "measurement",
            "media_geral_pct": summary["cascata_media_pct"],
            "camera_fps": meta["tot_cam"],
            "detection_fps": meta["tot_det"],
            "skipped_fps": meta["tot_skip"],
        }),
        ("sensor.artigo_igpu_uso", meta["igpu_tot"], {
            "friendly_name": "Artigo — Uso iGPU (HD 5500)",
            "unit_of_measurement": "%",
            "icon": "mdi:expansion-card",
            "state_class": "measurement",
            "compute_pct": meta["igpu_comp"],
            "decode_pct": meta["igpu_dec"],
        }),
        ("sensor.artigo_frigate_cpu", meta["frigate_cpu"], {
            "friendly_name": "Artigo — CPU Frigate",
            "unit_of_measurement": "%",
            "icon": "mdi:cpu-64-bit",
            "state_class": "measurement",
        }),
        ("sensor.artigo_cpu_temp", meta["temp_c"], {
            "friendly_name": "Artigo — Temperatura CPU",
            "unit_of_measurement": "°C",
            "icon": "mdi:thermometer",
            "device_class": "temperature",
            "state_class": "measurement",
        }),
        ("sensor.artigo_stalls_1h", meta["total_stalls"], {
            "friendly_name": "Artigo — Stalls RTSP (1h)",
            "unit_of_measurement": "stalls",
            "icon": "mdi:wifi-alert",
            "state_class": "measurement",
            "reconexoes_1h": meta["total_reconn"],
            "cameras": meta["cams"],
        }),
    ]

    for eid, st, attrs in sensors:
        if st != "" and st is not None:
            push_ha_state(token, eid, st, attrs)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    header = build_header()
    if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)

    tick = 0
    while True:
        t0 = time.time()
        meta = None
        try:
            row, meta = collect_stats_row()
            if row:
                with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
        except Exception as e:
            with open(os.path.join(OUT_DIR, "coletor_erros.log"), "a", encoding="utf-8") as ef:
                ef.write(f"{datetime.now().isoformat()} [stats] {e}\n")

        if tick % EVENTS_EVERY_N_TICKS == 0:
            try:
                sync_events()
            except Exception as e:
                with open(os.path.join(OUT_DIR, "coletor_erros.log"), "a", encoding="utf-8") as ef:
                    ef.write(f"{datetime.now().isoformat()} [events] {e}\n")

        if meta:
            try:
                publish_to_ha(meta)
            except Exception as e:
                with open(os.path.join(OUT_DIR, "coletor_erros.log"), "a", encoding="utf-8") as ef:
                    ef.write(f"{datetime.now().isoformat()} [ha_push] {e}\n")

        tick += 1
        elapsed = time.time() - t0
        time.sleep(max(5.0, STATS_INTERVAL_S - elapsed))


if __name__ == "__main__":
    main()
