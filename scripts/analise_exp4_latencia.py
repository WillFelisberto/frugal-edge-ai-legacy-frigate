import json
import re
import statistics
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

SECRETS = Path(r"secrets.yaml").read_text(encoding="utf-8")
TOKEN = re.search(r'ha_token:\s*"([^"]+)"', SECRETS).group(1)
EV_PATH = Path(r"dados/eventos_frigate.jsonl")

events = [json.loads(line) for line in EV_PATH.open(encoding="utf-8") if line.strip()]
# Pegar logbook das automacoes do Frigate nos ultimos 4 dias
start_dt = (datetime.now(timezone.utc) - timedelta(days=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
end_dt = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

autos = [
    "automation.seguranca_alerta_com_foto_no_celular_zonas_frigate",
    "automation.google_tv_alerta_de_pessoa_nas_cameras",
    "automation.roku_tv_mostrar_camera_ao_detectar_pessoa",
]

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Buscar todas as entidades de automacao para ter os entity_ids exatos
req = urllib.request.Request(
    "http://<HA_HOST_IP>:8123/api/states",
    headers={"Authorization": f"Bearer {TOKEN}"},
)
states = json.loads(opener.open(req, timeout=15).read().decode("utf-8"))
frigate_autos = [
    s["entity_id"] for s in states
    if s["entity_id"].startswith("automation.") and any(k in s["entity_id"] for k in ("frigate", "camera", "roku", "google_tv", "alerta"))
]
print("Automacoes encontradas:", frigate_autos)

all_triggers = []
for eid in frigate_autos:
    url = f"http://<HA_HOST_IP>:8123/api/logbook/{start_dt}?end_time={end_dt}&entity={eid}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        entries = json.loads(opener.open(req, timeout=20).read().decode("utf-8"))
        for e in entries:
            when = e.get("when")
            if when:
                ts = datetime.fromisoformat(when.replace("Z", "+00:00")).timestamp()
                all_triggers.append((eid, ts, when))
    except Exception as ex:
        print(f"Erro {eid}: {ex}")

print(f"Total disparos de automacao encontrados (4 dias): {len(all_triggers)}")

# Cruzar cada disparo de automacao com o evento Frigate mais proximo anterior (janela 0 a 15s)
ev_times = sorted([(float(e["start_time"]), e["camera"], e.get("zones") or []) for e in events if e.get("start_time")])
latencies_by_auto = {}
all_lats = []

for eid, trig_ts, _ in all_triggers:
    best = None
    for ev_ts, cam, zones in ev_times:
        dt = trig_ts - ev_ts
        if 0.0 <= dt <= 15.0:
            if best is None or dt < best:
                best = dt
    if best is not None:
        latencies_by_auto.setdefault(eid, []).append(best)
        all_lats.append(best)

def pct(vals, p):
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]

out = {"automations": {}, "overall": {}}
for eid, vals in latencies_by_auto.items():
    out["automations"][eid] = {
        "n": len(vals),
        "mean_s": round(statistics.mean(vals), 2),
        "p50_s": round(pct(vals, 50), 2),
        "p95_s": round(pct(vals, 95), 2),
        "min_s": round(min(vals), 2),
        "max_s": round(max(vals), 2),
    }

if all_lats:
    out["overall"] = {
        "n": len(all_lats),
        "mean_s": round(statistics.mean(all_lats), 2),
        "sd_s": round(statistics.stdev(all_lats), 2) if len(all_lats) > 1 else 0.0,
        "p50_s": round(pct(all_lats, 50), 2),
        "p95_s": round(pct(all_lats, 95), 2),
        "min_s": round(min(all_lats), 2),
        "max_s": round(max(all_lats), 2),
    }

print(json.dumps(out, indent=2, ensure_ascii=False))
Path(r"dados/exp4_latencia.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
)
