import csv
import json
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "dados"
FIGS = BASE / "figuras"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

# =====================================================================
# FIGURA 2 â€” Exp. 1: Benchmark Deterministico OpenVINO iGPU vs CPU
# =====================================================================
exp1 = json.loads((DATA / "exp1_benchmark.json").read_text(encoding="utf-8-sig"))
gpu = exp1["benchmarks"]["GPU"]
cpu = exp1["benchmarks"]["CPU"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

metrics = ["MÃ©dia", "Mediana (p50)", "p95"]
gpu_vals = [gpu["mean_ms"], gpu["p50_ms"], gpu["p95_ms"]]
cpu_vals = [cpu["mean_ms"], cpu["p50_ms"], cpu["p95_ms"]]
x = np.arange(len(metrics))
w = 0.35

b1 = ax1.bar(x - w/2, gpu_vals, w, label="OpenVINO GPU (HD 5500 Gen8)", color="#1f77b4")
b2 = ax1.bar(x + w/2, cpu_vals, w, label="OpenVINO CPU (Core i5-5200U)", color="#d62728", alpha=0.85)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=9)
ax1.set_xticks(x)
ax1.set_xticklabels(metrics)
ax1.set_ylabel("LatÃªncia de InferÃªncia (ms)")
ax1.set_title("(a) LatÃªncia: iGPU Gen8 vs. CPU (n = 250 / modo)")
ax1.set_ylim(0, max(cpu_vals) * 1.2)
ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
ax1.grid(axis="y", linestyle="--", alpha=0.35)

reps = np.arange(1, 6)
ax2.plot(reps, gpu["rep_means_ms"], marker="o", linewidth=2.2, color="#1f77b4",
         label=f"iGPU 2Âº (69â†’84 Â°C | {gpu['fps_theoretical']:.1f} FPS)")
ax2.plot(reps, cpu["rep_means_ms"], marker="s", linewidth=2.2, linestyle="--", color="#d62728",
         label=f"CPU 1Âº (73â†’97 Â°C | {cpu['fps_theoretical']:.1f} FPS)")
ax2.set_xticks(reps)
ax2.set_xlabel("RepetiÃ§Ã£o (50 tensores cada)")
ax2.set_ylabel("LatÃªncia MÃ©dia por RepetiÃ§Ã£o (ms)")
ax2.set_title("(b) Ordem Controlada (CPU â†’ Cooldown â†’ iGPU)")
ax2.set_ylim(15, 58)
ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
ax2.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
fig.savefig(FIGS / "fig2_benchmark_igpu_vs_cpu.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# =====================================================================
# FIGURA 3 â€” Exp. 2: Longitudinal 98,32h + Cascata + Correlacao
# =====================================================================
rows = list(csv.DictReader((DATA / "telemetria_sistema.csv").open(encoding="utf-8")))
# Agregar por hora desde o inicio
hours = {}
det_fps_all, igpu_all, cpu_all = [], [], []
day_casc, night_casc = [], []

t0 = datetime.fromisoformat(rows[0]["timestamp_iso"]).timestamp()
for r in rows:
    dt_obj = datetime.fromisoformat(r["timestamp_iso"])
    h_idx = int((dt_obj.timestamp() - t0) // 3600)
    hours.setdefault(h_idx, {"cam": [], "det": [], "cpu": [], "igpu": [], "temp": []})
    try:
        cf = float(r["total_camera_fps"])
        df = float(r["total_detection_fps"])
        ig = float(r["igpu_total_pct"])
        cp = float(r["frigate_full_cpu_pct"])
        tp = float(r["cpu_temp_c"])
        cr = float(r["cascade_reduction_pct"])
        hours[h_idx]["cam"].append(cf)
        hours[h_idx]["det"].append(df)
        hours[h_idx]["cpu"].append(cp)
        hours[h_idx]["igpu"].append(ig)
        hours[h_idx]["temp"].append(tp)
        det_fps_all.append(df)
        igpu_all.append(ig)
        cpu_all.append(cp)
        if 6 <= dt_obj.hour < 18:
            day_casc.append(cr)
        else:
            night_casc.append(cr)
    except Exception:
        pass

hs = sorted(hours.keys())
cam_h = [np.mean(hours[h]["cam"]) for h in hs]
det_h = [np.mean(hours[h]["det"]) for h in hs]
igpu_h = [np.mean(hours[h]["igpu"]) for h in hs]
cpu_h = [np.mean(hours[h]["cpu"]) for h in hs]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

ax1.plot(hs, cam_h, color="#4c78a8", linewidth=1.8, label="FPS CÃ¢meras Agregado (~12,2 FPS)")
ax1.fill_between(hs, det_h, color="#f58518", alpha=0.35)
ax1.plot(hs, det_h, color="#e45756", linewidth=1.8, label="FPS Submetido ao Detector (~1,95 FPS)")
ax1.set_xlabel("Tempo de OperaÃ§Ã£o ContÃ­nua (horas)")
ax1.set_ylabel("Quadros por Segundo (FPS)")
ax1.set_title("(a) Filtragem em Cascata ao Longo de 98,3 h (MÃ©dia HorÃ¡ria)")
ax1.set_ylim(0, 15.5)
ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
ax1.grid(axis="y", linestyle="--", alpha=0.35)

# Painel (b): Dispersao detection_fps vs iGPU (%) com reta de tendencia
x_arr = np.array(det_fps_all)
y_arr = np.array(igpu_all)
mask = x_arr <= 18
ax2.scatter(x_arr[mask], y_arr[mask], s=6, alpha=0.18, color="#1f77b4", edgecolors="none")
coef = np.polyfit(x_arr, y_arr, 1)
xs_line = np.linspace(0, 16, 100)
ax2.plot(xs_line, np.polyval(coef, xs_line), color="#d62728", linewidth=2.0,
         label="TendÃªncia (r = 0,707; Ï = 0,629; n = 5.899)")
ax2.set_xlabel("Taxa de InferÃªncia Efetiva (detection_fps)")
ax2.set_ylabel("Uso Total da iGPU HD 5500 (%)")
ax2.set_title("(b) Impacto da Taxa de InferÃªncia sobre o Uso da iGPU")
ax2.set_xlim(-0.3, 16.5)
ax2.set_ylim(-2, 65)
ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
ax2.grid(True, linestyle="--", alpha=0.3)

plt.tight_layout()
fig.savefig(FIGS / "fig3_longitudinal_98h_cascata.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# =====================================================================
# FIGURA 4 â€” Exp. 3 & Exp. 4: Eventos Reais (739) e Latencia Interna (292)
# =====================================================================
events = [json.loads(line) for line in (DATA / "eventos_frigate.jsonl").open(encoding="utf-8") if line.strip()]
exp4 = json.loads((DATA / "exp4_latencia.json").read_text(encoding="utf-8"))

cams_order = ["cam109", "camera_garagem", "camera_quintal"]
cam_labels = ["F1 â€” Acesso Externo\n(CAM-1 Direto)", "F2 â€” Garagem\n(CAM-2 Recorte Sup.)", "F3 â€” Quintal\n(CAM-2 Recorte Inf.)"]
day_counts = [0, 0, 0]
night_counts = [0, 0, 0]
for e in events:
    c = e.get("camera")
    if c in cams_order and e.get("start_iso"):
        idx = cams_order.index(c)
        hr = datetime.fromisoformat(e["start_iso"]).hour
        if 6 <= hr < 18:
            day_counts[idx] += 1
        else:
            night_counts[idx] += 1

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
x = np.arange(len(cams_order))
w = 0.36
b1 = ax1.bar(x - w/2, day_counts, w, label="Diurno (06hâ€“18h | n = 610)", color="#f58518")
b2 = ax1.bar(x + w/2, night_counts, w, label="Noturno/IR (18hâ€“06h | n = 129)", color="#2b5c8f")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 4, f"{int(h)}", ha="center", va="bottom", fontsize=9)
ax1.set_xticks(x)
ax1.set_xticklabels(cam_labels, fontsize=9)
ax1.set_ylabel("NÃºmero de Eventos Detectados")
ax1.set_title("(a) DistribuiÃ§Ã£o de 739 Eventos Reais por Fluxo e PerÃ­odo")
ax1.set_ylim(0, max(day_counts) * 1.2)
ax1.legend(frameon=False, fontsize=8.5)
ax1.grid(axis="y", linestyle="--", alpha=0.35)

# Painel (b): Latencia Interna Exp. 4
gtv = exp4["automations"]["automation.google_tv_alerta_de_pessoa_nas_cameras"]
mob = exp4["automations"]["automation.seguranca_alerta_com_foto_no_celular_alarmo_frigate"]
ov = exp4["overall"]
cats = ["Google TV\n(LAN, n=153)", "Celular\n(Push, n=139)", "Geral\n(n=292)"]
p50s = [gtv["p50_s"], mob["p50_s"], ov["p50_s"]]
means = [gtv["mean_s"], mob["mean_s"], ov["mean_s"]]
p95s = [gtv["p95_s"], mob["p95_s"], ov["p95_s"]]
x2 = np.arange(len(cats))
w2 = 0.25
for offset, vals, lbl, col in [
    (-w2, p50s, "Mediana (p50)", "#2ca02c"),
    (0, means, "MÃ©dia", "#1f77b4"),
    (w2, p95s, "Percentil 95 (p95)", "#ff7f0e"),
]:
    bars = ax2.bar(x2 + offset, vals, w2, label=lbl, color=col)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
ax2.set_xticks(x2)
ax2.set_xticklabels(cats, fontsize=9)
ax2.set_ylabel("LatÃªncia Interna Frigate â†’ HA (s)")
ax2.set_title("(b) LatÃªncia Interna de Disparo de AutomaÃ§Ãµes (Exp. 4)")
ax2.set_ylim(0, 5.2)
ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
ax2.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
fig.savefig(FIGS / "fig4_eventos_latencia.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("FIGURAS GERADAS COM SUCESSO:", sorted([p.name for p in FIGS.glob("*.png")]))
