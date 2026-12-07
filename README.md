# Frugal Edge AI on Legacy Hardware — Reproducibility Package

Pacote de reprodutibilidade do artigo científico:

> **IA na Borda Frugal com Hardware Legado: Arquitetura Aberta e Avaliação Empírica de Videomonitoramento Inteligente com Processamento Local de Vídeo**  
> *Frugal Edge AI on Legacy Hardware: Open Architecture and Empirical Evaluation of Smart Video Surveillance with Local Video Processing*  
> Programa de Pós-Graduação em Tecnologias da Informação e Comunicação (PPGTIC) — Universidade Federal de Santa Catarina (UFSC).

## Conteúdo do Repositório

- `config_frigate_anonimizado.yaml` — Configuração completa (sem credenciais ou IPs privados) do Frigate NVR `0.18.3` com **Intel OpenVINO `2025.4.1`** (`device: GPU` — Intel HD Graphics 5500 Gen8), aceleração **FFmpeg VA-API**, recorte em hardware de câmera de lente dupla via `go2rtc` (`h264_vaapi`), máscaras, zonas poligonais e `inertia: 2`.
- `scripts/benchmark_exp1_openvino.py` — Benchmark determinístico do **Exp. 1** (`CPU` primeiro → *cooldown* térmico a 55 °C → `GPU`, `seed = 42`, 5 repetições × 50 tensores após 15 *warm-up*).
- `scripts/coletor_frigate.py` — Coletor longitudinal (intervalo de 60 s) utilizado no **Exp. 2** (`98,32 horas`, `n = 5.899` amostras, 0 erros).
- `scripts/analise_exp4_latencia.py` — Script de cruzamento de timestamps Frigate × Home Assistant `/api/logbook` (`0–15 s`, `378 → 292` disparos pareados) utilizado no **Exp. 4**.
- `scripts/gerar_figuras.py` — Geração reprodutível das Figuras 2, 3 e 4 em 300 DPI.
- `dados/` — Dados experimentais anonimizados (`exp1_benchmark.json`, `telemetria_sistema.csv`, `eventos_frigate_anonimizados.jsonl`, `exp4_latencia.json`).
- `figuras/` — Gráficos científicos gerados em 300 DPI.

## Principais Resultados Empíricos

| Experimento | Resultado Principal |
| :--- | :--- |
| **Exp. 1 (OpenVINO `2025.4.1`, `CPU → cooldown → iGPU`)** | iGPU HD 5500: **21,53 ms** (± 0,81 ms; 46,44 FPS; 84 °C) vs. CPU i5-5200U: **32,83 ms** (± 31,21 ms; máx 377,59 ms; 97 °C *throttling*) — **1,52×** mais rápido e **38,5×** menor DP. |
| **Exp. 2 (Longitudinal `98,32 h`, `n = 5.899`)** | Inferência estável de **30,11 ms** (p95 = 31,17 ms), iGPU **5,76%**, CPU **17,12%**, temp. **60,74 °C**, `0,00` FPS pulados (p50); filtragem em cascata de **83,75%** (84,88% truncada), `r = 0,707` / `ρ = 0,629` (iGPU) e `r = 0,687` / `ρ = 0,745` (CPU). |
| **Exp. 3 (`739` eventos reais)** | Zonas poligonais suprimiram **56,3%** de detecções periféricas; escore de confiança consistente entre dia (**0,774**) e noite/IR (**0,767**). |
| **Exp. 4 (`292` disparos pareados + disco local)** | Latência interna mediana Frigate → Home Assistant de **0,85 s** (p95 = 4,13 s); **3,88 GB/dia** (~116,4 GB/mês) de vídeo mantidos localmente. |

## Licença

Distribuído sob licença **MIT** (veja `LICENSE`).
