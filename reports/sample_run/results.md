# Evaluation report

Data source: `offline-fallback`. Validation uses base images never seen in training.

> These numbers come from the offline fallback (procedural scenes + scikit-image photos). They show the pipeline works; regenerate them with real clean driving images before quoting them.

## Per-frame results

| metric | feature model | threshold baseline |
|---|---|---|
| cause_accuracy | 0.949 | 0.409 |
| cause_macro_f1 | 0.949 | 0.370 |
| severity_mae | 0.075 | 0.308 |
| detection_auroc | 0.962 | 0.769 |
| false_alarm_rate@70 | 0.073 | 0.090 |
| miss_rate@70_sev>=0.4 | 0.009 | 0.435 |

Inference: 18.6 ms mean, 20.5 ms p95 per frame (~54 FPS on one CPU core).

![confusion](confusion_matrix.png)

![severity](severity.png)

## Alert latency on video clips

Each clip has 1 s of clean video, a 3 s ramp to full severity, then 1 s at full severity. `severity at alert` is how degraded the view truly was when the first warning fired (lower is better; 0.30 is where true health crosses the 70 warning line).

| cause | model: detected | model: median severity at alert | model: median latency (ms) | baseline: detected | baseline: median severity at alert |
|---|---|---|---|---|---|
| fog | 1.00 | 0.34 | 117 | 1.00 | 0.31 |
| glare | 1.00 | 0.35 | 133 | 1.00 | 0.77 |
| rain | 1.00 | 0.37 | 200 | 0.00 | n/a |
| soiling | 1.00 | 0.36 | 167 | 0.00 | n/a |
| low_light | 1.00 | 0.37 | 183 | 1.00 | 0.25 |
| blur | 1.00 | 0.22 | -250 | 0.88 | 0.34 |
| ALL_DEGRADED | 1.00 | 0.35 | 133 | 0.65 | 0.33 |

False alarms on healthy clips: model 0.08 of clips (0.082 of frames); baseline 0.08 of clips.
Cause named correctly at the first alert: model 0.98, baseline 0.58.

![timelines](alert_timelines.png)

## Does the warning matter for perception?

Spearman correlation between predicted health and perception retention: model 0.70, baseline 0.60 (600 clean/degraded pairs).

| monitor status | pairs | mean retention |
|---|---|---|
| CRITICAL (<40) | 270 | 0.34 |
| DEGRADED (40-70) | 184 | 0.53 |
| OK (>=70) | 146 | 0.77 |

| cause | Spearman (health vs retention) | mean retention when CRITICAL |
|---|---|---|
| fog | 0.92 | 0.02 |
| glare | 0.89 | 0.47 |
| rain | 0.88 | 0.50 |
| soiling | 0.71 | 0.59 |
| low_light | 0.88 | 0.44 |
| blur | 0.85 | 0.07 |

Fog and blur degrade the whole frame, so perception collapses as health drops. Dirt, glare and rain cover part of the frame, so some structure survives even at low health: a per-region health map is a natural extension.

![perception](health_vs_perception.png)

