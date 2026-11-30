# 📷 Camera Health Monitor

**Knowing when a camera can't see, and saying why.**

<p>
  <a href="https://camera-health-monitor.streamlit.app"><img alt="Open the live web app" src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" height="32"></a>
</p>

**👉 Try it now: [camera-health-monitor.streamlit.app](https://camera-health-monitor.streamlit.app)**. Nothing to install: upload a photo or dashcam video, or add fog, glare or rain to a sample scene with a slider.

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

![The monitor running on real dashcam footage: night, rain on the windshield, fog and sun glare](docs/images/real_world_demo.gif)

<sub>The monitor running on real dashcam footage it never saw during training. Each frame gets a health score from 0 to 100, a cause, and an `OK / DEGRADED / CRITICAL` status.</sub>

Camera Health Monitor watches any camera feed and scores every frame from **0 (blind) to 100 (perfect view)**. It names the likely cause (fog, sun glare, rain on the lens, dirt on the lens, darkness or blur) and turns noisy per-frame scores into a stable alert that fires *early*, before a perception system quietly fails.

## Contents

- [Why this project](#why-this-project)
- [Features](#features)
- [Results](#results)
- [Quickstart](#quickstart)
- [Web app](#web-app)
- [How it works](#how-it-works)
- [CNN model (PyTorch → ONNX)](#cnn-model-pytorch--onnx)
- [Train and evaluate on real data](#train-and-evaluate-on-real-data)
- [Project structure](#project-structure)
- [Limitations and next steps](#limitations-and-next-steps)

## Why this project

On March 18, 2026, the US National Highway Traffic Safety Administration upgraded its investigation into Tesla's camera-only Full Self-Driving system to an engineering analysis covering about 3.2 million vehicles ([EA26002](https://static.nhtsa.gov/odi/inv/2026/INOV-EA26002-10024.pdf), [coverage](https://electrek.co/2026/03/19/nhtsa-upgrades-tesla-fsd-visibility-investigation-3-2-million-vehicles/)). The concern: in reduced visibility from glare, dust or fog, the system failed to detect that its cameras were degraded, or warned the driver too late.

The same blind spot exists in every camera-dependent system: driver assistance, delivery robots, drones, security cameras and factory inspection. This project builds the missing piece: a monitor that knows **when** its own camera is impaired, **how badly**, and **why**.

## Features

- **Scores every frame** from 0 to 100 and names the cause. The CNN takes about 6 ms per frame on an Apple M5 and the feature model about 28 ms on the CPU, both fast enough for real time.
- **Raises stable alerts.** Smoothing, hysteresis and asymmetric debouncing make it quick to warn and slow to say "all clear", so one bad frame doesn't trigger an alarm.
- **Two models.** An interpretable gradient-boosted model built on 45 image-quality features, and a MobileNetV3 CNN exported to ONNX that runs on a laptop, Raspberry Pi or Jetson.
- **No hand labelling.** Physically motivated simulations of fog, glare, rain, dirt, darkness and blur turn any clean image into exactly labelled training data.
- **Measures what matters.** Evaluation reports how degraded the view already was when the first warning fired, and checks that low health really means lost perception.
- **Web app and video tool.** Upload an image or video in the browser, or annotate dashcam files, webcams and image folders from the command line.

## Results

> **Read this first.** Both models were trained only on synthetic data (procedural street scenes plus sample photos with simulated problems). The synthetic numbers below show the pipeline works. They aren't real-world accuracy, so retrain on BDD100K and evaluate on ACDC ([instructions](#train-and-evaluate-on-real-data)) before quoting them.

### Held-out synthetic frames

All three models see the same 2,100 validation frames, built from base images never used in training ([`scripts/compare_models.py`](scripts/compare_models.py)).

| Metric | CNN (MobileNetV3, ONNX) | Feature model | Rule-based baseline |
|---|---|---|---|
| Cause identified correctly | **98.1%** | 94.9% | 40.9% |
| Severity error (MAE, 0–1 scale) | **0.042** | 0.074 | 0.308 |
| Degraded vs clean (AUROC) | 0.953 | **0.962** | 0.769 |
| Clean frames flagged (health < 70) | **6.7%** | 7.3% | 9.0% |
| Strong problems missed (severity ≥ 0.4) | **0.0%** | 0.9% | 43.5% |
| Time per frame | **6 ms** (Apple M5, ONNX Runtime) | 28 ms (CPU) | – |

### Early warning on video

In each of 60 synthetic clips a problem builds up over 3 seconds; 12 more clips stay healthy. Feature model:

| | Feature model | Rule-based baseline |
|---|---|---|
| Degradation clips detected | **100%** | 65% (missed all rain and dirt) |
| True severity when the first warning fired (median / 90th percentile) | **0.35 / 0.39** | 0.33 / 0.82 |
| Correct cause named at the first warning | **98%** | 58% |
| Healthy clips with a false alarm | 1 of 12 | 1 of 12 |

![Alert timelines on synthetic clips](reports/sample_run/alert_timelines.png)

### Real dashcam footage

The feature model ran in the web app on five free stock dashcam clips it had never seen:

| Clip | Status | Health | Cause reported | Verdict |
|---|---|---|---|---|
| Night, unlit country road | CRITICAL | 5–16 | too dark (briefly "dirt on lens" when headlights pass) | ✅ correct |
| City traffic, rain on the windshield | DEGRADED | 65–74 | rain on lens | ✅ correct |
| Country road in fog | DEGRADED | 58–72 | fog / haze | ✅ correct |
| Driving into a low sun | CRITICAL | 10–30 | sun glare | ✅ correct |
| Clear, sunny highway | DEGRADED | 64–74 | blur / dirt on lens | ❌ false alarm |

The detections are encouraging for a model that has never seen a real image. The false alarm is just as useful: on a bright, low-texture highway the model mistakes the smooth road and sky for blur or dirt. This is the synthetic-to-real gap that training on real clean images (BDD100K) is designed to close.

**Does a low score mean lost perception?** Within each cause, health correlates strongly with how much image structure survives (Spearman 0.71–0.92). Fog and blur degrade the whole frame. Dirt, glare and rain cover only part of it, so about half the structure survives even at critical health, which motivates per-region health maps (see [next steps](#limitations-and-next-steps)).

Full synthetic report with figures: [`reports/sample_run/results.md`](reports/sample_run/results.md).

## Quickstart

```bash
git clone https://github.com/vanjaritejas/camera-health-monitor.git
cd camera-health-monitor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A trained feature model is included in `models/`, so everything below works straight away.

```bash
python scripts/make_test_videos.py                         # synthetic test clips -> test_videos/
python scripts/run_video.py --source test_videos/0_all_problems.mp4 --out annotated.mp4
python tests/run_all.py                                    # 22 tests (pytest also works)
```

**Your own footage**

```bash
python scripts/run_video.py --source dashcam.mp4 --out annotated.mp4 --log events.json
python scripts/run_video.py --source 0 --show              # webcam, press q to quit
python scripts/run_video.py --source frames/ --fps 10      # folder of images
```

**Retrain and evaluate**

```bash
python scripts/train.py        # about 4 minutes on one core with the built-in sample data
python scripts/evaluate.py     # writes reports/latest/results.md and figures
```

## Web app

**Live version: [camera-health-monitor.streamlit.app](https://camera-health-monitor.streamlit.app)** (free hosting; if nobody has used it for a while it can take about 30 seconds to wake up). It runs the feature model.

To run it on your own computer:

```bash
pip install -r requirements-app.txt
streamlit run app/streamlit_app.py      # opens http://localhost:8501
```

- **An image:** upload a frame (or use the built-in sample), add any problem with a severity slider, see the health score, the probability of each cause, and which regions are blurry.
- **A video:** upload dashcam or security-camera footage to get the share of time spent OK / DEGRADED / CRITICAL, a health timeline, the alert log, and an annotated video to download.

No footage to hand? Run `python scripts/make_test_videos.py`, or download free dashcam clips from [Pexels](https://www.pexels.com/search/videos/driving%20in%20fog/) or [Pixabay](https://pixabay.com/videos/search/driving%20rain/). Pick forward-facing views through the windshield, at HD resolution or lower.

## How it works

```mermaid
flowchart LR
    A[Camera frame] --> B[Resize to 320 px wide]
    B --> C[45 image-quality features]
    C --> D[Cause classifier]
    C --> E[Severity regressor]
    B -.-> N[MobileNetV3 CNN<br/>cause + severity heads]
    E --> F["Health = 100 × (1 − severity)"]
    N -.-> F
    D --> G[Temporal monitor]
    N -.-> G
    F --> G
    G --> H[OK / DEGRADED / CRITICAL + cause]
    H --> I[HUD overlay · event log · web app]
```

**Training data without hand labelling.** Real images labelled "fog at 63% severity" don't exist, so the project starts from clean images and adds physically motivated problems with exact labels:

| Cause | How it's simulated | Features that catch it |
|---|---|---|
| Fog | Atmospheric scattering model with a depth ramp | Dark-channel prior, contrast by image region |
| Glare | Saturated sun core, halo, veiling glare, streaks, lens ghosts | Saturated pixels, bright-blob size, brightness around the peak |
| Rain | Falling streaks (new each frame) and droplets stuck on the lens | Thin bright residuals with a single orientation, local blur |
| Dirt | Smooth blobs that grow with severity, translucent smears, out-of-focus edges | Per-region sharpness and contrast spread |
| Darkness | Gamma and exposure drop, street-light colour cast, signal-dependent noise, auto-gain | Brightness, noise estimate |
| Blur | Defocus, motion or Gaussian blur | Laplacian variance, gradient energy, orientation entropy |

Every size in pixels scales with image width, so "50% blur" means the same thing on a 320 px frame and a 4K frame (covered by a regression test). Each sample also gets normal scene variation and sensor effects (read noise, JPEG), so the model doesn't learn to flag healthy-but-dim images.

**Temporal monitor** ([`camhealth/monitor.py`](camhealth/monitor.py)). Each setting is a safety decision:

| Setting | Default | Why |
|---|---|---|
| EMA smoothing | α = 0.3 | Removes single-frame noise |
| Thresholds | warn < 70, critical < 40 | Two levels so a system can degrade gracefully |
| Hysteresis | 6 points | Stops flicker around a threshold |
| Escalation | 3 consecutive frames | Warns within about 100 ms at 30 FPS |
| Recovery | 15 consecutive frames | Slow to declare "all clear": a late warning is the failure regulators criticise |

**Evaluation** ([`scripts/evaluate.py`](scripts/evaluate.py)) answers four questions: does the model name the right cause, does it estimate severity accurately, does it warn early on video, and does a low score really mean lost perception? The last uses each degraded image's clean twin (identical geometry) to measure lost ORB keypoints and edges, plus YOLO recall if `ultralytics` is installed, with no human labels.

## CNN model (PyTorch → ONNX)

```bash
pip install -r requirements-cnn.txt
python cnn/train_cnn.py --epochs 15 --batch 64 --workers 8     # add --set data.images=data/bdd_clean for real images
python cnn/export_onnx.py --checkpoint models/cnn.pt --out models/cnn.onnx
python scripts/run_video.py --source test_videos/0_all_problems.mp4 --model models/cnn.onnx
python scripts/compare_models.py                               # CNN vs feature model on the same frames
```

MobileNetV3-Small (ImageNet-pretrained) with two heads, cause and severity, trained on the same synthetic pipeline. Training uses CUDA or Apple Silicon (MPS) automatically: 15 epochs of 16,800 samples took about 45 minutes on an Apple M5 laptop. The export embeds the class list in the ONNX file and checks that ONNX Runtime matches PyTorch (max difference 2 × 10⁻⁶). Inference needs only `onnxruntime`.

Trained weights aren't committed (`*.pt` and `*.onnx` are git-ignored), so run the commands above to reproduce them.

## Train and evaluate on real data

The gap between synthetic training and real footage is the most important result to measure.

1. **Clean training images from [BDD100K](https://bdd-data.berkeley.edu/)** (free registration). Keep clear-weather daytime frames:

   ```bash
   python scripts/bdd100k_clean_subset.py --labels bdd100k/labels/bdd100k_labels_images_train.json \
       --images bdd100k/images/100k/train --out data/bdd_clean --limit 5000
   python scripts/train.py --set data.images=data/bdd_clean data.n_train=30000 data.n_val=6000
   ```

2. **Real fog, night and rain from [ACDC](https://acdc.vision.ee.ethz.ch/)** (free registration). Its clear-weather reference shots of the same places become the "clear" class:

   ```bash
   python scripts/make_acdc_manifest.py --root ACDC/rgb_anon --out data/acdc_val.csv --split val
   python scripts/evaluate.py --set data.images=data/bdd_clean --manifest data/acdc_val.csv
   ```

3. **Real lens dirt from [WoodScape](https://github.com/valeoai/WoodScape)** (optional): write a CSV with `path,cause` columns using `soiling` or `clear` and pass it with `--manifest`.

Any folder of clean images works for training, including security-camera or robot footage.

## Project structure

```
camhealth/              core library
  degradations.py       synthetic fog, glare, rain, dirt, darkness, blur
  features.py           45 fast image-quality features
  model.py              feature model, rule-based baseline, predictor interface
  monitor.py            smoothing, hysteresis, debounce, event log
  sequences.py          synthetic video clips for latency tests
  perception.py         ORB / edge / YOLO retention metrics
  metrics.py            evaluation metrics
  overlay.py            on-frame health readout
  onnx_backend.py       runs the exported CNN
app/streamlit_app.py    web app
cnn/                    PyTorch model, training, ONNX export
scripts/                train, evaluate, compare_models, run_video, make_test_videos, dataset helpers
configs/default.yaml    every setting (override any key with --set a.b=value)
models/                 trained feature model and baseline
reports/sample_run/     evaluation report and figures
docs/                   demo media and presenting notes
tests/                  22 tests: degradations, features, monitor, model I/O, end-to-end video
```

## Limitations and next steps

- **Synthetic training data.** Real-world training (BDD100K) and evaluation (ACDC, WoodScape) is the most important next step. The clear-highway false alarm above shows why.
- **Per-region health.** Dirt and glare affect part of the frame; a health map would tell a perception system which regions to distrust.
- **Temporal cues.** Dirt stays still while the scene moves, so frame-to-frame differences would make dirt detection much stronger.
- **Missing conditions.** Snow, condensation and combinations (rain at night) aren't separate classes yet.
- **Hand-picked thresholds.** The 70/40 thresholds should be calibrated on real footage against a downstream detector's accuracy.
- **A supervisor, not a guarantee.** The health score is a learned estimate and should sit alongside other safety mechanisms, not replace them.

## License

[MIT](LICENSE). Demo footage in `docs/images/` comes from free stock video sites.
