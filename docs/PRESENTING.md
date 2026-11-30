# Presenting this project

Update the numbers after you retrain on BDD100K and evaluate on ACDC. Quote the real-data results, and mention the synthetic results only as a sanity check.

## Resume bullets

- Built a real-time camera health monitor (OpenCV, scikit-learn, PyTorch/ONNX) that scores visibility 0–100 and identifies fog, glare, rain, lens dirt, low light and blur; 94.9% cause accuracy vs 40.9% for a calibrated rule-based baseline.
- Trained a MobileNetV3 CNN (PyTorch, exported to ONNX) reaching 98.1% cause accuracy and 0.042 severity error at 6 ms per frame, and validated both models qualitatively on real night, rain, fog and glare dashcam footage.
- Designed a temporal alerting layer (EMA, hysteresis, asymmetric debounce) that detected 100% of degradation events in video tests and named the correct cause at the first alert 98% of the time.
- Created a label-free evaluation method using clean/degraded image twins to show that low health scores predict lost downstream perception (Spearman 0.71–0.92 per cause).

## 60-second pitch

"Federal regulators are investigating whether Tesla's camera-only driving system notices when its cameras can't see. In the crashes they reviewed, it didn't warn in time. I built a monitor that solves that problem for any camera. It scores every frame, names the cause, and raises a stable alert. Real labelled data for "fog at 60%" doesn't exist, so I generate it with physics-based simulations on clean driving images. I measured what matters for safety: how degraded the view already was when the first warning fired. Then I checked that the score predicts how much a perception system actually loses."

## Questions you'll likely get

**Why not just train a CNN?**
I did build one (`cnn/`), but I started with features for three reasons. They're interpretable, so I can explain why an alert fired. They run at about 54 FPS on one CPU core. And they give a strong, explainable reference to compare the CNN against.

**How do you know synthetic training transfers to real cameras?**
That's the main risk, and it's why ACDC evaluation is in the pipeline. ACDC has real fog, night and rain, plus clear reference shots of the same places. Report the synthetic-to-real gap honestly and discuss which degradations transfer worst.

**Why is recovery slower than escalation?**
The costs are asymmetric. A late warning is the failure regulators criticised; a slightly late "all clear" just keeps a fallback active a bit longer.

**Your baseline looks weak. Is it a straw man?**
No. Its thresholds are calibrated on the same training data (1st and 99th percentile of clean images), and it uses the standard metric for each problem. It fails because single metrics are confounded: night-time sensor noise looks like rain streaks, and fog lowers sharpness just like blur. Learning combinations of features fixes that, which is the point of the comparison.

**What was the hardest bug?**
Resolution dependence. Degradations were originally defined in pixels, so a "50% blur" on an HD frame almost vanished once the monitor downsized it, and the model called it clear. I made every size scale with image width and added a regression test.

**What would you do next?**
Per-region health maps (dirt and glare only affect part of the frame), temporal cues (dirt stays still while the scene moves), and calibrating the thresholds against a downstream detector's accuracy on real footage.
