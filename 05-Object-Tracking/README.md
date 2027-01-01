# 05 — Multi-Pedestrian Crowd Tracking & Counting

Tracking-by-detection algorithms maintain consistent pedestrian identities across crowded street video sequences.
This module uses **MOT17** (`train` split, 7 HD sequences, 30 fps, ~5,300+ frames) with frame-level detections and ground-truth track IDs.
Headline benchmark results (`MOT17-11-SDP`, sequence-disjoint test): **ByteTrack-Lite** achieves **MOTA 0.6617 / Recall 0.7752 / 61 ID switches**, cutting ID switches in half (**−50%**) vs. Greedy IoU baseline (122 IDSW) and beating SORT (70 IDSW).

---

## 1. Dataset Card

| Attribute | Detail |
| :--- | :--- |
| **Dataset** | MOT17 (Multi-Object Tracking Benchmark — `FRCNN` detector split) |
| **Source** | Official MOTChallenge (`motchallenge.net/data/MOT17/`) / Kaggle (`mdfahimreshad/mot17-dataset`) |
| **Scale & Splits** | 7 HD sequences (`train`) split **sequence-disjointly** into Train / Val / Test (zero frame leakage) |
| **Video Specs** | 1920 × 1080 (mostly) or 640 × 480 px, 30 fps RGB frame sequences (`img1/*.jpg`) |
| **Annotations** | CSV lines: `frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, vis` (`conf=1, class=1` for active GT pedestrians) |
| **Key Visual Challenges** | Severe pedestrian-to-pedestrian occlusion; moving camera parallax; variable lighting & shadows; dense crowds; temporary detection dropouts |

---

## 2. Theoretical Foundations

### 2.0 Overview

Multi-Object Tracking (MOT) under the **tracking-by-detection** paradigm decouples each frame into two stages: (1) an object detector outputs candidate bounding boxes with confidence scores, and (2) a **data association tracker** links detections across time to maintain persistent track IDs through motion, crowding, and temporary occlusions.

### 2.1 Baseline: Greedy Frame-to-Frame IoU Tracker

Matches existing tracks to current-frame detections using the single highest IoU above a threshold (`iou_thr=0.3`), dropping unmatched tracks immediately.
- **Advantages:** Trivial to implement, ultra-fast, zero motion parameters.
- **Disadvantages:** Frequent ID switches when pedestrians cross paths or when a detector misses even a single frame.
- **When to use:** Debugging detection streams and setting a lower-bound tracking benchmark.

### 2.2 SORT (Motion Prediction + Hungarian Association)

**SORT** (Simple Online and Realtime Tracking) combines:
1. **Motion Model (Kalman Filter):** Predicts each track's next bounding box from position and velocity state (`predict` → `update`). The notebook uses a clean constant-velocity smoothed filter matching the same linear motion assumption.
2. **Data Association (Hungarian Algorithm):** Builds a pairwise IoU cost matrix between predicted tracks and current detections, then solves the **optimal linear sum assignment** in $O(n^3)$ time.
3. **Track Lifecycle:** Tracks survive up to `max_age` missed frames before deletion.

- **Advantages:** Real-time (>200 FPS tracking logic), dramatically fewer ID switches than greedy matching.
- **Disadvantages:** Ignores low-confidence detections and lacks visual appearance features — still vulnerable to long occlusions and fast camera shakes.
- **When to use:** Fast traffic/pedestrian counting where frame rate is high and occlusion is moderate.

### 2.3 ByteTrack (Two-Stage High- & Low-Confidence Association)

Standard trackers discard detections below a high confidence threshold (e.g., `0.5`), losing occluded pedestrians whose detector scores dip temporarily. **ByteTrack** keeps *every* box and associates in two stages:
1. **Stage 1:** Match all active tracks to **high-confidence** detections ($\text{score} \ge \tau_{\text{high}}$).
2. **Stage 2:** Match remaining unmatched tracks to **low-confidence** detections ($\tau_{\text{low}} \le \text{score} < \tau_{\text{high}}$) to recover occluded objects.
3. **Spawn:** Only unmatched *high-confidence* detections initialize new track IDs (preventing background false positives from spawning tracks).

- **Advantages:** Strong recall and low ID switches without expensive Re-ID CNN inference.
- **Disadvantages:** Still purely motion/geometry-based; can swap IDs if two identical-looking tracks cross while occluded for a long time.
- **When to use:** Default modern production tracker for crowded retail, traffic, and sports analytics.

### 2.4 Related Syllabus Concepts (DeepSORT & MOT Metrics)

- **DeepSORT:** Extends SORT with a lightweight **appearance Re-ID CNN** producing L2-normalized embedding vectors per crop, fusing **Mahalanobis motion distance** with **cosine appearance distance** to survive multi-second occlusions.
- **MOT Metrics:**
  - **MOTA (Multi-Object Tracking Accuracy):** $\text{MOTA} = 1 - \frac{\text{FN} + \text{FP} + \text{IDSW}}{\text{GT}}$ (heavily weights detection accuracy).
  - **IDF1:** Harmonic mean of ID precision and ID recall — measures how consistently each identity stays assigned to the same person over the entire video.
  - **HOTA (Higher Order Tracking Accuracy):** Geometric mean of detection accuracy (`DetA`) and association accuracy (`AssA`) — modern balanced MOT benchmark metric.
  - **IDSW (ID Switches):** Number of times a ground-truth identity is assigned a new tracker ID.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["MOT17 Sequences<br/>(img1 + gt.txt + det.txt)"] --> B["Sequence-Disjoint Split<br/>(Train / Val / Test)"]
    B --> C["Greedy IoU Tracker<br/>(Baseline)"]
    B --> D["SORT<br/>(Motion + Hungarian)"]
    B --> E["ByteTrack-Lite<br/>(2-Stage High/Low Match)"]
    C --> F["MOT Eval:<br/>MOTA, Prec, Rec, IDSW"]
    D --> F
    E --> F
    F --> G["Artifacts: 01_eda.png,<br/>02_eval.png, metrics.json"]
```

---

## 4. Inputs & Outputs

| Tracker / Stage | Input Format | Output Format | Primary Metric | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Greedy IoU Baseline** | Frame `xyxy` boxes + scores | `[x1, y1, x2, y2, track_id]` | MOTA, Precision, Recall, IDSW | Zero-motion baseline |
| **SORT** | Frame `xyxy` boxes + scores | `[x1, y1, x2, y2, track_id]` | MOTA, Precision, Recall, IDSW | Constant-velocity + Hungarian |
| **ByteTrack-Lite** | Frame `xyxy` boxes + scores | `[x1, y1, x2, y2, track_id]` | MOTA, Precision, Recall, IDSW | Two-stage occlusion recovery |

### Key Design Choices
- **Sequence-Disjoint Splitting:** Splitting frames randomly leaks identical backgrounds and pedestrians across train/test; splitting by full video sequence measures true generalization.
- **Standardized `det.txt` Inputs:** Feeding identical MOT17 `FRCNN` detections to all three trackers isolates tracking/association quality from detector differences.
- **Active Pedestrian GT Filtering:** Only `conf == 1` and `cls == 1` rows are evaluated, matching the official MOTChallenge protocol.

---

## 5. Complexity, Latency & Model Assumptions

- **Association Cost:** Hungarian assignment is $O(n^3)$ where $n = \max(|\text{tracks}|, |\text{detections}|)$ per frame. For typical street scenes ($n < 100$), Python/SciPy runs in <1 ms per frame (hundreds of FPS).
- **Motion Assumption:** Constant-velocity linear prediction holds well at 30 fps; rapid camera panning degrades IoU overlap unless camera motion compensation (CMC) is added.
- **Memory Footprint:** $O(n)$ active track states — negligible compared to the upstream object detector.

---

## 6. Experimental Results & Diagnostic Visualizations

| Tracker | MOTA | Precision | Recall | ID Switches (IDSW) |
| :--- | :---: | :---: | :---: | :---: |
| **Greedy IoU Baseline** | 0.6437 | **0.8921** | 0.7713 | 122 |
| **SORT** | 0.6583 | **0.8921** | 0.7713 | 70 |
| **ByteTrack-Lite** | **0.6617** | 0.8894 | **0.7752** | **61** |

*(Evaluated on held-out sequence `MOT17-11-SDP`, first 300 frames, identical `SDP` detections.)*

### Why Did X Happen?
- **Why SORT cut ID switches by 42.6% (122 → 70) while keeping identical Precision/Recall:** Both Greedy IoU and SORT filter the exact same detections (`score ≥ 0.5`), so frame-level detection TP/FP/FN are unchanged — the entire +0.0146 MOTA gain comes purely from constant-velocity motion prediction + optimal Hungarian assignment holding IDs across crossing pedestrians.
- **Why ByteTrack-Lite pushed MOTA highest (0.6617), raised Recall (0.7752), and halved IDSW (122 → 61):** Stage-2 association rescues occluded pedestrians whose detector confidence dipped into `[0.15, 0.50)` without letting low-score noise spawn new false tracks, keeping trajectories intact through partial occlusions with only a −0.0027 precision trade-off.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **`01_eda.png`** | Inspect crowd density per frame, track lifetimes, visibility ratios, and GT boxes | Line plot reveals peak crowding; visibility histogram shows occlusion severity | MOT17 scenes show sustained crowd overlap and partial visibility dips that motivate occlusion-aware association |
| **`02_eval.png`** | Compare MOTA/Precision/Recall bars and inspect ByteTrack ID overlays visually | Check whether bounding boxes carry consistent IDs across crowded regions | ByteTrack-Lite maintains crisp, persistent track IDs while slashing ID switches by 50% vs. Greedy IoU |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `high_thr` (`0.5`), `low_thr` (`0.15`), `iou_thr` (`0.25–0.35`), `max_age` (`5–30` frames depending on FPS).
- **False-Positive vs. False-Negative Cost:** In people counting/footfall analytics, false positives inflate counts and ID switches double-count pedestrians. Tune `high_thr` and `min_hits` carefully before spawning permanent tracks.
- **Deployment Notes:** Trackers run on CPU alongside a TensorRT/ONNX YOLOv8 detector for real-time edge analytics (>30 fps on Jetson Orin).
- **Failure Modes:** Rapid handheld camera shake (breaks IoU matching without CMC), long multi-second occlusions behind buses/pillars, mirror reflections creating ghost IDs.
- **Next Steps:** Upgrade to full **8-state Kalman Filter** (`xc, yc, a, h, velocities`), add **Camera Motion Compensation (optical flow / ECC)**, or benchmark **DeepSORT / BoT-SORT** with Re-ID embeddings.

---

## 8. Interview / Viva Q&A

**Q1. Why is splitting MOT17 randomly by frame invalid?**
Consecutive frames at 30 fps are nearly identical. Random frame splitting leaks the exact same street scene, lighting, and pedestrians into train and test, producing unrealistically high metrics.

**Q2. How does ByteTrack recover occluded pedestrians without a Re-ID neural network?**
When a pedestrian is partially occluded, the detector's confidence typically drops below `0.5` but stays above `0.15`. ByteTrack retains those low-confidence boxes for a second-stage matching pass exclusively against *unmatched existing tracks*, keeping trajectories alive without letting noisy low-score boxes spawn new false tracks.

**Q3. What is the purpose of the Hungarian algorithm in SORT?**
Greedy matching can assign the first track to a suboptimal detection, forcing other tracks into worse pairings. The Hungarian algorithm solves the global minimum-cost bipartite matching problem optimally in polynomial time.

### General Topic Interview Questions

**Q4. Compare MOTA vs. IDF1 vs. HOTA.**
MOTA emphasizes frame-level detection accuracy (FP + FN dominate IDSW). IDF1 measures how long each ground-truth identity stays consistently mapped to the same tracker ID. HOTA combines detection and association accuracy symmetrically as a geometric mean.

**Q5. When should you prefer DeepSORT over ByteTrack?**
When objects frequently undergo long, complete occlusions or cross paths in visually distinct attire (e.g., sports jerseys, multi-camera retail), appearance embeddings prevent ID swaps that pure motion models cannot resolve.

**Q6. Why do new tracks in ByteTrack spawn only from unmatched high-confidence detections?**
Low-confidence detections contain many background false positives. Restricting track birth to high-confidence detections preserves precision while still letting low-confidence boxes extend *already confirmed* tracks.
**Q7. Explain the two-step Predict–Update loop of a Kalman Filter in MOT.**
**Predict** propagates each track's state (position, size, velocity) forward using a linear motion model to estimate where the object should be in the next frame. **Update** fuses that prediction with the noisy new bounding-box measurement from the detector to refine the state estimate and uncertainty.

**Q8. Why does ByteTrack keep low-confidence detections instead of discarding them like SORT?**
Partially occluded or blurred pedestrians often have detector scores between `0.15` and `0.50`. ByteTrack matches high-confidence boxes first, then uses low-confidence boxes in a second stage strictly against unmatched existing tracks — rescuing occluded trajectories without letting noise spawn false new IDs.

---

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr><th>Concept</th><th>Variant / Subtype</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><strong>Tracking Algorithms</strong></td>
      <td>Greedy IoU Baseline</td>
      <td>Matches tracks frame-to-frame via highest IoU; no motion model or occlusion buffer.</td>
    </tr>
    <tr>
      <td>SORT</td>
      <td>Kalman constant-velocity prediction + optimal Hungarian IoU assignment.</td>
    </tr>
    <tr>
      <td>ByteTrack</td>
      <td>Two-stage matching associating high-score then low-score boxes to rescue occlusions.</td>
    </tr>
    <tr>
      <td rowspan="1"><strong>Appearance-Based MOT</strong></td>
      <td>DeepSORT</td>
      <td>Augments SORT with Re-ID CNN embeddings combining motion and cosine appearance distance.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Core Math</strong></td>
      <td>Kalman Filter</td>
      <td>Recursive Bayesian estimator predicting object state (position, scale, velocity) under noise.</td>
    </tr>
    <tr>
      <td>Hungarian Algorithm</td>
      <td>Solves global minimum-cost bipartite matching in O(n<sup>3</sup>) time.</td>
    </tr>
    <tr>
      <td rowspan="4"><strong>MOT Metrics</strong></td>
      <td>MOTA</td>
      <td>1 &minus; (FN + FP + IDSW) / GT; sensitive primarily to detection errors.</td>
    </tr>
    <tr>
      <td>IDF1</td>
      <td>Harmonic mean of ID precision and recall measuring long-term identity consistency.</td>
    </tr>
    <tr>
      <td>HOTA</td>
      <td>Geometric mean of detection accuracy and association accuracy across thresholds.</td>
    </tr>
    <tr>
      <td>ID Switches (IDSW)</td>
      <td>Count of times a tracked ground-truth identity abruptly changes assigned ID.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

```bash
# Local Jupyter
cd 05-Object-Tracking
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

- **Dataset Download:** Automatically pulls MOT17 via Kaggle CLI if credentials are configured, or place the official download from `motchallenge.net/data/MOT17/` into `data/raw/mot17/`.
- **Expected Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`.
