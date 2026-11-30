# System Architecture & Mathematical Formulation

## 1. Design Philosophy: Single Ball-Box Focus (Zero Player Tracking)

Full-court NBA broadcast video (`1280x720`) contains up to 10 players, 3 officials, bench personnel, and thousands of spectators. Tracking individual players across broadcast camera pans and occlusions frequently locks onto off-ball bystanders.

Because our AI Referee strictly officiates **on-ball fouls**, every relevant illegal or legal physical contest occurs directly around the basketball. Instead of tracking individual players across the court, `BallCentricTracker` **locks strictly onto basketball detections** (`ball_vis_*`), draws **ONE single smooth square bounding box around the ball (`ball_box`)**, and evaluates **whether and when a foul occurs strictly inside that ball box**.

---

## 2. Stage 2: Pure Single Ball-Box Tracking (`ai_ref/tracking/ball_tracker.py`)

### 2.1 Basketball-Only Trajectory Anchor & Outlier Spike Rejection
On sampled frames (`12.8 Hz` on `colab-t4`, `5 Hz` on `local-lite`), `Basketball-YOLO11s` (`boris-gans/basketball-yolo11s-detect`) detects basketball visibility states (`ball_vis_full`, `ball_vis_visible`, `ball_vis_partial`, `ball-in-basket`).
1. **Zero Player Anchors**: The trajectory `(bx[t], by[t])` is anchored **100% strictly to basketball detections** — never jumping to random off-ball player boxes.
2. **5-Point Median Spike Rejection**: Any isolated false-positive ball detection deviating more than $\max(0.14W, 1.35h_{\text{med}})$ from the local 5-point median is discarded prior to interpolation.
3. **Shot-Bounded Slew-Clamped Zero-Phase Smoothing**: Hard camera cuts are segmented via HSV histogram correlation ($\rho < 0.54$). Within each camera angle, `(bx[t], by[t])` is smoothed with two-pass forward-backward EMA ($\alpha = 0.36$) and slew-rate clamped so the single Ball Box glides smoothly with the ball.

### 2.2 In-Box Collision Telemetry & 1:1 Tube Cropping
At every frame $t$, a single square `ball_box` of side $L = \text{clip}(1.75 \, h_{\text{med}} \cdot s_{\text{user}}, \, 0.24 \min(W,H), \, 0.75 \min(W,H))$ is placed around `(bx[t], by[t])`:
1. **Strict In-Box Clipping**: Any body silhouette outside `ball_box` is discarded. Only body regions overlapping inside `ball_box` ($\ge 5\%$ of box area) and pixel-level motion energy inside `ball_box` contribute to `bodies_in_box` and `contact_score[t]`.
2. **1:1 Visual Alignment**: The `(3, 16, S, S)` RGB tube fed into `Swin3D-S` is cropped **1:1 from `ball_box`**, so the neural network sees the exact box rendered on screen.
3. **16-D In-Box Contact & `YOLOv11-Pose` Mechanics**: Computes `16-D` in-box collision physics and skeletal wrist/forearm/torso/verticality distances strictly inside the cropped `ball_box`.

---

## 3. Stage 3: Pretrained `Swin3D-S` + In-Box Contact Encoder (`ai_ref/models/r2plus1d_referee.py`)

### 3.1 3D Shifted-Window Vision Transformer + Contact Self-Attention
1. **Visual Stream**: Pretrained **Kinetics-400 `Swin3D-S`** (`49.8M` parameters, `79.5%` Top-1) extracts a `768-D` spatiotemporal representation from `(B, 3, 16, S, S)` (`S = 224` on Colab GPUs, `S = 112` on `local-lite` using the **exact same `.pt` checkpoint**). Legacy `R(2+1)D-18` (`512-D`) checkpoints remain auto-detected and backward compatible.
2. **In-Box Contact Stream**: A 4-head temporal self-attention encoder maps the `(B, 16, 16)` in-box contact & pose sequence into a `192-D` embedding, fused into a `960-D` calibrated referee head.

### 3.2 Multi-Class Focal Loss & Temperature Calibration
Given 3-class logits $\mathbf{u} \in \mathbb{R}^3$ (`no_foul`, `defensive_foul`, `offensive_foul`), training minimizes class-weighted Focal Cross-Entropy with label smoothing ($\gamma = 1.5, \epsilon = 0.05$):

$$
\mathcal{L}_{\text{focal}}(\mathbf{u}, y) = - \sum_{c=0}^{2} w_c \, \tilde{y}_c \, (1 - p_c)^\gamma \log(p_c)
$$

After training, scalar temperature scaling $T^* \in [0.40, 3.00]$ calibrates predicted probabilities $\hat{\mathbf{p}} = \text{softmax}(\mathbf{u} / T^*)$, and `whistle_frame_idx` marks the exact timestamp where in-box foul contact peaks inside the Ball Box.
