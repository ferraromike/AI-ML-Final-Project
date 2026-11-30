# System Architecture & Mathematical Formulation

## 1. Design Philosophy: Why Follow the Ball?

Full-court NBA broadcast video (`1280x720`) contains up to 10 players, 3 officials, bench personnel, and thousands of spectators. Feeding uncropped broadcast frames into a 3D CNN wastes >85% of spatial resolution on background clutter and off-ball movement.

Because our AI Referee strictly officiates **on-ball fouls**, every relevant illegal or legal physical contest occurs inside the spatial neighborhood of the basketball. By **following the ball** first with **YOLO** and cropping a stabilized spatiotemporal tube centered on the ball-handler contest, `R(2+1)D-18` dedicates 100% of its receptive field to wrist/forearm contact, cylinder invasion, verticality, and offensive charges.

---

## 2. Stage 2: YOLO + 2D Kalman Ball-Following (`ai_ref/tracking/ball_tracker.py`)

### 2.1 Dual-Class Court Detection
On sampled frames (`12 Hz` on `colab-t4`, `5 Hz` on `local-lite`), Ultralytics YOLO detects:
- **Basketball (`class = 32`, `sports ball`)**: Low initial threshold (`conf >= 0.10`) gated by plausible ball size ($0.007H \le s \le 0.15H$) and aspect ratio ($0.45 \le w/h \le 2.2$).
- **Active Court Players (`class = 0`, `person`)**: Filtered by court-floor geometry ($0.08H \le h \le 0.72H$, $y_2 \ge 0.28H$, $h/w \ge 0.75$) to reject spectators and bench players.

### 2.2 Constant-Velocity 2D Kalman Filter & Occlusion Recovery
During drives and layup gathers, the basketball is frequently occluded for 3–8 frames by players' arms and torsos. We maintain a 4D state vector $\mathbf{x}_k = [x_k, y_k, v_{x,k}, v_{y,k}]^\top$:

$$
\hat{\mathbf{x}}_{k|k-1} = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 0.92 & 0 \\ 0 & 0 & 0 & 0.92 \end{bmatrix} \mathbf{x}_{k-1}
$$

1. **Candidate Scoring**: Candidate YOLO ball boxes are scored by detection confidence, proximity to $\hat{\mathbf{x}}_{k|k-1}$, and proximity to active player upper-body/hand zones.
2. **Handler-Cluster Fallback**: When YOLO has no direct ball detection, the tracker locates the tightest two-player contest cluster within $1.25 \times h_{\text{player}}$ near $\hat{\mathbf{x}}_{k|k-1}$ and performs a high-variance Kalman measurement update (`source = "handler_cluster"`).
3. **Shot-Bounded Zero-Phase Smoothing**: Hard camera cuts are detected via HSV histogram correlation ($\rho < 0.55$). Within each shot segment, forward-backward exponential moving average smoothing eliminates crop jitter without blending across camera cuts.

### 2.3 Offense vs. Defense Team Disambiguation (`K=2` CIE LAB Jersey Clustering + Possession Voting)
To prevent the AI Referee from confusing `defensive_foul` (e.g., blocking/reach-in) with `offensive_foul` (e.g., charge/push-off), `BallCentricTracker` explicitly identifies which team has the ball:
1. **Jersey Signature Clustering**: Extracts upper-torso jersey colors in illumination-invariant **CIE LAB** space, filters out grey/black referee uniforms, and clusters court players into **Team 0** and **Team 1** via 2-Means.
2. **Ball-Possession Voting**: Accumulates hand-to-ball proximity votes weighted by ball detection confidence across active shot frames. The team controlling the ball is locked as **OFFENSE** (Gold HUD tag), and the contesting team is locked as **DEFENSE** (Cyan HUD tag).
3. **10-D Offense/Defense Role Kinematics**: Computes per-frame role-assigned physics `(T=16, 10)` (`offense_ball_dist`, `defense_ball_dist`, `handler_defender_iou`, `handler_defender_dist`, `offense_speed`, `defense_speed`, `closing_velocity`, `defender_stationary_score`, `offense_into_defense_alignment`, `vertical_contest_diff`), directly capturing whether the defender was **set/stationary in Legal Guarding Position** prior to impact.
4. **Tight Ball-Focused Cropping**: Crops a tight `2.05x` player-height square strictly centered on the basketball `(bx[t], by[t])`, excluding off-ball background players and dead-ball camera cuts.

---

## 3. Stage 3: Pretrained `R(2+1)D-18` + `OffenseDefenseRoleEncoder` (`ai_ref/models/r2plus1d_referee.py`)

### 3.1 (2+1)D Factorized Spatiotemporal Convolutions
Standard 3D convolutions ($k_t \times k_h \times k_w$) are parameter-heavy and prone to overfitting on sports datasets. `R(2+1)D-18` factorizes each 3D block into:
1. A **2D spatial convolution** ($1 \times d \times d$) capturing hand-on-ball vs. hand-on-wrist appearance, followed by
2. A **1D temporal convolution** ($t \times 1 \times 1$) capturing collision velocity, deceleration shock, and defender verticality over time.

Initialized from **Kinetics-400** (`R2Plus1D_18_Weights.KINETICS400_V1`), the backbone terminates in `AdaptiveAvgPool3d((1, 1, 1))`, outputting a `512-D` spatiotemporal embedding $\mathbf{z} \in \mathbb{R}^{512}$.

### 3.2 Resolution-Invariant Cross-Device Compatibility
Because `AdaptiveAvgPool3d((1, 1, 1))` pools spatial dimensions $(H', W') \to (1, 1)$ regardless of input crop resolution:
- **`colab-t4`** trains and evaluates at `S = 224` (`(3, 16, 224, 224)`) in `FP16` mixed precision for crisp hand/wrist detail.
- **`local-lite`** evaluates the **exact same trained weights** at `S = 112` (`(3, 16, 112, 112)`) — the native Kinetics-400 crop resolution — cutting 3D CNN FLOPs and activation RAM by **4x** on any local device.

### 3.3 Multi-Class Focal Loss & Temperature Calibration
Given 3-class logits $\mathbf{u} \in \mathbb{R}^3$ (`no_foul`, `defensive_foul`, `offensive_foul`), training minimizes class-weighted Focal Cross-Entropy with label smoothing ($\gamma = 1.5, \epsilon = 0.05$):

$$
\mathcal{L}_{\text{focal}}(\mathbf{u}, y) = - \sum_{c=0}^{2} w_c \, \tilde{y}_c \, (1 - p_c)^\gamma \log(p_c)
$$

After training, a scalar temperature $T^* \in [0.40, 3.00]$ is fit on validation logits via negative log-likelihood minimization so inference outputs calibrated probabilities $\hat{\mathbf{p}} = \text{softmax}(\mathbf{u} / T^*)$.
