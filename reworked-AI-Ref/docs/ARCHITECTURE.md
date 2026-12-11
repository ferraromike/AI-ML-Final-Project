# System Architecture & Mathematical Formulation

## 1. Design Philosophy & Lessons from Similar Systems

Full-court NBA broadcast footage (`1280x720`) contains 10 players, 3 referees, bench personnel, and thousands of spectators. Drawing bounding boxes on every player creates visual clutter, while sorting anonymous boxes by frame-by-frame ball proximity causes Offense and Defense identities to swap at the exact moment of a block or steal.

Drawing on state-of-the-art sports video analysis systems:
- **VARS / SoccerNet-MVFoul (Held et al., CVPRW)**: Multi-view officiating requires **learned Gated Attention Pooling** across replay camera angles rather than independent noisy per-angle labels, paired with **single-mechanism class balancing** so minority classes do not suffer squared oversampling collapse.
- **HoopsRadar / BasketVision / Basketball-SORT**: Reliable basketball tracking combines **Constant-Velocity Kalman smoothing**, **ByteTrack two-stage association**, **possession/action occlusion bridging**, and **explicit referee suppression**.
- **SpaceJam & POGARS**: Skeletal interaction encoders require **keypoint confidence gating** and **temporal order awareness** (velocity + positional encoding) to distinguish *who initiated contact first*.

Our architecture synthesizes all three principles while keeping the rendered broadcast video **100% clean: ONLY ONE smooth bounding box (`ball_box`) is ever drawn around the basketball**, while semantic Offense/Defense tracking and confidence-gated pose mechanics operate internally under the hood.

---

## 2. Stage 2: Single Ball-Box Tracking & Internal Role Mechanics (`ai_ref/tracking/ball_tracker.py`)

### 2.1 Semantic Detection & Referee Suppression
On downscaled scan frames (`10 Hz` on `colab-t4`, `6 Hz` on `local-lite`), `Basketball-YOLO11s` (`boris-gans/basketball-yolo11s-detect`) detects:
- **Basketball states (`0..3`)**: `ball-in-basket`, `ball_vis_full`, `ball_vis_partial`, `ball_vis_visible`
- **Offense action cues (`6..8`)**: `player-in-possession`, `player-jump-shot`, `player-layup-dunk`
- **Defense contest cue (`9`)**: `player-shot-block`
- **Court context (`5, 10, 11`)**: `player`, `referee`, `rim`

Any `player` detection overlapping a `referee` detection (`IoU >= 0.42`) is suppressed before tracking so officials never pollute contact physics. Ultralytics `Results` objects are parsed and freed after every mini-batch so `orig_img` buffers never accumulate in host RAM.

### 2.2 RTS Kalman Smoother & Possession Occlusion Bridge
Within each shot segment (partitioned via HSV histogram correlation $\rho < 0.54$):
1. **5-Point Hampel Spike Rejection**: Rejects isolated false-positive ball detections deviating more than $\max(0.14W, 1.35h_{\text{med}})$ from the local 5-point median.
2. **Possession Occlusion Bridge**: When players wrap both arms around the ball for $\ge 3$ sampled frames, high-confidence on-ball action boxes (`player-in-possession` / `jump-shot` / `layup-dunk`) provide upper-gather observations with elevated measurement variance $R_{\text{bridge}} > R_{\text{ball}}$, preventing dead-center dropouts.
3. **Rauch-Tung-Striebel (RTS) Forward-Backward Kalman Smoother + Slew Clamp**: Solves the smooth trajectory $(b_x[t], b_y[t])$ and places a single square `ball_box` of side $L = \text{clip}(1.75 \, h_{\text{med}} \cdot s_{\text{user}}, \, 0.24 \min(W,H), \, 0.75 \min(W,H))$.

### 2.3 Unclipped ByteTrack Role MOT & Confidence-Gated `YOLOv11-Pose`
- **Unclipped Player Tracklets**: Full player boxes are associated across frames via two-stage high/low-confidence IoU + center-distance matching (`_PlayerTracklet`), yielding true unclipped velocities $(\mathbf{v}_{\text{off}}, \mathbf{v}_{\text{def}})$ normalized by court player height $h_{\text{med}}$.
- **Hysteresis Offense/Defense Solver**: Tracks overlapping `ball_box` are assigned to Offense vs. Defense using `Basketball-YOLO11s` semantic cues (`avg_off_cue - avg_def_cue`), sustained pre-contact ball proximity, and a `+0.70` track-ID continuity bonus—eliminating mid-contest identity swaps.
- **Single-Pass Full-Res Cropping & Confidence-Gated Pose (`conf >= 0.30`)**: `extract_multi_window_tubes_and_poses` decodes exact broadcast frames in a single pass over the MP4, crops `1:1` from `ball_box`, and runs `YOLOv11-Pose` while rejecting joints with `conf < 0.30` or outside crop margins, aligning skeletons to the tracked Offense and Defense anchors.

---

## 3. Stage 3: `Swin3D-S` + Order-Aware Role Encoder + VARS Multi-View Attention (`ai_ref/models/r2plus1d_referee.py`)

### 3.1 Per-View Visual & Order-Aware Kinematic Encoders
For each play $b$ with up to $V$ views/angles (`view_mask` $\mathbf{m}_b \in \{0, 1\}^V$):
1. **Masked 3D Visual Backbone (`Swin3D-S`, `768-D`)**: Executes `self.backbone` **only on valid unmasked views** (`x_flat[valid_idx]`), saving 25–40% GPU VRAM on mixed 1-view L2M and 2-view Replay batches. Accepts `224x224` on Colab GPUs and `112x112` on `local-lite` using the exact same `.pt` weights.
2. **Order-Aware `OffenseDefenseRoleEncoder` (`192-D`)**: Combines state $\mathbf{r}_t \in \mathbb{R}^{16}$ with frame-to-frame velocity $\Delta \mathbf{r}_t = \mathbf{r}_t - \mathbf{r}_{t-1}$, depthwise-separable 1D temporal convolution, sinusoidal-initialized positional encoding, 4-head self-attention, and **Contact-Aware Frame Attention Pooling + Max Pooling** (`960-D` fused per view).

### 3.2 VARS Gated Multi-View Attention Pooling
Given per-view fused embeddings $\{\mathbf{z}_{b,v}\}_{v=1}^V \subset \mathbb{R}^{960}$, `ViewAttentionAggregator` computes gated attention weights:

$$
a_{b,v} = \mathbf{w}^\top \Big(\tanh(\mathbf{U}\,\text{LN}(\mathbf{z}_{b,v})) \odot \sigma(\mathbf{V}\,\text{LN}(\mathbf{z}_{b,v}))\Big), \qquad
\alpha_{b,v} = \frac{m_{b,v}\exp(a_{b,v})}{\sum_{k=1}^V m_{b,k}\exp(a_{b,k})}
$$

pooling $\mathbf{z}_b = \sum_{v=1}^V \alpha_{b,v}\mathbf{z}_{b,v}$ into `RefereeDecisionHead`. When $V = 1$, $\alpha_{b,1} \equiv 1$, guaranteeing exact equivalence between single-view and multi-view execution.

### 3.3 Damped Class-Balanced Focal Loss & Temperature Calibration
Play-grouped DataLoaders (`OnBallPlayBagDataset`, `shuffle=True` with zero duplicate oversampling) minimize damped Class-Balanced Multi-Class Focal Loss ($\gamma = 1.35, \epsilon = 0.07$, $w_c \propto (N / (3 n_c))^{0.60}$) with per-view VARS auxiliary supervision and training-time visual modality dropout ($p = 0.12$):

$$
\mathcal{L}_{\text{focal}}(\mathbf{u}, y) = - \sum_{c=0}^{2} w_c \, \tilde{y}_c \, (1 - p_c)^\gamma \log(p_c)
$$

Post-training temperature scaling $T^* \in [0.65, 3.45]$ minimizes class-balanced validation NLL + Brier score. At inference, Whistle Sensitivity defaults to `0.65` (`[0.25, 0.95]`) with smooth asymmetric log-odds & hierarchical threshold scaling around `0.65`, and `whistle_frame_idx` locks onto the peak foul frame inside the highest-attended VARS window.
