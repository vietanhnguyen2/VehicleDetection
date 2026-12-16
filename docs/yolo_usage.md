# YOLO26m: Theory, Architecture and PyTorch Implementation

The project uses a local four-class YOLO26m detector for UA-DETRAC. It fine-tunes a
COCO backbone with MuSGD and progressive loss balancing. [Section 7](#7-local-verification) covers setup
and CPU tests. [Section 8](#8-train-and-evaluate-on-ua-detrac) covers training and inference.
The [verification report](yolo_verification.md) records the CPU checks, differences
between the training presets and two known issues in assignment and prediction.

## Quick start: run the model on a MacBook CPU

From the root of `VehicleDetection`:

```bash
uv sync --locked --group train --group yolo --group dev
source .venv/bin/activate
mkdir -p weights
test -f weights/yolo26m.pt || curl -fL -o weights/yolo26m.pt \
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt
python - <<'PY'
import torch
from src.models.yolo26m.yolo26m import YOLO26m

model = YOLO26m(num_classes=4, backbone_weights="weights/yolo26m.pt").eval()
images = torch.rand(1, 3, 64, 96)
with torch.no_grad():
    outputs = model(images)

assert set(outputs) == {"one2many", "one2one"}
for name, prediction in outputs.items():
    for key in ("boxes", "scores"):
        tensor = prediction[key]
        assert tensor.shape == (1, 4, 126), (name, key, tensor.shape)
        assert torch.isfinite(tensor).all(), (name, key)
    print(f"{name}: boxes and scores both [1, 4, 126]")
print("YOLO26m forward test passed!")
PY
```

The `train` group includes PyTorch. The `yolo` group provides the checkpoint reader and MuSGD.
This test uses a random image and the downloaded weights. It runs on CPU without a dataset.

## 1. Introduction

YOLO stands for **You Only Look Once**. It is a family of object detection models. An object detector must answer two questions:

- What objects are in the image?
- Where are those objects?

For example, given an image of a road, YOLO predicts the class and bounding box of each vehicle. It also gives a confidence score for each prediction.

YOLO is a single-stage detector. It predicts objects directly from image features in one network forward pass. In contrast, Faster R-CNN first finds possible object regions and then classifies and refines them. A single-stage design can help reduce inference time, which is important for real-time traffic monitoring.

In this project, we implement **YOLO26m** for UA-DETRAC. The letter `m` means medium. It is a middle-sized model in the YOLO26 family. We will measure its accuracy, speed and memory use instead of assuming that it is better than the other detectors.

### 1.1 Which weights come from COCO?

The [preset](../configs/experiments/yolo26m.yaml) sets `model.pretrained_backbone=true`
and `model.pretrained=false`. The [loader](../src/models/yolo26m/pretrained_backbone.py)
checks the SHA-256 of the official [YOLO26m COCO checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt).
It copies layers 0–10 into the local backbone, including BatchNorm statistics.
All backbone layers can learn. The local neck and both four-class heads keep their original
initialization. The forward pass, loss, target assignment and decoding use local PyTorch code.

For a new run, place the file at `weights/yolo26m.pt` or pass
`--override model.weights=/path/to/yolo26m.pt`. A missing or incorrect file stops training.
For a separate run from scratch, use `--override model.pretrained_backbone=false` and a new output folder.
Calling `YOLO26m(num_classes=4)` directly also starts from scratch.

## 2. Basic theory of object detection

### 2.1 Bounding boxes and classes

We use the XYXY box format in the shared project:

```text
box = [x1, y1, x2, y2]
```

`(x1, y1)` is the top-left corner. `(x2, y2)` is the bottom-right corner. Coordinates are in pixels. The box width is `x2 - x1` and its height is `y2 - y1`.

A ground-truth box is a box from the dataset annotation. A predicted box is a box produced by the model. During training, the model learns to make its predictions close to the ground truth.

### 2.2 Feature maps and stride

A convolutional neural network (CNN) learns image features. Early layers can learn edges and simple shapes. Deeper layers can learn more complex patterns, such as wheels and vehicle shapes.

A feature map is a tensor with shape `[B, C, H, W]`. Here, `B` is batch size, `C` is the number of channels, and `H` and `W` are height and width.

A stride tells us how far apart two feature positions are in the input image. A stride of 8 means that nearby feature positions are 8 pixels apart in the input.

YOLO26 uses three feature levels. For a padded 640 × 640 input:

| Level | Stride | Feature size | Number of points | Main role |
|---|---:|---:|---:|---|
| P3 | 8 | 80 × 80 | 6,400 | Keep fine details, useful for small objects |
| P4 | 16 | 40 × 40 | 1,600 | Learn features at a middle scale |
| P5 | 32 | 20 × 20 | 400 | Learn wider context and large-object features |

These are typical roles, not strict object-size rules. An object can match a point at any level under the assignment rules.

### 2.3 Anchor-free detection

Older YOLO models often used anchor boxes with fixed shapes. YOLO26 is anchor-free: it uses reference points on feature maps, without fixed anchor-box widths or heights.

For a point at row `i`, column `j`, its feature-map coordinates are `(j + 0.5, i + 0.5)`. The network predicts four distances from this point to the box edges: left, top, right and bottom (LTRB).

```text
                  y1
          +----------------+
          |        ↑ t     |
          |        |       |
     x1   | ← l -- p -- r →|   x2
          |        |       |
          |        ↓ b     |
          +----------------+
                  y2
```

If the point is `(ax, ay)` and stride is `s`, decode the prediction as:

```text
x1 = (ax - l) * s
y1 = (ay - t) * s
x2 = (ax + r) * s
y2 = (ay + b) * s
```

For example, a point `(10.5, 20.5)` at stride 8, with distances `(2, 1, 3, 2)`, gives the pixel box `[68, 156, 108, 180]`.

### 2.4 Intersection over Union (IoU)

IoU measures how much two boxes overlap.

```text
IoU = area of intersection / area of union
```

IoU is 0 when boxes do not overlap and 1 when they are the same. We use IoU-related measures to match predictions to ground truth, train box regression, and evaluate the detector.

Complete IoU (CIoU) also considers the distance between box centers and differences in aspect ratio. This gives the network more information than overlap alone.

### 2.5 Non-Maximum Suppression (NMS)

A detector can predict several boxes for the same vehicle. NMS keeps a high-score box and removes lower-score boxes of the same class when their IoU with it is too high. It repeats this process for the remaining boxes.

NMS is useful, but it takes time. It can also remove a correct prediction when two vehicles of the same class overlap. YOLO26 provides a second inference mode that does not need NMS. The local adapter uses this NMS-free mode.

## 3. What is new in YOLO26?

YOLO26 keeps the backbone, neck and head design of earlier YOLO models. It also changes how the model predicts boxes, selects training targets and removes duplicate predictions. See references [1–3].

| Component | Main idea |
|---|---|
| Dual detection heads | Train a one-to-many head and a one-to-one head together |
| NMS-free inference | Use the one-to-one head and score-based selection |
| DFL-free regression | Predict four box distances directly, with `reg_max = 1` |
| STAL | Small-Target-Aware Label Assignment; gives tiny objects more possible matching points |
| ProgLoss | Progressive Loss Balancing; changes the weights of the two head losses during training |
| MuSGD | The default optimizer for the local YOLO26m preset |

These changes are useful research ideas for traffic images. However, whether they improve small-vehicle detection or crowded-scene recall on our datasets must be tested.

## 4. YOLO26m architecture

The model has three main parts. The backbone extracts features. The neck combines features from different scales. The detection head turns those features into box and class predictions.

```mermaid
flowchart TD
    I[Input image] --> B[Backbone]
    B --> N[Multi-scale neck]
    N --> P3[P3: stride 8]
    N --> P4[P4: stride 16]
    N --> P5[P5: stride 32]
    P3 --> M[One-to-many head]
    P4 --> M
    P5 --> M
    P3 --> D[Detach features during training]
    P4 --> D
    P5 --> D
    D --> O[One-to-one head]
    M --> X[O2M training loss]
    O --> Z[O2O training loss]
    X --> L[ProgLoss]
    Z --> L
    O --> Y[Inference with decoding and top-k]
```

### 4.1 Medium model settings

| Setting | Value |
|---|---|
| Depth multiplier | 0.50 |
| Width multiplier | 1.00 |
| Channel limit | 512 |
| Feature strides | 8, 16, 32 |
| Number of classes in UA-DETRAC | 4 |
| Box outputs per point | 4 |
| Class outputs per point | 4 |
| Separate objectness output | No |
| `reg_max` | 1 |

The depth multiplier controls how many repeated blocks the model has. The width multiplier controls channel counts. The channel limit is applied to the base channels before width scaling. Use the medium settings from the official YAML and parser [3, 4], not the nano settings.

### 4.2 Main building blocks

**Conv block.** A convolution learns local image patterns. Batch Normalization helps control the feature values during training. SiLU is a smooth activation function. Most Conv blocks use these three operations in this order:

```text
Input -> Conv2d -> BatchNorm2d -> SiLU -> Output
```

**Depthwise convolution (DWConv).** A depthwise convolution processes each input channel separately when the group count equals the input channel count. A following 1 × 1 convolution mixes channels. This can reduce computation. YOLO26 uses this idea in its classification towers.

**Bottleneck.** A bottleneck uses convolutions to process features. When enabled and the shapes match, a shortcut adds the input to the processed features. Shortcuts help gradients pass through deep networks.

**C3k and C3k2.** These blocks use Cross Stage Partial (CSP) connections. Part of the features passes through internal blocks, while other features take a shorter path. Concatenation joins the paths along the channel dimension. A final convolution mixes them. In YOLO26m, normal C3k2 blocks use nested C3k blocks. The last neck block uses a bottleneck and a PSA block instead. Follow the parser and block definitions [4, 5] for the exact channels, expansion, kernels and shortcuts.

**SPPF (Spatial Pyramid Pooling Fast).** SPPF uses repeated 5 × 5 max pooling with stride 1. The pooled outputs see different areas of the image while keeping the same spatial shape. It joins these outputs with the original projected features. YOLO26 also uses a shortcut when configured. Its first projection has no activation in the reference design.

**C2PSA (Cross Stage Partial with Partial Self-Attention).** C2PSA splits the feature channels into two paths. One path uses attention and feed-forward blocks, and the other follows a shorter path. Attention uses queries, keys and values to combine information from different spatial positions. In simple form:

```text
Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d)) @ V
```

Here `d` is the key dimension. Attention can help the model use context around a vehicle. The exact YOLO26 attention also uses a positional depthwise convolution and residual connections. It is not the same as a plain Transformer block.

### 4.3 Backbone layer table

The following shapes are for an example 640 × 640 input. This size is for understanding the architecture, not a fixed experiment setting.

| Layer | Operation | Output channels | Height × width |
|---:|---|---:|---:|
| Input | RGB image | 3 | 640 × 640 |
| 0 | Conv, stride 2 | 64 | 320 × 320 |
| 1 | Conv, stride 2 | 128 | 160 × 160 |
| 2 | C3k2, expansion 0.25 | 256 | 160 × 160 |
| 3 | Conv, stride 2 | 256 | 80 × 80 |
| 4 | C3k2, expansion 0.25 | 512 | 80 × 80 |
| 5 | Conv, stride 2 | 512 | 40 × 40 |
| 6 | C3k2 | 512 | 40 × 40 |
| 7 | Conv, stride 2 | 512 | 20 × 20 |
| 8 | C3k2 | 512 | 20 × 20 |
| 9 | SPPF with shortcut | 512 | 20 × 20 |
| 10 | C2PSA | 512 | 20 × 20 |

The backbone sends outputs from layers 4, 6 and 10 to the neck. For the medium variant, the outer repeat count of each C3k2 and C2PSA in this design is one. The blocks can still have internal layers.

### 4.4 Neck: feature fusion

The neck combines high-resolution features with deeper features. Its top-down path follows the Feature Pyramid Network (FPN) idea: upsample deep features and join them with earlier features. Its bottom-up path follows the Path Aggregation Network (PAN) idea: downsample the fused features and join them with lower-resolution features.

| Layers | Operation | Inputs | Output channels | Height × width |
|---|---|---|---:|---:|
| 11–13 | Upsample, concatenate, C3k2 | 10, 6 | 512 | 40 × 40 |
| 14–16 | Upsample, concatenate, C3k2 | 13, 4 | 256 | 80 × 80 |
| 17–19 | Downsample, concatenate, C3k2 | 16, 13 | 512 | 40 × 40 |
| 20–22 | Downsample, concatenate, C3k2 with attention | 19, 10 | 512 | 20 × 20 |

The downsampling convolutions at layers 17 and 20 have 256 and 512 output channels, respectively. Upsampling uses nearest-neighbor interpolation with scale factor 2. The final head takes layers 16, 19 and 22.

### 4.5 Dual detection head

The two branches have the same structure but separate weights. Each branch has a regression tower and a classification tower for each feature level. This is a decoupled head: the box and class predictions use different layers.

For our four-class model, the regression tower has width 64 and the classification tower has width 256, based on the official head rules [6]. The regression tower uses two spatial convolutions and a final four-channel projection. The classification tower uses two depthwise/pointwise stages and a final four-channel projection.

At each level with height `h` and width `w`, one branch gives:

```text
box distances: [B, 4, h, w]
class logits:  [B, 4, h, w]
```

A logit is a raw class score before sigmoid. There is no extra objectness score. The current head flattens height and width and joins P3, P4, and P5 along the point dimension. Each branch returns:

```text
boxes:  [B, 4, A]   # raw LTRB distances
scores: [B, C, A]   # raw class logits
feats:  P3, P4, P5  # neck feature tensors
A = h3*w3 + h4*w4 + h5*w5
C = 4
```

For a 64 × 96 input, A = 8×12 + 4×6 + 2×3 = 126. For 640 × 640, `A = 8400` per branch. At training time, keep raw logits and raw distance outputs. Do not apply DFL softmax or add a distance activation that is not in the reference.

## 5. Training theory

### 5.1 One-to-many and one-to-one learning

One-to-many (O2M) allows several feature points to learn from the same ground-truth object. This gives the network more positive training examples, but the head may predict duplicate boxes.

One-to-one (O2O) selects at most one positive point for each ground-truth object. This teaches the head to produce fewer duplicate predictions. It allows inference without NMS, although it does not guarantee that every output is unique or correct.

During training, O2M receives the normal neck features. O2O receives detached features. In PyTorch, `.detach()` stops gradients from flowing into the shared network through the O2O branch. The O2O head's own weights still learn.

The local `Head` uses separate weights for `one2many` and `one2one`. It detaches the feature tensors before passing them to `one2one`.

### 5.2 Task-Aligned Assignment (TAL)

The network makes many predictions, but not all points should learn to detect a vehicle. Target assignment decides which points are positive (matched to a ground-truth vehicle) and which are negative.

TAL ranks points using both classification confidence and box quality. For a candidate point and ground-truth class:

```text
alignment = p^alpha * u^beta
alpha = 0.5
beta  = 6.0
```

`p` is the sigmoid score for the correct class. `u` is the localization quality; the inspected reference uses CIoU clamped to at least zero. These settings give strong importance to box quality.

The general assignment process is:

1. Decode boxes and detach predictions so that assignment has no gradient.
2. Find possible points for each ground-truth box.
3. Compute alignment scores and keep the top candidates.
4. Resolve cases where a point matches more than one object.
5. Build matched boxes, a foreground mask and soft class targets based on match quality.

In the public progressive loss implementation [7, 8], O2M uses top-k 10. O2O uses an initial top-k of 7 and a second selection of 1. It is important to keep the reference's conflict-resolution and ranking order. This is not Hungarian matching as used by DETR.

### 5.3 Small-Target-Aware Label Assignment (STAL)

Small vehicles can be smaller than the distance between feature points. Sometimes no point is inside a tiny box. In this case, simple inside-box matching can fail to give the vehicle a positive point.

STAL expands very small box sides for candidate selection. In the inspected reference, the minimum side for this selection is the second detection stride (16 pixels). The original ground-truth box is still used to learn box regression. This means that the model does not learn to make the actual annotation larger.

This feature is important for our small-vehicle experiments. Test it using tiny boxes near grid borders and compare the matched points with the pinned reference.

### 5.4 Loss functions

A loss measures prediction error. We use three loss terms in each head.

**Complete IoU loss (box loss).** A good prediction has a high CIoU value. The loss uses `1 - CIoU` for each positive point, weighted by its assigned target quality.

**Binary Cross-Entropy (classification loss).** BCE compares each class score with its target, which can be a soft value between 0 and 1. The loss includes both positive and negative points. For a logit `z`, probability `p = sigmoid(z)`, and target `y`:

```text
BCE = -y * log(p) - (1 - y) * log(1 - p)
```

Use `torch.nn.functional.binary_cross_entropy_with_logits` for numerical stability. Do not apply sigmoid before this function.

**L1 distance loss.** L1 measures the absolute difference between predicted and target LTRB distances. The reference converts the distances to pixels and divides horizontal distances by input width and vertical distances by input height. It averages the four absolute differences and weights the result by target quality.

For each branch:

```text
L_branch = w_box * L_CIoU + w_cls * L_BCE + w_dist * L_L1
```

The normalizing value is `max(sum of target scores, 1)`. CIoU and L1 use foreground points. BCE uses all points. Keep empty-image loss finite and connected to the model. Our gains for box, class and distance losses are 7.5, 0.5 and 1.5. The trainer uses the weighted total directly without an extra batch-size factor.

Earlier models such as YOLO11 use Distribution Focal Loss (DFL) to learn a distribution over distance bins. YOLO26 uses direct distance outputs instead. The old upstream config key `dfl` now sets the L1 distance-loss weight when `reg_max=1`. In our logs, call it L1 loss.

### 5.5 Progressive Loss Balancing (ProgLoss)

The total loss combines both head losses.

```text
L_total = lambda * L_o2m + (1 - lambda) * L_o2o
```

Early training gives more weight to O2M. Later training gives more weight to O2O. Only O2M sends gradients to the backbone.

The public loss uses epochs [7]. This project uses the number of successful optimizer updates.
The formula uses update number `i` (starting at 1) and a budget of `N = training.max_iterations`.

```text
progress = min((i - 1) / max(N - 1, 1), 1)
O2M weight = 0.1 + 0.7 * (1 - progress)
O2O weight = 1 - O2M weight
```

| Point in the schedule | O2M | O2O |
|---|---:|---:|
| First update | 0.80 | 0.20 |
| Halfway | 0.45 | 0.55 |
| Last planned update | 0.10 | 0.90 |

A one-step run uses the starting weights. Early stopping can end a run before the last weights.
If AMP skips a step, the next batch uses the same weights. On resume, the trainer uses
`global_step` from the checkpoint and the budget from the config. Keep the same budget.
The train rows in `training_history.jsonl` store `metrics.one2many_weight` and
`metrics.one2one_weight` together with the six loss terms and the total loss.

### 5.6 MuSGD and BatchNorm

The [UA-DETRAC preset](../configs/experiments/yolo26m.yaml) selects MuSGD.
The [optimizer builder](../src/training/musgd.py) follows the public trainer for parameter groups [11].
Muon and SGD update weights are 0.2 and 1.0. Nesterov is on and momentum is 0.9.
Both classification towers use three times the base learning rate, including during warmup
and cosine decay. The box towers keep the base rate.

| Parameters | Update | Base LR before scheduling | Weight decay |
|---|---|---:|---:|
| Convolution weights outside the classification towers | Muon + SGD | 0.005 | 0.0001 |
| Biases and BatchNorm outside the classification towers | SGD | 0.005 | 0 |
| Convolution weights in the classification towers | Muon + SGD | 0.015 | 0.0001 |
| Biases and BatchNorm in the classification towers | SGD | 0.015 | 0 |

Every YOLO26m BatchNorm layer uses `eps=0.001` and `momentum=0.03` [12].
BatchNorm momentum controls the running statistics. Optimizer momentum controls parameter updates.
This preset keeps the project learning-rate schedule when fine-tuning the COCO backbone [9].

## 6. Code and inference

| File | Role |
|---|---|
| [Model](../src/models/yolo26m/yolo26m.py) | Connects the backbone, neck and dual head |
| [Blocks](../src/models/yolo26m/blocks.py) | Convolution, BatchNorm, C3k2, SPPF and attention |
| [Head](../src/models/yolo26m/head.py) | Separate box and class towers for each branch |
| [Geometry](../src/models/yolo26m/geometry.py) | Point grids, box decoding and CIoU |
| [Assignment](../src/training/yolo26m/target_assignment.py) | TAL and STAL |
| [Loss](../src/training/yolo26m/loss.py) | Computes three terms per branch and combines them |
| [Adapter](../src/detectors/local/yolo26m.py) | Padding, ProgLoss weights and NMS-free prediction |
| [Trainer](../src/training/trainer.py) | Updates training progress, logs metrics and saves checkpoints |

The adapter takes RGB images in `[0, 1]` and pads the right and bottom edges with zeros
to a multiple of 32. A 540 × 960 frame becomes 544 × 960, with 10,710 prediction points.
Boxes stay in original pixel coordinates. The raw model returns both branches.
For inference, `predict()` runs only the O2O head, decodes the boxes, applies sigmoid,
then ranks points and class-point pairs. It clips boxes to the original image and removes
invalid or low-score predictions. The limit stays at **100 detections per image**.

| Use | Setting in YAML | Score threshold |
|---|---|---:|
| Training validation and standalone evaluation on val or test | `evaluation.score_thresh` | 0.001 |
| Image or video frame inference | `model.score_thresh` | 0.25 |

The lower evaluation threshold keeps more low-score candidates for the precision-recall curve.
It can affect checkpoint selection and early stopping. The CLI flag `--score-thresh` takes
priority for a single call. When the evaluation setting is absent, evaluation uses the model
threshold. The evaluator keeps its existing `evaluation.max_detections: 100` setting.

## 7. Local verification

Run the following commands from the project root. The `yolo` group provides
`ultralytics.optim.muon.MuSGD`. Use the locked packages for a repeatable environment.

```bash
uv sync --locked --group train --group yolo --group dev
source .venv/bin/activate
python -m pytest -q tests/test_yolo26m.py
```

The [tests](../tests/test_yolo26m.py) cover BatchNorm, loss weighting, backward gradients,
optimizer groups, checkpoint resume and evaluation thresholds. The COCO feature test
needs the file from the quick start and skips if it is missing. To try a short training run
without downloading UA-DETRAC, use synthetic images. Full MuSGD updates can be slow on CPU.

```bash
python -m src.cli.train --config configs/experiments/yolo26m.yaml \
  --device cpu --max-iterations 2 --output-dir outputs/yolo26m_smoke \
  --override data.dataset=dummy --override 'data.image_size=[64,96]' \
  --override data.num_train_samples=4 --override data.num_val_samples=2 \
  --override loader.train_batch_size=2 --override loader.num_workers=0 \
  --override loader.pin_memory=false --override training.logging.log_interval=1
```

On 13 December 2026, a CPU check loaded all 300 backbone tensors and ran one MuSGD
update with synthetic images. With the same seed, neck and head initialization matched
the original model exactly. On one 960 × 540 image padded to 960 × 544, P3 and P4 matched
Ultralytics 8.4.231 exactly. The largest absolute difference in P5 was 0.00000334 in FP32.

On 12 December 2026, a CPU check with synthetic images completed two full MuSGD updates.
The second update ran after loading the first checkpoint. Model parameters and optimizer
buffers stayed finite. A separate forward check used the same random weights and two
128 × 192 inputs in evaluation mode. Both branches matched Ultralytics 8.4.231 exactly
for box distances and class logits on that batch. These checks do not measure UA-DETRAC
accuracy or GPU performance.

## 8. Train and evaluate on UA-DETRAC

Follow the [dataset guide](ua_detrac_usage.md) and use the [scene split](../configs/ua_detrac_split.json).
The label order is car, bus, van, others. The YAML uses seed 42, batch size 4,
15,000 updates, 500 warmup steps and validation every 1,500 steps. Train and validation
use stride 10. Test uses stride 1. Choose a new output folder for each run.

```bash
CFG=configs/experiments/yolo26m.yaml
RUN=outputs/yolo26m_coco_backbone_42
python -m src.cli.train --config "$CFG" --output-dir "$RUN"
```

Start a new run to use the COCO backbone. Resuming restores the full model and optimizer
from the previous run. Resume and evaluation with trained weights work without the COCO file.

```bash
python -m src.cli.train --config "$RUN/resolved_config.json" \
  --resume "$RUN/checkpoints/last_checkpoint.pth"
```

Start a fresh run for this recipe. Older SGD checkpoints and earlier MuSGD checkpoints
have different optimizer groups. Their model weights can still be loaded for inference.
For an exact repeat of an earlier result, use its original code and settings, including
BatchNorm and confidence thresholds.

Choose the checkpoint on validation mAP. Use the test split only after fixing the protocol.

```bash
WEIGHTS="$RUN/checkpoints/best_weights.pth"
python -m src.cli.evaluate --config "$RUN/resolved_config.json" --weights "$WEIGHTS" --split val
python -m src.cli.infer --config "$RUN/resolved_config.json" --weights "$WEIGHTS" \
  --input path/to/frame.jpg --output "$RUN/prediction.jpg"
```

For the final test, replace `--split val` with `--split test`. Check the recorded
`score_thresh` in the metrics JSON. When comparing checkpoints, use the same evaluation
threshold and frames. Keep the resolved config, training history, metrics and checkpoint
with the source revision.

For the [Kaggle notebook](../notebooks/train_yolo26m_kaggle.ipynb), attach UA-DETRAC and
one updated source tree or `vehicle-detection-source.zip`. Include `weights/yolo26m.pt`
in the ZIP or attach the file separately. For offline setup, attach
`ultralytics-8.4.231-py3-none-any.whl` if needed. Start a fresh session and run the setup cell first.
The notebook skips the archived SGD cell
by default. The earlier logs are available at commit `63df1b5`. Its MuSGD cell uses a separate 50,000-step budget, stride 5 for training,
1,000 warmup steps and validation every 3,000 steps. It sets test stride 10.
For the full test protocol, override `data.test_stride=1` when running the final evaluation.
Upload the updated source and preset before starting a new notebook session.

## 9. References

- [1] [Original YOLO paper: You Only Look Once](https://arxiv.org/abs/1506.02640).
- [2] [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/) and [YOLO architecture guide](https://docs.ultralytics.com/guides/yolo-architecture/).
- [3] [YOLO26 model YAML](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml).
- [4] [Model parser](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/tasks.py).
- [5] [Network blocks](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/block.py) and [convolution modules](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/conv.py).
- [6] [Detection head](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/head.py).
- [7] [Detection loss](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/loss.py).
- [8] [Task-aligned assignment](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/tal.py).
- [9] [YOLO26 training recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe/) and [end-to-end detection](https://docs.ultralytics.com/guides/end2end-detection/).
- [10] [Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models](https://arxiv.org/abs/2606.03748).
- [11] [Ultralytics public optimizer builder](https://docs.ultralytics.com/reference/engine/trainer/#ultralytics.engine.trainer.BaseTrainer.build_optimizer).
- [12] [Ultralytics BatchNorm settings](https://docs.ultralytics.com/reference/utils/torch_utils/#ultralytics.utils.torch_utils.initialize_weights).
