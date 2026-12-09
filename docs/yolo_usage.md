# YOLO26m: Theory, Architecture and PyTorch Implementation

**Project:** VehicleDetection — Real-Time Vehicle Detection and Counting for Adaptive Traffic Signal Control  
**Status (9 December 2026):** The local PyTorch model is built through raw predictions. Both heads passed a CPU forward test on the MacBook. Backward checks, training, and decoded detections are not verified yet.

## Quick start: run the model on a MacBook CPU

From the root of `VehicleDetection`:

```bash
uv sync --group train
source .venv/bin/activate
python - <<'PY'
import torch
from src.models.yolo26m.yolo26m import YOLO26m

model = YOLO26m(num_classes=4).eval()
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

The `train` group includes PyTorch. The `yolo` group installs Ultralytics, which is not needed for this local model or this test. The test uses a random tensor, so it needs no dataset, weights, or GPU.

## 1. Introduction

YOLO stands for **You Only Look Once**. It is a family of object detection models. An object detector must answer two questions:

- What objects are in the image?
- Where are those objects?

For example, given an image of a road, YOLO predicts the class and bounding box of each vehicle. It also gives a confidence score for each prediction.

YOLO is a single-stage detector. It predicts objects directly from image features in one network forward pass. In contrast, Faster R-CNN first finds possible object regions and then classifies and refines them. A single-stage design can help reduce inference time, which is important for real-time traffic monitoring.

In this project, we implement **YOLO26m** for UA-DETRAC and SOICT. The letter `m` means medium. It is a middle-sized model in the YOLO26 family. We will measure its accuracy, speed and memory use instead of assuming that it is better than the other detectors.

### 1.1 What does from scratch mean?

There are two different ideas:

1. **Implementation from scratch:** Build the network, target assignment, loss and inference with PyTorch. Do not call the Ultralytics detector for these tasks.
2. **Training from scratch:** Start with random model weights, rather than pretrained weights.

Our proposed baseline uses both ideas. Standard PyTorch layers, automatic differentiation and the shared project utilities are allowed. Ultralytics is only a reference for checking our implementation. The official pretrained model uses a different training recipe, so we do not expect exactly the same published results.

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

NMS is useful, but it takes time. It can also remove a correct prediction when two vehicles of the same class overlap. YOLO26 provides a second inference mode that does not need NMS. We will test both modes on the same trained model.

## 3. What is new in YOLO26?

YOLO26 keeps the backbone, neck and head design of earlier YOLO models. It also changes how the model predicts boxes, selects training targets and removes duplicate predictions. See references [1–3].

| Component | Main idea |
|---|---|
| Dual detection heads | Train a one-to-many head and a one-to-one head together |
| NMS-free inference | Use the one-to-one head and score-based selection |
| DFL-free regression | Predict four box distances directly, with `reg_max = 1` |
| STAL | Small-Target-Aware Label Assignment; gives tiny objects more possible matching points |
| ProgLoss | Progressive Loss Balancing; changes the weights of the two head losses during training |
| MuSGD | An optimizer used in the official training recipe; not required for the first shared-project baseline |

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
    M --> X[Decode and NMS]
    O --> Y[Decode and top-k]
```

### 4.1 Medium model settings

| Setting | Value |
|---|---|
| Depth multiplier | 0.50 |
| Width multiplier | 1.00 |
| Channel limit | 512 |
| Feature strides | 8, 16, 32 |
| Number of classes in our datasets | 4 |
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

The normalizing value is `max(sum of target scores, 1)`. CIoU and L1 use foreground points. BCE uses all points. Keep empty-image loss finite and connected to the model. The official loss also has batch-size scaling; check the shared trainer's reduction before using it.

Earlier models such as YOLO11 use Distribution Focal Loss (DFL) to learn a distribution over distance bins. YOLO26 uses direct distance outputs instead. The old upstream config key `dfl` now sets the L1 distance-loss weight when `reg_max=1`. In our logs, call it L1 loss.

### 5.5 Progressive Loss Balancing (ProgLoss)

The two head losses are combined:

```text
L_total = lambda * L_o2m + (1 - lambda) * L_o2o
```

The public E2ELoss starts with `lambda = 0.8` and reduces it to `0.1` over training. Early training gives more weight to O2M. Later training gives more weight to O2O. The backbone still receives gradients from O2M, not O2O.

The reference schedule is based on epochs. Our shared trainer is based on iterations. We propose using successful optimizer steps to measure training progress, with the same start and end weights. Save the schedule state in checkpoints. This is a project adaptation, not an exact copy of the original training recipe.

## 6. Implementation from scratch with PyTorch

### 6.1 Files implemented today

| File in `src/models/yolo26m/` | Role |
|---|---|
| `blocks.py` | `ConV`, Bottleneck, C3k, C3k2, SPPF, Attention, `PSA`, and C2PSA |
| `backbone.py` | `Backbone` extracts P3, P4, and P5 |
| `neck.py` | `Neck` joins feature maps across scales |
| `head.py` | `PredictionBranch` and `Head` return raw box distances and class logits |
| `yolo26m.py` | `YOLO26m` connects the backbone, neck, and head |

The loss, decoding, adapter, and experiment configs are planned work. Keep the existing YOLO11m wrapper separate. Confirm the shared interfaces in the actual repo before adding a YOLO26m adapter.

### 6.2 How the local blocks work

- **ConV** (capital V) runs convolution, batch normalization, then SiLU. Use `activation=False` to skip only SiLU. Use `groups=channels` for depthwise convolution when input and output channels are equal.
- **Bottleneck** uses two 3×3 ConV blocks. Its expansion sets the width inside the block, not the width of the whole model. A shortcut adds the input when enabled and the shapes match.
- **C3k** has two paths. One runs `num_bottlenecks` Bottleneck blocks in order with `nn.Sequential`. The other takes a shorter path. The paths join along the channel dimension.
- **C3k2** splits the first projection into two parts. It keeps both parts and each new output before concatenating them. Its `nn.ModuleList` registers the inner blocks, while the forward loop runs them. Regular medium blocks use C3k. The last neck block sets `attention=True` to use Bottleneck followed by PSA instead.
- **SPPF** keeps batch normalization but disables SiLU in the first projection. It concatenates the unpooled map and three successive 5×5 max-pooled maps. It projects their channels back to 512 and adds the original input. Pooling here keeps the height and width unchanged.
- **Attention** uses query, key, and value tensors to share information across positions. Its positional convolution acts on the value features. The local `PSA` class is called `PSABlock` upstream. In PSA, attention mixes positions; two 1×1 convolutions then mix channels at each position. A residual addition follows each of these two stages. C2PSA applies PSA on only one of its two paths.

### 6.3 Backbone and neck checks

The model takes an RGB float batch `[B, 3, H, W]`. Real images are prepared before the first ConV; later layers receive feature maps. Use a height and width divisible by 32 for this version of the neck. It uses nearest-neighbor upsampling by 2, so feature maps must line up before concatenation.

| Feature | Stride | Backbone output | Neck output |
|---|---:|---|---|
| P3 | 8 | `[1, 512, 8, 12]` | `[1, 256, 8, 12]` |
| P4 | 16 | `[1, 512, 4, 6]` | `[1, 512, 4, 6]` |
| P5 | 32 | `[1, 512, 2, 3]` | `[1, 512, 2, 3]` |

These are the observed shapes for `[1, 3, 64, 96]` on the MacBook CPU. The backbone returns features from layers 4, 6, and 10. The neck first joins deep features with finer features, then moves back down to refine P4 and P5.

### 6.4 Head and model checks

Each branch has a separate box tower and class tower for each scale. The box tower has width 64. The class tower has width 256 and uses depthwise ConV followed by 1×1 ConV. The two branches have the same design but do not share weights. The wrapper currently returns both raw branches even in evaluation mode; it does not decode or select detections.

Both branches passed the forward test above: their boxes and scores each had shape `[1, 4, 126]` and contained only finite values. This is a forward check, not a gradient or numerical match to the official implementation. Reference head bias initialization and numerical parity checks are still pending.

### 6.5 Step 4 — Implement reference points and decoding

The grid and decode functions can be built with PyTorch tensor operations:

```python
def make_points(h, w, *, device, dtype):
    ys = torch.arange(h, device=device, dtype=dtype) + 0.5
    xs = torch.arange(w, device=device, dtype=dtype) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx, yy), dim=-1).reshape(-1, 2)


def decode_boxes(distances, points, strides):
    # distances: [B, A, 4], points: [A, 2], strides: [A, 1]
    xy1 = points - distances[..., :2]
    xy2 = points + distances[..., 2:]
    return torch.cat((xy1, xy2), dim=-1) * strides
```

Before calling this sample decoder, convert the current head's `boxes` from `[B, 4, A]` to `[B, A, 4]` with `boxes.transpose(1, 2)`. The same transpose makes class logits point-first when assignment needs it. Make a point tensor and a stride tensor for each feature level. Concatenate them in the same order as the head outputs. Test the example in Section 2.3 and check gradients through decoding.

### 6.6 Step 5 — Implement assignment and loss

Use `torch.no_grad()` for TAL and STAL. The assignment module should return a foreground mask, matched ground-truth indices, target boxes and soft class scores. It must work for images with no vehicles as well as crowded images.

Implement CIoU with tensor operations. Use the PyTorch BCE-with-logits and L1 functions for the other losses. Keep the weighting, normalization, regression-target construction and batch reduction consistent with the reference. In particular, check the target-distance handling for STAL points outside the original box.

Apply ProgLoss to the two branch losses. Log all six loss terms, both foreground counts and both branch weights. Do not add an objectness or centerness loss from another YOLO version or FCOS.

### 6.7 Step 6 — Implement inference

For O2O (our proposed main mode):

1. Decode distances to boxes.
2. Apply sigmoid to class logits.
3. Use the reference two-stage top-k selection to rank points and then class-point pairs.
4. Apply the agreed score and detection-count limits; handle invalid boxes.
5. Return boxes, scores and labels without NMS.

For O2M: decode, apply sigmoid, filter by score and use class-aware NMS. Reuse the shared NMS utility if its behavior matches our needs.

NMS-free does not mean that there is no postprocessing. Both modes must map boxes back to the original image and follow the same agreed evaluation policy. A high score threshold for visualization must not be used by mistake for AP evaluation.

### 6.8 Step 7 — Connect to the shared framework

The project already has dataset loaders, a trainer, an evaluator, a benchmark and a CLI. We do not need to write a second training framework.

Use `BaseDetectorAdapter.compute_loss()` for training and `predict()` for inference. Confirm the actual adapter signatures and registry before writing code. Register the local model clearly, so the old Ultralytics wrapper cannot run by mistake.

The shared image format is RGB float `[3, H, W]` in `[0, 1]`. Do not divide these tensors by 255 again. Do not add ImageNet mean/std normalization by default. Keep the agreed resize policy and pad images to a multiple of 32. For example, if there is no resizing, a 960 × 540 image can be padded on the bottom to 960 × 544.

Keep scale and padding information. Transform training boxes with the image and map predicted boxes back to original pixel coordinates for evaluation. Handle padding points explicitly and follow the shared ignore-region rules. Do not change FCOS or other detector behavior to fit YOLO.

## 7. Verify the implementation before real training

**Next: run a backward check on CPU.** Use a fresh forward pass for each branch in training mode, with gradients cleared between passes. Use a small temporary scalar such as the mean of squared raw outputs, not a detection loss yet. Verify finite gradients in the active head. With only the one-to-many branch, shared backbone and neck parameters should receive gradients. With only the one-to-one branch, they should receive none.

Then implement and test point grids and XYXY decoding, target assignment, and the real losses. Connect the detector to the shared trainer and try to overfit a tiny fixed batch before a Kaggle run. A passing shape test does not show that the model learns.

| Test | What to check |
|---|---|
| Block test | Output shapes, parameter counts and gradients |
| Full model test | Both head outputs and feature shapes |
| Reference forward test | Same weights and BN buffers give close outputs in FP32 |
| Geometry test | Correct grid order, box decoding and coordinate conversion |
| Assignment test | Same matches, scores and masks as reference; tiny boxes, conflicts and empty images |
| Loss test | Same component losses and gradients for the same inputs |
| Detach test | O2O loss updates its head but does not update shared features |
| Inference test | Same top-k/NMS results, including crowded and empty images |
| Overfit test | Both heads learn meaningful predictions on a tiny fixed training set |
| Integration test | CPU smoke test, checkpoint/resume, evaluation, inference and benchmark; then GPU/AMP |

Pin one official Ultralytics commit before running parity tests. Compare with that same commit during all reference tests. Use identical input tensors, parameters, device, dtype and model mode. Set numerical tolerances before comparing. Reference weights are for verification only, not for initializing the real random-start training runs. Save the results in `docs/yolo_verification.md`.

## 8. Training and evaluation in our project

Train UA-DETRAC first, then SOICT. Use a separate four-class model and a separate experiment config for each dataset.

| Dataset | UA-DETRAC | SOICT Hackathon 2024 |
|---|---|---|
| Image size | 960 × 540 | 1280 × 720 |
| Train images | 6,731 | 4,804 |
| Validation images | 1,501 | 1,407 |
| Test images | 56,167 | 681 |
| Classes | car, van, bus, others | car, motorbike, tourist bus, truck |

The UA-DETRAC counts use the current train/validation stride of 10 and the full test set. Follow the scene-group split and rules D1–D8, including small-object definitions, occlusion metadata, truncation and ignore regions. Use the class mappings from the actual loaders, not the order in this table. Report occlusion metrics on SOICT only if the annotations support them.

For a fair comparison, use the shared training settings approved by the group. The first baseline should use random initialization and the shared SGD or AdamW optimizer, unless the group agrees otherwise. The official recipe uses MuSGD and pretraining, so our experiments do not reproduce the published checkpoint. Agree on input size, augmentations, learning rate, batch size, training budget and seeds. Do not tune on the test set.

The existing command entry points are:

```bash
python -m src.cli.train --help
python -m src.cli.evaluate --help
python -m src.cli.benchmark --help
python -m src.cli.infer --help
```

Exact training commands will be added after we check the CLI flags and finish the adapter. The planned configs are `configs/experiments/yolo26m.yaml` and `configs/experiments/yolo26m_soict.yaml`.

### 8.1 Evaluation metrics

Precision measures how many predicted detections are correct. Recall measures how many ground-truth objects the detector finds. Average Precision (AP) summarizes the precision-recall curve for a class. Mean Average Precision (mAP) averages AP across classes. COCO AP@[0.50:0.95] also averages over several IoU thresholds.

| Research question | Metrics |
|---|---|
| Overall accuracy | COCO mAP, AP50, AP75 where supported |
| Class accuracy | Per-class AP |
| Small objects | AP-small, AP-medium, AP-large; DETRAC size groups |
| Occlusion | AP by occlusion level and source, where supported |
| Speed | Mean latency, p50, p95, FPS |
| Resources | Parameter count, peak GPU memory |
| Stability | Variation across independent seeds |

Use the shared evaluator and the original-image size groups. Compare both inference heads with the same checkpoint, device, precision, input protocol, warmup and detection limits. Measure end-to-end latency with decoding and postprocessing. The current benchmark's `include_postprocess` flag does not actually disable postprocessing; do not use it as proof of forward-only timing.

Save resolved configs, checkpoints, training logs, validation and test metrics, benchmark reports, source commit IDs and package versions. Use validation to choose the checkpoint, then test with the fixed protocol. Detection accuracy does not measure vehicle counting or signal-control quality directly; those are later phases.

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

Project structure and dataset notes are based on the supplied `summary.md` from 8 December 2026. Verify those notes against the repo before integration. Implementation status and smoke test results reflect the 9 December coding session. Before coding, also read the actual `AGENTS.md`, `docs/architecture_and_plan.md`, `docs/dataset.md` and `docs/fcos_usage.md`. The upstream links can change; pin a commit and check the AGPL-3.0 license before implementation. No full training or evaluation runs have been reported for this local YOLO26m.
