# AxisGo AI Model Usage

Examples for loading and running inference with AxisGo AI Trainer exported models (.ckpt and .bin files).

## Model Format

### Architecture V3
```
Input(32x32x3)
  → Conv1(8 filters, 3x3, ReLU) → 30x30x8
  → MaxPool(2x2) → 15x15x8
  → Conv2(16 filters, 3x3, ReLU) → 13x13x16
  → MaxPool(2x2) → 6x6x16 = 576
  → Dense1(64, ReLU)
  → Dense2(2, Softmax)
```

### Binary Format (.bin)

| Offset | Size | Description |
|--------|------|-------------|
| 0 | 4 bytes | Magic: "AIMD" |
| 4 | 4 bytes | Version: 3 (int32 big-endian) |
| 8 | 4 bytes | IMG_SIZE: 32 (int32 big-endian) |
| 12 | 4 bytes | CONV1_FILTERS: 8 (int32 big-endian) |
| 16 | 4 bytes | CONV2_FILTERS: 16 (int32 big-endian) |
| 20 | 4 bytes | HIDDEN_DIM: 64 (int32 big-endian) |
| 24+ | floats | Weights (float32 big-endian) |

### Weight Order
1. `conv1_weights[8][3][3][3]` + `conv1_bias[8]`
2. `conv2_weights[16][3][3][8]` + `conv2_bias[16]`
3. `dense1_weights[576][64]` + `dense1_bias[64]`
4. `dense2_weights[64][2]` + `dense2_bias[2]`

### Checkpoint Format (.ckpt)

| Offset | Size | Description |
|--------|------|-------------|
| 0 | 4 bytes | Magic: "AICK" |
| 4 | 4 bytes | Version: 3 (int32 big-endian) |
| 8 | 4 bytes | IMG_SIZE: 32 (int32 big-endian) |
| 12 | 4 bytes | CONV1_FILTERS: 8 (int32 big-endian) |
| 16 | 4 bytes | CONV2_FILTERS: 16 (int32 big-endian) |
| 20 | 4 bytes | HIDDEN_DIM: 64 (int32 big-endian) |
| 24+ | 4 floats | learning_rate, dropout_rate, l2_lambda, augmentation_intensity |
| 40+ | floats | Weights (same order as .bin) |

## Output

The model outputs a 2-element softmax probability array:
- `[0]` = LIKE / SFW probability
- `[1]` = NON-LIKE / NSFW probability

Classification: `argmax(probs)` → 0 = LIKE/SFW, 1 = NON-LIKE/NSFW

## Language Examples

- [Python](python/inference.py) - Full implementation with PIL
- [PHP](php/inference.php) - Full implementation with GD
- [Java](java/AxisGoInference.java) - Full implementation with BufferedImage
- [Go](go/inference.go) - Full implementation with image
- [Node.js](nodejs/inference.js) - Full implementation with sharp/jimp

## Quick Start (Python)

```bash
pip install pillow numpy
python python/inference.py model.bin test_image.jpg
```

## License

Copyright 2026 AxisGo. All rights reserved.
