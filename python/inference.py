#!/usr/bin/env python3
"""
AxisGo AI Model Inference - Python Example

Usage:
    pip install pillow numpy
    python inference.py <model.bin> <image.jpg>
"""

import struct
import sys
import numpy as np
from PIL import Image


# Architecture constants (V3)
IMG_SIZE = 32
CONV1_FILTERS = 8
CONV1_OUT = IMG_SIZE - 2  # 30
POOL1_SIZE = CONV1_OUT // 2  # 15
CONV2_FILTERS = 16
CONV2_OUT = POOL1_SIZE - 2  # 13
POOL2_SIZE = CONV2_OUT // 2  # 6
FLAT_DIM = POOL2_SIZE * POOL2_SIZE * CONV2_FILTERS  # 576
HIDDEN_DIM = 64
OUTPUT_DIM = 2


def load_model(path: str):
    """Load .bin or .ckpt model file."""
    with open(path, 'rb') as f:
        magic = f.read(4).decode('ascii')
        if magic not in ('AIMD', 'AICK'):
            raise ValueError(f"Invalid magic: {magic}")

        version = struct.unpack('>i', f.read(4))[0]
        img_size = struct.unpack('>i', f.read(4))[0]
        conv1_filters = struct.unpack('>i', f.read(4))[0]
        conv2_filters = struct.unpack('>i', f.read(4))[0]
        hidden_dim = struct.unpack('>i', f.read(4))[0]

        # Read checkpoint extra fields
        if magic == 'AICK':
            lr, dropout, l2, aug = struct.unpack('>ffff', f.read(16))

        # Read all remaining floats
        data = f.read()
        n_floats = len(data) // 4
        weights = np.frombuffer(data, dtype='>f4')  # big-endian float32

    return parse_weights(weights)


def parse_weights(w: np.ndarray):
    """Parse flat weight array into structured dict."""
    idx = 0

    def read(shape):
        nonlocal idx
        size = int(np.prod(shape))
        data = w[idx:idx+size].reshape(shape)
        idx += size
        return data.copy()

    model = {}
    # Conv1: [8][3][3][3] + bias[8]
    model['conv1_w'] = read((CONV1_FILTERS, 3, 3, 3))
    model['conv1_b'] = read((CONV1_FILTERS,))

    # Conv2: [16][3][3][8] + bias[16]
    model['conv2_w'] = read((CONV2_FILTERS, 3, 3, CONV1_FILTERS))
    model['conv2_b'] = read((CONV2_FILTERS,))

    # Dense1: [576][64] + bias[64]
    model['dense1_w'] = read((FLAT_DIM, HIDDEN_DIM))
    model['dense1_b'] = read((HIDDEN_DIM,))

    # Dense2: [64][2] + bias[2]
    model['dense2_w'] = read((HIDDEN_DIM, OUTPUT_DIM))
    model['dense2_b'] = read((OUTPUT_DIM,))

    return model


def load_image(path: str) -> np.ndarray:
    """Load and preprocess image to [3][32][32] float32 array."""
    img = Image.open(path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    pixels = np.array(img, dtype=np.float32) / 255.0  # [H, W, 3]
    # Transpose to [3, H, W]
    return pixels.transpose(2, 0, 1)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def conv2d(input: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    2D convolution without padding.
    input: [C_in][H][W]
    weights: [C_out][K][K][C_in]
    bias: [C_out]
    returns: [C_out][H-K+1][W-K+1]
    """
    c_out = weights.shape[0]
    k = weights.shape[1]
    h_out = input.shape[1] - k + 1
    w_out = input.shape[2] - k + 1
    output = np.zeros((c_out, h_out, w_out), dtype=np.float32)

    for f in range(c_out):
        for i in range(h_out):
            for j in range(w_out):
                val = bias[f]
                for ki in range(k):
                    for kj in range(k):
                        for c in range(input.shape[0]):
                            val += weights[f, ki, kj, c] * input[c, i+ki, j+kj]
                output[f, i, j] = val

    return output


def maxpool2x2(input: np.ndarray) -> np.ndarray:
    """Max pooling 2x2."""
    c, h, w = input.shape
    return input.reshape(c, h//2, 2, w//2, 2).max(axis=(2, 4))


def infer(model: dict, image_path: str) -> dict:
    """Run inference on a single image."""
    # Load image [3][32][32]
    img = load_image(image_path)

    # Conv1 + ReLU + Pool
    conv1 = conv2d(img, model['conv1_w'], model['conv1_b'])
    conv1 = relu(conv1)
    pool1 = maxpool2x2(conv1)  # [8][15][15]

    # Conv2 + ReLU + Pool
    conv2 = conv2d(pool1, model['conv2_w'], model['conv2_b'])
    conv2 = relu(conv2)
    pool2 = maxpool2x2(conv2)  # [16][6][6]

    # Flatten
    flat = pool2.flatten()  # [576]

    # Dense1 + ReLU
    hidden = flat @ model['dense1_w'] + model['dense1_b']
    hidden = relu(hidden)  # [64]

    # Dense2 + Softmax
    logits = hidden @ model['dense2_w'] + model['dense2_b']  # [2]
    probs = softmax(logits)

    predicted = int(np.argmax(probs))
    label = "LIKE / SFW" if predicted == 0 else "NON-LIKE / NSFW"

    return {
        "label": label,
        "class": predicted,
        "like_probability": float(probs[0]),
        "nonlike_probability": float(probs[1]),
        "confidence": float(probs[predicted])
    }


def main():
    if len(sys.argv) < 3:
        print("Usage: python inference.py <model.bin> <image.jpg>")
        sys.exit(1)

    model_path = sys.argv[1]
    image_path = sys.argv[2]

    print(f"Loading model from {model_path}...")
    model = load_model(model_path)

    print(f"Running inference on {image_path}...")
    result = infer(model, image_path)

    print(f"\nResult: {result['label']}")
    print(f"Confidence: {result['confidence']:.1%}")
    print(f"LIKE/SFW: {result['like_probability']:.1%}")
    print(f"NON-LIKE/NSFW: {result['nonlike_probability']:.1%}")


if __name__ == '__main__':
    main()
