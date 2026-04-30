/**
 * AxisGo AI Model Inference - Node.js Example
 *
 * Usage:
 *   npm install sharp
 *   node inference.js <model.bin> <image.jpg>
 */

const fs = require('fs');
const path = require('path');

// Architecture constants (V3)
const IMG_SIZE = 32;
const CONV1_FILTERS = 8;
const CONV1_OUT = IMG_SIZE - 2;  // 30
const POOL1_SIZE = Math.floor(CONV1_OUT / 2);  // 15
const CONV2_FILTERS = 16;
const CONV2_OUT = POOL1_SIZE - 2;  // 13
const POOL2_SIZE = Math.floor(CONV2_OUT / 2);  // 6
const FLAT_DIM = POOL2_SIZE * POOL2_SIZE * CONV2_FILTERS;  // 576
const HIDDEN_DIM = 64;
const OUTPUT_DIM = 2;

/**
 * Load model from .bin or .ckpt file
 */
function loadModel(modelPath) {
    const buf = fs.readFileSync(modelPath);
    let offset = 0;

    // Read header
    const magic = buf.toString('ascii', 0, 4);
    if (magic !== 'AIMD' && magic !== 'AICK') {
        throw new Error(`Invalid magic: ${magic}`);
    }
    offset = 4;

    const version = buf.readInt32BE(offset); offset += 4;
    const imgSize = buf.readInt32BE(offset); offset += 4;
    const conv1F = buf.readInt32BE(offset); offset += 4;
    const conv2F = buf.readInt32BE(offset); offset += 4;
    const hiddenDim = buf.readInt32BE(offset); offset += 4;

    // Skip checkpoint extra fields
    if (magic === 'AICK') {
        offset += 16; // 4 floats
    }

    // Read all remaining floats
    const floatCount = Math.floor((buf.length - offset) / 4);
    const floats = new Float32Array(floatCount);
    for (let i = 0; i < floatCount; i++) {
        // Read big-endian float32
        const intVal = buf.readInt32BE(offset + i * 4);
        floats[i] = Buffer.from(new Int32Array([intVal]).buffer).readFloatLE(0);
    }

    return parseWeights(Array.from(floats));
}

function parseWeights(w) {
    let idx = 0;

    function read(size) {
        const data = w.slice(idx, idx + size);
        idx += size;
        return data;
    }

    return {
        conv1_w: read(CONV1_FILTERS * 3 * 3 * 3),
        conv1_b: read(CONV1_FILTERS),
        conv2_w: read(CONV2_FILTERS * 3 * 3 * CONV1_FILTERS),
        conv2_b: read(CONV2_FILTERS),
        dense1_w: read(FLAT_DIM * HIDDEN_DIM),
        dense1_b: read(HIDDEN_DIM),
        dense2_w: read(HIDDEN_DIM * OUTPUT_DIM),
        dense2_b: read(OUTPUT_DIM),
    };
}

/**
 * Load and preprocess image to [3][32][32]
 */
async function loadImage(imagePath) {
    const sharp = require('sharp');
    const { data, info } = await sharp(imagePath)
        .resize(IMG_SIZE, IMG_SIZE)
        .raw()
        .toBuffer({ resolveWithObject: true });

    // data is [H, W, 3] uint8 RGB
    const pixels = new Array(3);
    for (let c = 0; c < 3; c++) {
        pixels[c] = new Array(IMG_SIZE);
        for (let y = 0; y < IMG_SIZE; y++) {
            pixels[c][y] = new Float32Array(IMG_SIZE);
            for (let x = 0; x < IMG_SIZE; x++) {
                pixels[c][y][x] = data[(y * IMG_SIZE + x) * 3 + c] / 255.0;
            }
        }
    }
    return pixels;
}

/**
 * 2D convolution without padding, with ReLU
 */
function conv2d(input, weights, bias, cIn, cOut, hIn, wIn) {
    const k = 3;
    const hOut = hIn - k + 1;
    const wOut = wIn - k + 1;
    const output = new Array(cOut);

    for (let f = 0; f < cOut; f++) {
        output[f] = new Float32Array(hOut * wOut);
        for (let i = 0; i < hOut; i++) {
            for (let j = 0; j < wOut; j++) {
                let sum = bias[f];
                for (let ki = 0; ki < k; ki++) {
                    for (let kj = 0; kj < k; kj++) {
                        for (let c = 0; c < cIn; c++) {
                            const wIdx = f * k * k * cIn + ki * k * cIn + kj * cIn + c;
                            sum += weights[wIdx] * input[c][i + ki][j + kj];
                        }
                    }
                }
                output[f][i * wOut + j] = Math.max(0, sum); // ReLU
            }
        }
    }

    return { data: output, h: hOut, w: wOut, c: cOut };
}

/**
 * Max pooling 2x2
 */
function maxpool2x2(input, h, w) {
    const c = input.length;
    const hOut = Math.floor(h / 2);
    const wOut = Math.floor(w / 2);
    const output = new Array(c);

    for (let f = 0; f < c; f++) {
        output[f] = new Float32Array(hOut * wOut);
        for (let i = 0; i < hOut; i++) {
            for (let j = 0; j < wOut; j++) {
                const v1 = input[f][(i * 2) * w + j * 2];
                const v2 = input[f][(i * 2) * w + j * 2 + 1];
                const v3 = input[f][(i * 2 + 1) * w + j * 2];
                const v4 = input[f][(i * 2 + 1) * w + j * 2 + 1];
                output[f][i * wOut + j] = Math.max(v1, v2, v3, v4);
            }
        }
    }

    return { data: output, h: hOut, w: wOut, c };
}

/**
 * Softmax
 */
function softmax(x) {
    const maxVal = Math.max(...x);
    const exps = x.map(v => Math.exp(v - maxVal));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(e => e / sum);
}

/**
 * Run inference
 */
async function infer(model, imagePath) {
    const img = await loadImage(imagePath);

    // Conv1 + ReLU + Pool
    const conv1 = conv2d(img, model.conv1_w, model.conv1_b, 3, CONV1_FILTERS, IMG_SIZE, IMG_SIZE);
    const pool1 = maxpool2x2(conv1.data, conv1.h, conv1.w);

    // Conv2 + ReLU + Pool
    const conv2 = conv2dFromPool1(pool1, model.conv2_w, model.conv2_b);
    const pool2 = maxpool2x2(conv2.data, conv2.h, conv2.w);

    // Flatten
    const flat = new Float32Array(FLAT_DIM);
    let idx = 0;
    for (let f = 0; f < CONV2_FILTERS; f++) {
        for (let i = 0; i < POOL2_SIZE; i++) {
            for (let j = 0; j < POOL2_SIZE; j++) {
                flat[idx++] = pool2.data[f][i * POOL2_SIZE + j];
            }
        }
    }

    // Dense1 + ReLU
    const hidden = new Float32Array(HIDDEN_DIM);
    for (let h = 0; h < HIDDEN_DIM; h++) {
        let sum = model.dense1_b[h];
        for (let i = 0; i < FLAT_DIM; i++) {
            sum += flat[i] * model.dense1_w[i * HIDDEN_DIM + h];
        }
        hidden[h] = Math.max(0, sum);
    }

    // Dense2 + Softmax
    const logits = new Float32Array(OUTPUT_DIM);
    for (let o = 0; o < OUTPUT_DIM; o++) {
        let sum = model.dense2_b[o];
        for (let h = 0; h < HIDDEN_DIM; h++) {
            sum += hidden[h] * model.dense2_w[h * OUTPUT_DIM + o];
        }
        logits[o] = sum;
    }

    const probs = softmax(Array.from(logits));
    const predicted = probs[0] > probs[1] ? 0 : 1;

    return {
        label: predicted === 0 ? "LIKE / SFW" : "NON-LIKE / NSFW",
        class: predicted,
        like_probability: probs[0],
        nonlike_probability: probs[1],
        confidence: probs[predicted],
    };
}

/**
 * Conv2D from pool1 output (different input format)
 */
function conv2dFromPool1(pool1, weights, bias) {
    const cIn = CONV1_FILTERS;
    const cOut = CONV2_FILTERS;
    const hIn = pool1.h;
    const wIn = pool1.w;
    const k = 3;
    const hOut = hIn - k + 1;
    const wOut = wIn - k + 1;
    const output = new Array(cOut);

    for (let f = 0; f < cOut; f++) {
        output[f] = new Float32Array(hOut * wOut);
        for (let i = 0; i < hOut; i++) {
            for (let j = 0; j < wOut; j++) {
                let sum = bias[f];
                for (let ki = 0; ki < k; ki++) {
                    for (let kj = 0; kj < k; kj++) {
                        for (let c = 0; c < cIn; c++) {
                            const wIdx = f * k * k * cIn + ki * k * cIn + kj * cIn + c;
                            sum += weights[wIdx] * pool1.data[c][(i + ki) * wIn + j + kj];
                        }
                    }
                }
                output[f][i * wOut + j] = Math.max(0, sum);
            }
        }
    }

    return { data: output, h: hOut, w: wOut, c: cOut };
}

// Main
async function main() {
    if (process.argv.length < 4) {
        console.log('Usage: node inference.js <model.bin> <image.jpg>');
        process.exit(1);
    }

    const modelPath = process.argv[2];
    const imagePath = process.argv[3];

    console.log(`Loading model from ${modelPath}...`);
    const model = loadModel(modelPath);

    console.log(`Running inference on ${imagePath}...`);
    const result = await infer(model, imagePath);

    console.log(`\nResult: ${result.label}`);
    console.log(`Confidence: ${(result.confidence * 100).toFixed(1)}%`);
    console.log(`LIKE/SFW: ${(result.like_probability * 100).toFixed(1)}%`);
    console.log(`NON-LIKE/NSFW: ${(result.nonlike_probability * 100).toFixed(1)}%`);
}

main().catch(console.error);
