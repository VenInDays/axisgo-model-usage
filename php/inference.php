<?php
/**
 * AxisGo AI Model Inference - PHP Example
 *
 * Usage:
 *   php inference.php <model.bin> <image.jpg>
 *
 * Requires: PHP 7.4+ with GD extension
 */

// Architecture constants (V3)
define('IMG_SIZE', 32);
define('CONV1_FILTERS', 8);
define('CONV1_OUT', IMG_SIZE - 2);  // 30
define('POOL1_SIZE', CONV1_OUT / 2);  // 15
define('CONV2_FILTERS', 16);
define('CONV2_OUT', POOL1_SIZE - 2);  // 13
define('POOL2_SIZE', CONV2_OUT / 2);  // 6
define('FLAT_DIM', POOL2_SIZE * POOL2_SIZE * CONV2_FILTERS);  // 576
define('HIDDEN_DIM', 64);
define('OUTPUT_DIM', 2);

/**
 * Load model from .bin file
 */
function loadModel(string $path): array {
    $f = fopen($path, 'rb');

    // Read header
    $magic = fread($f, 4);
    if ($magic !== 'AIMD' && $magic !== 'AICK') {
        throw new RuntimeException("Invalid magic: $magic");
    }

    $version = unpack('N', fread($f, 4))[1];
    $imgSize = unpack('N', fread($f, 4))[1];
    $conv1Filters = unpack('N', fread($f, 4))[1];
    $conv2Filters = unpack('N', fread($f, 4))[1];
    $hiddenDim = unpack('N', fread($f, 4))[1];

    // Skip checkpoint extra fields
    if ($magic === 'AICK') {
        fread($f, 16); // 4 floats
    }

    // Read all remaining floats
    $data = stream_get_contents($f);
    fclose($f);

    $nFloats = strlen($data) / 4;
    $allFloats = unpack('N' . $nFloats, $data);

    // Convert big-endian int32 to float32
    $floats = [];
    for ($i = 1; $i <= $nFloats; $i++) {
        $intVal = $allFloats[$i];
        $floats[] = unpack('f', pack('L', $intVal))[1];
    }

    return parseWeights($floats);
}

/**
 * Parse flat weight array into structured model
 */
function parseWeights(array &$w): array {
    $idx = 0;

    $read = function($shape) use (&$w, &$idx) {
        $size = array_product($shape);
        $data = array_slice($w, $idx, $size);
        $idx += $size;

        // Reshape based on shape
        if (count($shape) === 1) {
            return $data;
        }
        // For multi-dimensional, we store as flat with shape metadata
        return ['data' => $data, 'shape' => $shape];
    };

    return [
        'conv1_w' => $read([CONV1_FILTERS, 3, 3, 3]),
        'conv1_b' => $read([CONV1_FILTERS]),
        'conv2_w' => $read([CONV2_FILTERS, 3, 3, CONV1_FILTERS]),
        'conv2_b' => $read([CONV2_FILTERS]),
        'dense1_w' => $read([FLAT_DIM, HIDDEN_DIM]),
        'dense1_b' => $read([HIDDEN_DIM]),
        'dense2_w' => $read([HIDDEN_DIM, OUTPUT_DIM]),
        'dense2_b' => $read([OUTPUT_DIM]),
    ];
}

/**
 * Load image and preprocess to [3][32][32]
 */
function loadImage(string $path): array {
    $img = imagecreatefromjpeg($path);
    if (!$img) $img = imagecreatefrompng($path);
    if (!$img) $img = imagecreatefromwebp($path);
    if (!$img) throw new RuntimeException("Cannot load image: $path");

    $resized = imagecreatetruecolor(IMG_SIZE, IMG_SIZE);
    imagecopyresampled($resized, $img, 0, 0, 0, 0, IMG_SIZE, IMG_SIZE,
        imagesx($img), imagesy($img));

    $pixels = array_fill(0, 3, array_fill(0, IMG_SIZE, array_fill(0, IMG_SIZE, 0.0)));

    for ($y = 0; $y < IMG_SIZE; $y++) {
        for ($x = 0; $x < IMG_SIZE; $x++) {
            $rgb = imagecolorat($resized, $x, $y);
            $pixels[0][$y][$x] = (($rgb >> 16) & 0xFF) / 255.0;
            $pixels[1][$y][$x] = (($rgb >> 8) & 0xFF) / 255.0;
            $pixels[2][$y][$x] = ($rgb & 0xFF) / 255.0;
        }
    }

    imagedestroy($img);
    imagedestroy($resized);
    return $pixels;
}

/**
 * 2D convolution
 */
function conv2d(array $input, array $weights, array $bias): array {
    $wData = is_array($weights) && isset($weights['data']) ? $weights['data'] : $weights;
    $cOut = CONV1_FILTERS; // or CONV2_FILTERS depending on layer
    $k = 3;
    $cIn = count($input);
    $hIn = count($input[0]);
    $wIn = count($input[0][0]);
    $hOut = $hIn - $k + 1;
    $wOut = $wIn - $k + 1;

    // Determine cOut from bias size
    $cOut = count($bias);

    $output = array_fill(0, $cOut, array_fill(0, $hOut, array_fill(0, $wOut, 0.0)));

    for ($f = 0; $f < $cOut; $f++) {
        for ($i = 0; $i < $hOut; $i++) {
            for ($j = 0; $j < $wOut; $j++) {
                $val = $bias[$f];
                for ($ki = 0; $ki < $k; $ki++) {
                    for ($kj = 0; $kj < $k; $kj++) {
                        for ($c = 0; $c < $cIn; $c++) {
                            $wIdx = $f * $k * $k * $cIn + $ki * $k * $cIn + $kj * $cIn + $c;
                            $val += $wData[$wIdx] * $input[$c][$i + $ki][$j + $kj];
                        }
                    }
                }
                $output[$f][$i][$j] = max(0, $val); // ReLU
            }
        }
    }

    return $output;
}

/**
 * Max pooling 2x2
 */
function maxpool2x2(array $input): array {
    $c = count($input);
    $h = count($input[0]);
    $w = count($input[0][0]);
    $hOut = $h / 2;
    $wOut = $w / 2;

    $output = array_fill(0, $c, array_fill(0, $hOut, array_fill(0, $wOut, 0.0)));

    for ($f = 0; $f < $c; $f++) {
        for ($i = 0; $i < $hOut; $i++) {
            for ($j = 0; $j < $wOut; $j++) {
                $output[$f][$i][$j] = max(
                    $input[$f][$i*2][$j*2],
                    $input[$f][$i*2][$j*2+1],
                    $input[$f][$i*2+1][$j*2],
                    $input[$f][$i*2+1][$j*2+1]
                );
            }
        }
    }

    return $output;
}

/**
 * Softmax
 */
function softmax(array $x): array {
    $maxVal = max($x);
    $exps = array_map(fn($v) => exp($v - $maxVal), $x);
    $sum = array_sum($exps);
    return array_map(fn($e) => $e / $sum, $exps);
}

/**
 * Run inference
 */
function infer(array $model, string $imagePath): array {
    $img = loadImage($imagePath);

    // Conv1 + ReLU + Pool
    $conv1 = conv2d($img, $model['conv1_w'], $model['conv1_b']);
    $pool1 = maxpool2x2($conv1);

    // Conv2 + ReLU + Pool
    $conv2 = conv2d($pool1, $model['conv2_w'], $model['conv2_b']);
    $pool2 = maxpool2x2($conv2);

    // Flatten
    $flat = [];
    for ($f = 0; $f < CONV2_FILTERS; $f++) {
        for ($i = 0; $i < POOL2_SIZE; $i++) {
            for ($j = 0; $j < POOL2_SIZE; $j++) {
                $flat[] = $pool2[$f][$i][$j];
            }
        }
    }

    // Dense1 + ReLU
    $d1w = $model['dense1_w'];
    $d1wData = is_array($d1w) && isset($d1w['data']) ? $d1w['data'] : $d1w;
    $d1b = $model['dense1_b'];
    $hidden = [];
    for ($h = 0; $h < HIDDEN_DIM; $h++) {
        $sum = $d1b[$h];
        for ($i = 0; $i < FLAT_DIM; $i++) {
            $sum += $flat[$i] * $d1wData[$i * HIDDEN_DIM + $h];
        }
        $hidden[] = max(0, $sum); // ReLU
    }

    // Dense2 + Softmax
    $d2w = $model['dense2_w'];
    $d2wData = is_array($d2w) && isset($d2w['data']) ? $d2w['data'] : $d2w;
    $d2b = $model['dense2_b'];
    $logits = [];
    for ($o = 0; $o < OUTPUT_DIM; $o++) {
        $sum = $d2b[$o];
        for ($h = 0; $h < HIDDEN_DIM; $h++) {
            $sum += $hidden[$h] * $d2wData[$h * OUTPUT_DIM + $o];
        }
        $logits[] = $sum;
    }

    $probs = softmax($logits);
    $predicted = $probs[0] > $probs[1] ? 0 : 1;
    $label = $predicted === 0 ? "LIKE / SFW" : "NON-LIKE / NSFW";

    return [
        'label' => $label,
        'class' => $predicted,
        'like_probability' => $probs[0],
        'nonlike_probability' => $probs[1],
        'confidence' => $probs[$predicted],
    ];
}

// Main
if ($argc < 3) {
    echo "Usage: php inference.php <model.bin> <image.jpg>\n";
    exit(1);
}

$modelPath = $argv[1];
$imagePath = $argv[2];

echo "Loading model from $modelPath...\n";
$model = loadModel($modelPath);

echo "Running inference on $imagePath...\n";
$result = infer($model, $imagePath);

echo "\nResult: {$result['label']}\n";
echo "Confidence: " . number_format($result['confidence'] * 100, 1) . "%\n";
echo "LIKE/SFW: " . number_format($result['like_probability'] * 100, 1) . "%\n";
echo "NON-LIKE/NSFW: " . number_format($result['nonlike_probability'] * 100, 1) . "%\n";
