import java.io.*;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;

/**
 * AxisGo AI Model Inference - Java Example
 *
 * Usage:
 *   javac AxisGoInference.java
 *   java AxisGoInference model.bin image.jpg
 */
public class AxisGoInference {

    // Architecture constants (V3)
    static final int IMG_SIZE = 32;
    static final int CONV1_FILTERS = 8;
    static final int CONV1_OUT = IMG_SIZE - 2;  // 30
    static final int POOL1_SIZE = CONV1_OUT / 2;  // 15
    static final int CONV2_FILTERS = 16;
    static final int CONV2_OUT = POOL1_SIZE - 2;  // 13
    static final int POOL2_SIZE = CONV2_OUT / 2;  // 6
    static final int FLAT_DIM = POOL2_SIZE * POOL2_SIZE * CONV2_FILTERS;  // 576
    static final int HIDDEN_DIM = 64;
    static final int OUTPUT_DIM = 2;

    static class Model {
        float[][][][] conv1W;  // [8][3][3][3]
        float[] conv1B;        // [8]
        float[][][][] conv2W;  // [16][3][3][8]
        float[] conv2B;        // [16]
        float[][] dense1W;     // [576][64]
        float[] dense1B;       // [64]
        float[][] dense2W;     // [64][2]
        float[] dense2B;       // [2]
    }

    static Model loadModel(String path) throws IOException {
        DataInputStream dis = new DataInputStream(
            new BufferedInputStream(new FileInputStream(path)));

        // Read header
        byte[] magic = new byte[4];
        dis.readFully(magic);
        String magicStr = new String(magic);
        if (!magicStr.equals("AIMD") && !magicStr.equals("AICK")) {
            throw new IOException("Invalid magic: " + magicStr);
        }

        int version = dis.readInt();
        int imgSize = dis.readInt();
        int conv1F = dis.readInt();
        int conv2F = dis.readInt();
        int hidden = dis.readInt();

        // Skip checkpoint extra fields
        if (magicStr.equals("AICK")) {
            dis.readFloat(); dis.readFloat(); dis.readFloat(); dis.readFloat();
        }

        Model m = new Model();

        // Conv1 weights
        m.conv1W = new float[CONV1_FILTERS][3][3][3];
        for (int f = 0; f < CONV1_FILTERS; f++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    for (int c = 0; c < 3; c++)
                        m.conv1W[f][i][j][c] = dis.readFloat();
        m.conv1B = new float[CONV1_FILTERS];
        for (int f = 0; f < CONV1_FILTERS; f++)
            m.conv1B[f] = dis.readFloat();

        // Conv2 weights
        m.conv2W = new float[CONV2_FILTERS][3][3][CONV1_FILTERS];
        for (int f = 0; f < CONV2_FILTERS; f++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    for (int c = 0; c < CONV1_FILTERS; c++)
                        m.conv2W[f][i][j][c] = dis.readFloat();
        m.conv2B = new float[CONV2_FILTERS];
        for (int f = 0; f < CONV2_FILTERS; f++)
            m.conv2B[f] = dis.readFloat();

        // Dense1 weights
        m.dense1W = new float[FLAT_DIM][HIDDEN_DIM];
        for (int i = 0; i < FLAT_DIM; i++)
            for (int h = 0; h < HIDDEN_DIM; h++)
                m.dense1W[i][h] = dis.readFloat();
        m.dense1B = new float[HIDDEN_DIM];
        for (int h = 0; h < HIDDEN_DIM; h++)
            m.dense1B[h] = dis.readFloat();

        // Dense2 weights
        m.dense2W = new float[HIDDEN_DIM][OUTPUT_DIM];
        for (int h = 0; h < HIDDEN_DIM; h++)
            for (int o = 0; o < OUTPUT_DIM; o++)
                m.dense2W[h][o] = dis.readFloat();
        m.dense2B = new float[OUTPUT_DIM];
        for (int o = 0; o < OUTPUT_DIM; o++)
            m.dense2B[o] = dis.readFloat();

        dis.close();
        return m;
    }

    static float[][][] loadImage(String path) throws IOException {
        BufferedImage img = ImageIO.read(new File(path));
        BufferedImage resized = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB);
        resized.getGraphics().drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE, null);

        float[][][] pixels = new float[3][IMG_SIZE][IMG_SIZE];
        for (int y = 0; y < IMG_SIZE; y++) {
            for (int x = 0; x < IMG_SIZE; x++) {
                int rgb = resized.getRGB(x, y);
                pixels[0][y][x] = ((rgb >> 16) & 0xFF) / 255.0f;
                pixels[1][y][x] = ((rgb >> 8) & 0xFF) / 255.0f;
                pixels[2][y][x] = (rgb & 0xFF) / 255.0f;
            }
        }
        return pixels;
    }

    static float[][][] conv2d(float[][][] input, float[][][][] weights, float[] bias) {
        int cOut = bias.length;
        int cIn = input.length;
        int hIn = input[0].length;
        int wIn = input[0][0].length;
        int hOut = hIn - 2;
        int wOut = wIn - 2;
        float[][][] output = new float[cOut][hOut][wOut];

        for (int f = 0; f < cOut; f++) {
            for (int i = 0; i < hOut; i++) {
                for (int j = 0; j < wOut; j++) {
                    float sum = bias[f];
                    for (int ki = 0; ki < 3; ki++) {
                        for (int kj = 0; kj < 3; kj++) {
                            for (int c = 0; c < cIn; c++) {
                                sum += weights[f][ki][kj][c] * input[c][i+ki][j+kj];
                            }
                        }
                    }
                    output[f][i][j] = Math.max(0, sum); // ReLU
                }
            }
        }
        return output;
    }

    static float[][][] maxpool2x2(float[][][] input) {
        int c = input.length;
        int h = input[0].length;
        int w = input[0][0].length;
        int hOut = h / 2;
        int wOut = w / 2;
        float[][][] output = new float[c][hOut][wOut];

        for (int f = 0; f < c; f++) {
            for (int i = 0; i < hOut; i++) {
                for (int j = 0; j < wOut; j++) {
                    output[f][i][j] = Math.max(
                        Math.max(input[f][i*2][j*2], input[f][i*2][j*2+1]),
                        Math.max(input[f][i*2+1][j*2], input[f][i*2+1][j*2+1])
                    );
                }
            }
        }
        return output;
    }

    static float[] softmax(float[] x) {
        float maxVal = Float.NEGATIVE_INFINITY;
        for (float v : x) maxVal = Math.max(maxVal, v);
        float[] exps = new float[x.length];
        float sum = 0;
        for (int i = 0; i < x.length; i++) {
            exps[i] = (float) Math.exp(x[i] - maxVal);
            sum += exps[i];
        }
        for (int i = 0; i < x.length; i++) exps[i] /= sum;
        return exps;
    }

    static float[] infer(Model m, String imagePath) throws IOException {
        float[][][] img = loadImage(imagePath);

        // Conv1 + ReLU + Pool
        float[][][] conv1 = conv2d(img, m.conv1W, m.conv1B);
        float[][][] pool1 = maxpool2x2(conv1);

        // Conv2 + ReLU + Pool
        float[][][] conv2 = conv2d(pool1, m.conv2W, m.conv2B);
        float[][][] pool2 = maxpool2x2(conv2);

        // Flatten
        float[] flat = new float[FLAT_DIM];
        int idx = 0;
        for (int f = 0; f < CONV2_FILTERS; f++)
            for (int i = 0; i < POOL2_SIZE; i++)
                for (int j = 0; j < POOL2_SIZE; j++)
                    flat[idx++] = pool2[f][i][j];

        // Dense1 + ReLU
        float[] hidden = new float[HIDDEN_DIM];
        for (int h = 0; h < HIDDEN_DIM; h++) {
            float sum = m.dense1B[h];
            for (int i = 0; i < FLAT_DIM; i++)
                sum += flat[i] * m.dense1W[i][h];
            hidden[h] = Math.max(0, sum);
        }

        // Dense2 + Softmax
        float[] logits = new float[OUTPUT_DIM];
        for (int o = 0; o < OUTPUT_DIM; o++) {
            float sum = m.dense2B[o];
            for (int h = 0; h < HIDDEN_DIM; h++)
                sum += hidden[h] * m.dense2W[h][o];
            logits[o] = sum;
        }

        return softmax(logits);
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.out.println("Usage: java AxisGoInference <model.bin> <image.jpg>");
            return;
        }

        System.out.println("Loading model from " + args[0] + "...");
        Model model = loadModel(args[0]);

        System.out.println("Running inference on " + args[1] + "...");
        float[] probs = infer(model, args[1]);

        int predicted = probs[0] > probs[1] ? 0 : 1;
        String label = predicted == 0 ? "LIKE / SFW" : "NON-LIKE / NSFW";

        System.out.println("\nResult: " + label);
        System.out.printf("Confidence: %.1f%%\n", probs[predicted] * 100);
        System.out.printf("LIKE/SFW: %.1f%%\n", probs[0] * 100);
        System.out.printf("NON-LIKE/NSFW: %.1f%%\n", probs[1] * 100);
    }
}
