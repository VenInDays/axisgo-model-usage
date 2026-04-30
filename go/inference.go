package main

import (
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
)

// Architecture constants (V3)
const (
	ImgSize      = 32
	Conv1Filters = 8
	Conv1Out     = ImgSize - 2 // 30
	Pool1Size    = Conv1Out / 2 // 15
	Conv2Filters = 16
	Conv2Out     = Pool1Size - 2 // 13
	Pool2Size    = Conv2Out / 2  // 6
	FlatDim      = Pool2Size * Pool2Size * Conv2Filters // 576
	HiddenDim    = 64
	OutputDim    = 2
)

type Model struct {
	Conv1W [Conv1Filters][3][3][3]float32
	Conv1B [Conv1Filters]float32
	Conv2W [Conv2Filters][3][3][Conv1Filters]float32
	Conv2B [Conv2Filters]float32
	Dense1W [FlatDim][HiddenDim]float32
	Dense1B [HiddenDim]float32
	Dense2W [HiddenDim][OutputDim]float32
	Dense2B [OutputDim]float32
}

func loadModel(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	// Read magic
	magic := make([]byte, 4)
	if _, err := f.Read(magic); err != nil {
		return nil, err
	}
	magicStr := string(magic)
	if magicStr != "AIMD" && magicStr != "AICK" {
		return nil, fmt.Errorf("invalid magic: %s", magicStr)
	}

	// Read header ints (big-endian)
	var version, imgSize, conv1F, conv2F, hidden int32
	binary.Read(f, binary.BigEndian, &version)
	binary.Read(f, binary.BigEndian, &imgSize)
	binary.Read(f, binary.BigEndian, &conv1F)
	binary.Read(f, binary.BigEndian, &conv2F)
	binary.Read(f, binary.BigEndian, &hidden)

	// Skip checkpoint extra fields
	if magicStr == "AICK" {
		var dummy float32
		binary.Read(f, binary.BigEndian, &dummy)
		binary.Read(f, binary.BigEndian, &dummy)
		binary.Read(f, binary.BigEndian, &dummy)
		binary.Read(f, binary.BigEndian, &dummy)
	}

	m := &Model{}

	// Conv1 weights
	for f0 := 0; f0 < Conv1Filters; f0++ {
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for c := 0; c < 3; c++ {
					binary.Read(f, binary.BigEndian, &m.Conv1W[f0][i][j][c])
				}
			}
		}
		binary.Read(f, binary.BigEndian, &m.Conv1B[f0])
	}

	// Conv2 weights
	for f0 := 0; f0 < Conv2Filters; f0++ {
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for c := 0; c < Conv1Filters; c++ {
					binary.Read(f, binary.BigEndian, &m.Conv2W[f0][i][j][c])
				}
			}
		}
		binary.Read(f, binary.BigEndian, &m.Conv2B[f0])
	}

	// Dense1 weights
	for i := 0; i < FlatDim; i++ {
		for h := 0; h < HiddenDim; h++ {
			binary.Read(f, binary.BigEndian, &m.Dense1W[i][h])
		}
	}
	for h := 0; h < HiddenDim; h++ {
		binary.Read(f, binary.BigEndian, &m.Dense1B[h])
	}

	// Dense2 weights
	for h := 0; h < HiddenDim; h++ {
		for o := 0; o < OutputDim; o++ {
			binary.Read(f, binary.BigEndian, &m.Dense2W[h][o])
		}
	}
	for o := 0; o < OutputDim; o++ {
		binary.Read(f, binary.BigEndian, &m.Dense2B[o])
	}

	return m, nil
}

func loadImage(path string) ([3][ImgSize][ImgSize]float32, error) {
	var img image.Image
	f, err := os.Open(path)
	if err != nil {
		return [3][ImgSize][ImgSize]float32{}, err
	}
	defer f.Close()

	ext := filepath.Ext(path)
	switch ext {
	case ".jpg", ".jpeg":
		img, err = jpeg.Decode(f)
	case ".png":
		img, err = png.Decode(f)
	default:
		img, _, err = image.Decode(f)
	}
	if err != nil {
		return [3][ImgSize][ImgSize]float32{}, err
	}

	// Resize to 32x32 using simple nearest-neighbor
	bounds := img.Bounds()
	var pixels [3][ImgSize][ImgSize]float32
	for y := 0; y < ImgSize; y++ {
		for x := 0; x < ImgSize; x++ {
			sx := bounds.Min.X + x*bounds.Dx()/ImgSize
			sy := bounds.Min.Y + y*bounds.Dy()/ImgSize
			c := color.NRGBAModel.Convert(img.At(sx, sy)).(color.NRGBA)
			pixels[0][y][x] = float32(c.R) / 255.0
			pixels[1][y][x] = float32(c.G) / 255.0
			pixels[2][y][x] = float32(c.B) / 255.0
		}
	}
	return pixels, nil
}

func conv2d(input [3][ImgSize][ImgSize]float32, weights interface{}, bias []float32, cIn, cOut int) [][]float32 {
	hIn := ImgSize
	wIn := ImgSize
	k := 3
	hOut := hIn - k + 1
	wOut := wIn - k + 1
	output := make([][]float32, cOut)
	for f := 0; f < cOut; f++ {
		output[f] = make([]float32, hOut*wOut)
	}

	// Type switch for different conv layers
	switch w := weights.(type) {
	case *[Conv1Filters][3][3][3]float32:
		for f := 0; f < cOut; f++ {
			for i := 0; i < hOut; i++ {
				for j := 0; j < wOut; j++ {
					sum := bias[f]
					for ki := 0; ki < k; ki++ {
						for kj := 0; kj < k; kj++ {
							for c := 0; c < cIn; c++ {
								sum += w[f][ki][kj][c] * input[c][i+ki][j+kj]
							}
						}
					}
					if sum > 0 {
						output[f][i*wOut+j] = sum
					}
				}
			}
		}
	}
	return output
}

func maxpool2x2(input [][]float32, h, w int) [][]float32 {
	c := len(input)
	hOut := h / 2
	wOut := w / 2
	output := make([][]float32, c)
	for f := 0; f < c; f++ {
		output[f] = make([]float32, hOut*wOut)
		for i := 0; i < hOut; i++ {
			for j := 0; j < wOut; j++ {
				v1 := input[f][(i*2)*w+j*2]
				v2 := input[f][(i*2)*w+j*2+1]
				v3 := input[f][(i*2+1)*w+j*2]
				v4 := input[f][(i*2+1)*w+j*2+1]
				output[f][i*wOut+j] = float32(math.Max(math.Max(float64(v1), float64(v2)), math.Max(float64(v3), float64(v4))))
			}
		}
	}
	return output
}

func softmax(x [OutputDim]float32) [OutputDim]float32 {
	var maxVal float32 = -1e10
	for _, v := range x {
		if v > maxVal {
			maxVal = v
		}
	}
	var exps [OutputDim]float32
	var sum float32
	for i, v := range x {
		exps[i] = float32(math.Exp(float64(v - maxVal)))
		sum += exps[i]
	}
	for i := range exps {
		exps[i] /= sum
	}
	return exps
}

func infer(m *Model, imagePath string) ([OutputDim]float32, error) {
	img, err := loadImage(imagePath)
	if err != nil {
		return [OutputDim]float32{}, err
	}

	// Conv1 + ReLU + Pool (output: [8][30][30] -> [8][15][15])
	conv1Out := conv2d(img, &m.Conv1W, m.Conv1B[:], 3, Conv1Filters)
	pool1Out := maxpool2x2(conv1Out, Conv1Out, Conv1Out)

	// Conv2 + ReLU + Pool (output: [16][13][13] -> [16][6][6])
	// Note: simplified - in production you'd handle the different input shape
	conv2Out := make([][]float32, Conv2Filters)
	for f := 0; f < Conv2Filters; f++ {
		hOut := Pool1Size - 2
		wOut := Pool1Size - 2
		conv2Out[f] = make([]float32, hOut*wOut)
		for i := 0; i < hOut; i++ {
			for j := 0; j < wOut; j++ {
				var sum float32 = m.Conv2B[f]
				for ki := 0; ki < 3; ki++ {
					for kj := 0; kj < 3; kj++ {
						for c := 0; c < Conv1Filters; c++ {
							sum += m.Conv2W[f][ki][kj][c] * pool1Out[c][(i+ki)*Pool1Size+j+kj]
						}
					}
				}
				if sum > 0 {
					conv2Out[f][i*wOut+j] = sum
				}
			}
		}
	}
	pool2Out := maxpool2x2(conv2Out, Conv2Out, Conv2Out)

	// Flatten
	var flat [FlatDim]float32
	idx := 0
	for f := 0; f < Conv2Filters; f++ {
		for i := 0; i < Pool2Size; i++ {
			for j := 0; j < Pool2Size; j++ {
				flat[idx] = pool2Out[f][i*Pool2Size+j]
				idx++
			}
		}
	}

	// Dense1 + ReLU
	var hidden [HiddenDim]float32
	for h := 0; h < HiddenDim; h++ {
		var sum float32 = m.Dense1B[h]
		for i := 0; i < FlatDim; i++ {
			sum += flat[i] * m.Dense1W[i][h]
		}
		if sum > 0 {
			hidden[h] = sum
		}
	}

	// Dense2 + Softmax
	var logits [OutputDim]float32
	for o := 0; o < OutputDim; o++ {
		var sum float32 = m.Dense2B[o]
		for h := 0; h < HiddenDim; h++ {
			sum += hidden[h] * m.Dense2W[h][o]
		}
		logits[o] = sum
	}

	return softmax(logits), nil
}

func main() {
	if len(os.Args) < 3 {
		fmt.Println("Usage: go run inference.go <model.bin> <image.jpg>")
		return
	}

	fmt.Printf("Loading model from %s...\n", os.Args[1])
	model, err := loadModel(os.Args[1])
	if err != nil {
		fmt.Printf("Error: %v\n", err)
		return
	}

	fmt.Printf("Running inference on %s...\n", os.Args[2])
	probs, err := infer(model, os.Args[2])
	if err != nil {
		fmt.Printf("Error: %v\n", err)
		return
	}

	predicted := 0
	if probs[1] > probs[0] {
		predicted = 1
	}
	label := "LIKE / SFW"
	if predicted == 1 {
		label = "NON-LIKE / NSFW"
	}

	fmt.Printf("\nResult: %s\n", label)
	fmt.Printf("Confidence: %.1f%%\n", probs[predicted]*100)
	fmt.Printf("LIKE/SFW: %.1f%%\n", probs[0]*100)
	fmt.Printf("NON-LIKE/NSFW: %.1f%%\n", probs[1]*100)
}
