# Project 4: Image or Text Recognition (Basic) - Object Detection

This repository contains the visual data pipeline implementation for **DecodeLabs Internship Project 4: Object Detection** (Path 2).

The pipeline uses the **MobileNet-SSD** pre-trained model (leveraging Transfer Learning) with OpenCV's deep neural network (`cv2.dnn`) module. It includes a strict **80% Confidence Gate** to filter predictions and prevent false positives.

---

## Technical Architecture

1. **Ingestion & Pre-Processing**:
   - The input image is converted into a 4-dimensional blob using `cv2.dnn.blobFromImage`.
   - Normalization scale factor is set to `0.007843` (i.e. `1 / 127.5`).
   - Image spatial dimensions are resized to `300x300` pixels.
   - Mean subtraction is performed with `127.5` for each channel.

2. **Model Processing**:
   - The pre-processed blob is fed into the MobileNet-SSD network model.
   - Spatial coordinates and classification probabilities are generated.

3. **80% Confidence Filtering**:
   - Detections scoring less than `0.80` (80% confidence) are automatically discarded.

4. **Visual Translation**:
   - Bounding box coordinates are scaled back from normalized values (`0` to `1`) to the original image dimensions.
   - Rectangles and text labels containing class names and confidence levels are rendered onto the output image.

---

## Installation & Setup

Ensure you have [Poetry](https://python-poetry.org/) installed, then run:

```bash
# Install dependencies
poetry install
```

---

## Running the Object Detector

To run the detector on the default downloaded sample image:

```bash
poetry run python app/main.py
```

To run the detector on a custom image:

```bash
poetry run python app/main.py --image path/to/your/image.jpg
```

To change the confidence threshold:

```bash
poetry run python app/main.py --confidence 0.85
```

---

## Troubleshooting Git Push Issues

If your push to GitHub fails due to file limits:
1. Undo the commit containing the large PDF file: `git reset HEAD~1 --soft`
2. Add your remote back if needed: `git remote add origin https://github.com/DracoRaiden/Project-4_Decodelabs-Internship.git`
3. Push to origin: `git push -u origin main --force`
