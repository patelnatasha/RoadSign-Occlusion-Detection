# RoadSign Occlusion Detection — Multi-Task CNN

A PyTorch project that trains a convolutional neural network to perform two tasks at once:

1. **Traffic-sign classification** — predict one of the 43 GTSRB sign classes.
2. **Occlusion detection** — predict whether the sign image is partially covered.

The project uses the public German Traffic Sign Recognition Benchmark (GTSRB) dataset and generates synthetic occlusions (leaf-like shapes, mud splashes and graffiti-like strokes).

> **Safety note:** This is an educational prototype, not a validated autonomous-driving component. Synthetic occlusions do not fully represent real-world weather, lighting, camera, distance or obstruction conditions. Do not use it to make vehicle-control decisions.

## 1. Project structure

```text
RoadSign-Occlusion-Detection/
├── roadsign/
│   ├── __init__.py
│   ├── data.py             # GTSRB loader and synthetic occluders
│   ├── model.py            # CNN with two output heads
│   ├── metrics.py          # Precision, recall, F1 and accuracy
│   └── engine.py           # Training/evaluation loops
├── outputs/                # Checkpoints and metrics are saved here
├── train.py                # Train the model
├── evaluate.py             # Evaluate on GTSRB test split
├── predict.py              # Predict on a single image
├── requirements.txt
└── README.md
```

## 2. Requirements

- Python 3.10 or newer
- pip
- Internet connection for the first GTSRB dataset download
- Recommended: NVIDIA GPU; CPU training is supported but slower

## 3. Setup

Open a terminal in the project directory.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Train

```bash
python train.py
```

Optional settings:

```bash
python train.py --epochs 20 --batch-size 64 --learning-rate 0.001
```

The GTSRB data is downloaded automatically by torchvision into `data/` on the first run. The training split is divided into 80% training and 20% validation data. The official GTSRB test split is kept separate.

Training outputs:

- `outputs/best_model.pth` — best validation-loss checkpoint
- `outputs/training_history.json` — epoch-by-epoch metrics

## 5. Evaluate

After training finishes:

```bash
python evaluate.py
```

Test metrics are printed and saved to `outputs/test_metrics.json`.

### Metrics explained

- **Sign accuracy:** fraction of traffic signs assigned the correct class.
- **Occlusion precision:** among images predicted as occluded, the fraction that are actually occluded.
- **Occlusion recall:** among truly occluded images, the fraction detected by the model.
- **Occlusion F1:** harmonic mean of precision and recall.

For a safety-oriented alert, recall is especially important because false negatives are occluded signs that the model fails to flag. Precision also matters because excessive false alarms can make a system less useful.

## 6. Predict on your own image

Place a traffic-sign image in the project folder, then run:

```bash
python predict.py path/to/your_sign.jpg
```

Example:

```bash
python predict.py sample_sign.jpg
```

Optional occlusion decision threshold:

```bash
python predict.py sample_sign.jpg --threshold 0.4
```

The prediction script reports the predicted GTSRB class ID, class confidence and estimated occlusion probability. The class ID is the dataset's numeric class label; this starter project does not include human-readable class names.

## 7. Model architecture

```text
Input image (3 × 64 × 64)
        |
Convolution + BatchNorm + ReLU
        |
Convolution + BatchNorm + ReLU + MaxPool
        |
Convolution blocks (64 channels)
        |
Convolution block (128 channels)
        |
Adaptive Average Pooling
        |
Shared fully connected representation
        |
        +--------------------------+
        |                          |
Sign classification head      Occlusion head
43 class logits                1 binary logit
        |                          |
Cross Entropy loss             BCE With Logits loss
```

The combined training objective is:

`total_loss = classification_loss + occlusion_loss`

The classification head uses cross-entropy. The occlusion head uses binary cross-entropy with logits. AdamW weight decay, dropout and batch normalization are used as regularization techniques.

## 8. How synthetic occlusion works

The data loader randomly overlays one of three simple visual patterns:

- **Leaf:** green/brown leaf-like ellipses and veins.
- **Mud:** irregular brown patches represented by overlapping blobs.
- **Graffiti:** colored strokes across the sign.

Each generated image receives an occlusion label of `1`; an unmodified image receives `0`. Training uses a 65% occlusion probability. Validation and test use a deterministic 50% probability so the evaluation set contains both classes and is repeatable.

These are procedural approximations, not physically realistic rendering. A stronger research version could add real occlusion masks, alpha-blended textures, perspective-aware placement and a separate real-world occlusion test set.

## 9. GitHub

Initialize and push the project:

```bash
git init
git add .
git commit -m "Build road sign occlusion detection CNN"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/RoadSign-Occlusion-Detection.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.

## 10. Troubleshooting

**`ModuleNotFoundError: No module named 'torch'`**

Activate the virtual environment and run `pip install -r requirements.txt`.

**Dataset download fails**

Check your internet connection, retry the command, and ensure the `data/` directory is writable.

**Training is slow**

Reduce the batch size or number of epochs:

```bash
python train.py --epochs 5 --batch-size 16
```

**CUDA out-of-memory**

Use a smaller batch size, for example `--batch-size 16`, or run on CPU.

**Checkpoint not found**

Run `python train.py` successfully before running `evaluate.py` or `predict.py`.

## 11. Important limitations

- GTSRB is primarily a German traffic-sign dataset; performance may not transfer to other countries' signs.
- The model detects the synthetic occlusion patterns it has been trained on, not every possible obstruction.
- The occlusion output is a binary image-level flag; it does not locate the obstructed region.
- A single-image prediction does not establish calibrated confidence or operational safety.
- Results must be measured on independent real-world occluded images before drawing deployment conclusions.

## 12. Suggested future improvements

1. Add Grad-CAM or segmentation to localize the blocked sign region.
2. Use real road scenes and real occlusion annotations.
3. Add class-wise precision/recall and a confusion matrix.
4. Tune the occlusion threshold using a validation precision-recall curve.
5. Evaluate under night, rain, blur, glare and distance conditions.
