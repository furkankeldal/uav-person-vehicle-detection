# UAV Aerial Person & Vehicle Detection (YOLO26)

Small-object detection from UAV/drone imagery: a 2-class (person, vehicle) YOLO26 detector trained on a large-scale merged aerial dataset, with a tiled-inference pipeline for high-resolution video.

> **Status: baseline — actively being improved.** This is the first full training run on the merged dataset. Current work focuses on improving small-object (person) recall via higher-resolution training, tiling-aware training crops, and class-balanced sampling.

## Highlights

- **~109K aerial images** (86,034 train / 12,159 val / 10,668 test) merged from multiple public aerial datasets, unified into a single YOLO-format 2-class dataset
- **Tiled inference for video**: high-resolution frames are split into overlapping tiles, all tiles are predicted in a **single batched call** (2–3× faster than per-tile inference), then merged back with a custom cross-tile NMS
- Trained on **A100 GPU** with the 29.5 GB dataset extracted to local NVMe scratch for fast I/O
- End-to-end video processing: frame extraction → tiled detection → annotated H.264 output, with tiled vs. non-tiled comparison

## Results (test set, 10,668 images)

| Metric    | Overall |
|-----------|---------|
| mAP@50    | 0.710   |
| mAP@50-95 | 0.374   |

Per-class breakdown:

| Class   | Precision | Recall | mAP@50 | mAP@50-95 |
|---------|-----------|--------|--------|-----------|
| person  | 0.668     | 0.494  | 0.518  | 0.216     |
| vehicle | 0.888     | 0.849  | 0.901  | 0.532     |

**Known limitation:** person detection lags vehicle detection significantly. From typical UAV altitudes a person occupies only a handful of pixels, which is the hardest regime for single-shot detectors. The tiled-inference pipeline partially recovers this at video time by effectively increasing resolution per region; closing the gap at training time is the main goal of the next iteration.

## Pipeline

1. **Setup & GPU check** — Ultralytics install, CUDA/A100 verification
2. **Data staging** — 29.5 GB tar extracted from Drive to local NVMe scratch
3. **data.yaml validation** — dataset root auto-discovery and path fixing
4. **Training** — YOLO26 with tuned hyperparameters for small-object aerial detection
5. **Evaluation** — val/test metrics, per-class breakdown
6. **Video inference** — batched tiled prediction + custom NMS + annotated video export

## Usage

Open `notebooks/train_uav_2class.ipynb` in Google Colab (A100 recommended). Update the Drive paths at the top of the notebook to point to your dataset, then run the cells in order.

```
notebooks/
└── train_uav_2class.ipynb   # full training + tiled video inference pipeline
```

## Datasets & Licensing

This project merges several public aerial datasets. **No dataset images or labels are redistributed in this repository** — only training code. Each source dataset remains under its own license; most are restricted to academic / non-commercial research use, so any use of models trained on them should respect those terms.

Source datasets used in the merge:

- [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) — academic use only
- [Okutama-Action](http://okutama-action.org/) — research use
- [DIOR](https://gcheng-nwpu.github.io/) — research use
- [TinyPerson](https://github.com/ucas-vg/PointTinyBenchmark) — research use
- [xView](https://xviewdataset.org/) — CC BY-NC-SA 4.0
- [CARPK](https://lafi.github.io/LPN/) — research use

All credit for the data goes to the original dataset authors; please cite their papers if you build on this work.

## Tech Stack

Python · PyTorch · Ultralytics YOLO26 · OpenCV · ffmpeg · Google Colab (A100)
