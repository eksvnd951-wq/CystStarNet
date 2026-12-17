# CystStarNet

Code and saved results for counting and measuring white females and cysts of the clover cyst nematode
(*Heterodera trifolii*) in smartphone images taken through a stereo microscope. CystStarNet is a star-convex
instance segmentation model (object centre and 32 radial distances, with a boundary refinement network); it is
compared with the small and nano versions of YOLOv8-seg, YOLO11-seg and YOLO26-seg and with StarDist, trained with
the default settings of their libraries.

Accompanying manuscript (in preparation): *Refined small-object segmentation based on CystStarNet for digital
phenotyping of the cyst nematode Heterodera trifolii*.

## Contents

| Path | Content |
|---|---|
| `cyststar_v2/`, `cyststar_v3/`, `cyststar_v4/` | model, training, prediction and evaluation code (v4 imports v2 and v3) |
| `tests/`, `tests_v2/`, `tests_v4/` | unit tests (`python -m unittest discover -s tests_v4`, likewise `tests_v2`, `tests`) |
| `CCN_Final_Colab.ipynb` | training of CystStarNet on a Colab T4 GPU (with the earlier YOLO s runs) |
| `CCN_Defaults_Colab.ipynb` | training of the comparison models with the default settings of their libraries (`tools/ccn_baseline_runs.py --defaults`) |
| `CCN_Nano_Colab.ipynb`, `CCN_Baselines_Colab.ipynb`, `CCN_Seeds_Colab.ipynb` | earlier comparison runs with settings adapted to the dataset (YOLO n, StarDist), GPU timing, repeated seeds |
| `tools/` | statistics and figures of the manuscript; each script states its command and its output in its docstring |
| `results_v4/colab_ccn_star/`, `results_v4/colab_ccn_defaults/` | saved predictions of every model on the validation and test sets, training logs, environment |
| `results_v4/<analysis>/` | saved statistics (JSON) of each analysis; those of the manuscript tables are in `ccn_default_score/`, `ccn_default_extra/`, `ccn_default_morphometry/` and `speed_defaults/`; size, shape and color of the annotations in `ccn_class_morphology/`; recall by size third in `ccn_size_recall/` |

Photographs, annotations and model weights are not in this repository yet.

## Archived version

The version used in the manuscript (v1.0.0) is archived in Zenodo: https://doi.org/10.5281/zenodo.25219888 (all versions: https://doi.org/10.5281/zenodo.25219887).

## Installation

```
git clone https://github.com/eksvnd951-wq/CystStarNet.git
cd CystStarNet
```

Python 3.11. `pip install -r requirements.txt` (PyTorch: install the build for your CUDA version first).

## Counting a folder of images

```
python tools/ccn_count_images.py --images DIR --weights WEIGHTS --out OUT [--um-per-pixel S] [--overlay]
```

`counts.csv` has the number of cysts, white females and all objects per image; `objects.csv` has the class, score,
area and major and minor axes of every counted object. The count thresholds were selected on the validation set of the
study, for images taken at 20x and 2048 x 1536 pixels; other imaging conditions require new thresholds and a new
comparison with manual counts.

## Evaluation

COCO segmentation metrics (pycocotools): score floor 0.001, 300 detections per image, maxDets 100. Count thresholds
are chosen on the validation set for each model and then applied to the test set. Confidence intervals are image-level
bootstrap intervals (2,000 resamples).

## Third-party software

The YOLO models are trained with Ultralytics 8.4.208 (AGPL-3.0), StarDist with stardist 0.9.2 (BSD-3-Clause) on
TensorFlow (Apache-2.0). The CystStarNet backbone is loaded with timm (Apache-2.0). The code in this repository is released under the MIT License (see LICENSE).
