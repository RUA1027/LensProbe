# LensProbe | Estimating a lens's MTF field from one photograph

> **Development disclosure.** I published this repository after the experiments, without uploading code and results to GitHub as the work progressed. I used AI-assisted programming and was responsible for manual code verification, dataset and workflow corrections, result analysis, and checking the optical model and its assumptions.

LensProbe takes a single photograph and estimates how the lens transfers image contrast from the center of the frame to the corners. Its output is a field of modulation transfer functions (MTFs). One reading from that field is MTF50, the spatial frequency at which contrast falls to half its low-frequency value, expressed in cycles per pixel. I evaluated the estimator on rendered photographs, where the lens that formed each image and its optical descriptors are known.

I worked on the project in Prof. Kai-Wei Wang's Intelligent Imaging and Perception Group at Zhejiang University. I defined the estimation task, audited the image-to-lens pairing, built the estimator and evaluated it against a linear baseline. Across 300 lenses held out of training, the model's mean absolute MTF50 error was 0.0151 cycles/pixel. The errors were largest near the corners.

![Estimated and true optical profiles for held-out rendered image 0001-2996](report/figures/v3_single_image_report.png)

For this image, the estimated center and corner MTF50 values were 0.0796 and 0.0719 cycles/pixel. The reference values were 0.0763 and 0.0804. The estimated curve gets the scale close, but misses which of those two positions is sharper. The dashed references are available because the image was rendered through a known lens.

## What can one image tell us about its lens?

A smooth patch can come from either a smooth subject or a blurred lens. LensProbe samples 48 patches of 128 × 128 pixels across the frame and keeps each patch's radius and azimuth. Under a shared-scene approximation, subtracting the green-channel log spectrum from the red or blue cancels their common scene spectrum and retains a relative transfer cue. The estimator combines these ratios with local image features. A four-layer transformer pools the patch evidence using eight field queries. [Spectral features](lensprobe/features.py) · [Estimator](lensprobe/models.py)

![From polar-tagged image patches to the lens descriptor, uncertainty estimates and retrieval embedding](report/figures/estimator-diagram.png)

The full descriptor has 64 radial positions, 48 azimuths and 67 values per position. A two-stage PCA basis fitted only on training lenses reduces those 205,824 values to 96 coefficients. Passing a held-out *true* table through the same basis measures the error introduced by compression alone. That gives a lower bound on the error a basis-constrained image estimator can achieve. [Basis implementation](lensprobe/basis.py)

## Getting the image-to-lens pairing right

The first subset paired some renders with the wrong lenses. One filename prefix appeared under 48 lens identities. The loader now takes the identity from the render's label file, and train, validation and test sets are separated by lens. A second check caught the descriptor's two-sided spatial-frequency axis. Folding it before extracting MTF50 puts the frequency origin in the right place. The archive reader was also checked against 60 byte-identical reference members. [Dataset loader](lensprobe/lenslib.py) · [Archive reader](lensprobe/spanzip.py)

![Frequency-axis symmetry, center-to-corner sharpness, azimuthal orders and PCA spectrum in the 500-lens audit](report/figures/audit_lenslib_stats.png)

The audit also changed which defects the model could be tested for. The released tables repeat after a 180° rotation, so an odd-order angular asymmetry vanishes in the labels. In a separate experiment on 32 test images, planted fourth-order defects gave detection AUCs of 0.50 to 0.59. The estimated asymmetry barely changed as the planted defect grew. [Defect experiment](report/figures/v3_defect_order4.png)

## Results on unseen lenses

The split contained 2,691 training, 150 validation and 300 test lenses. The test set contributed 16 renders per lens, or 4,800 images. The ridge baseline was fitted on 20,000 training images with its penalty selected on validation lenses. The profile correlation measures whether the estimator orders positions correctly from center to corner. [Final metrics](results/final-test-summary.csv) · [Evaluation protocol](report/LensProbe_Report.tex)

| Estimate | MTF50 MAE, cycles/px | Center MAE | Corner MAE | Field-profile correlation |
| --- | ---: | ---: | ---: | ---: |
| True descriptor projected through the basis | 0.00246 | 0.00165 | 0.00242 | 0.977 |
| Training-set mean | 0.07419 | 0.08495 | 0.06735 | 0.364 |
| Validation-tuned ridge | 0.02996 | 0.03210 | 0.03824 | 0.669 |
| LensProbe | 0.01509 | 0.01363 | 0.02444 | 0.822 |

LensProbe reduced pooled MTF50 error by 49.6% relative to ridge and improved on 290 of the 300 lenses. Resampling paired results **by lens** gave a roughly 90% interval of 45.1% to 53.7% for that reduction. In a separate identification test, the correct lens ranked first for 52.5% of queries and among the top five for 82.3% in a 300-lens gallery. [Paired bootstrap comparison](report/figures/v3_bootstrap_vs_ridge.png)

![MTF50 error by field position for LensProbe and the baselines](report/figures/v3_error_vs_field.png)

The corner error was 1.79 times the center error. The uncertainty bands show the same weakness. Scaling the predicted standard deviations on validation lenses raised nominal one-sigma coverage on test lenses from 61.3% to 67.0%. Coverage was 74.1% in the inner field third and 60.4% in the outer third. The rank correlation between uncertainty and individual error was only 0.238. Real-camera effects such as demosaicing and sharpening remain untested. [Calibration implementation](lensprobe/calibration.py)

![Held-out interval coverage before and after calibration and across the three field regions](report/figures/v3_calibration.png)

## Run and inspect

The synthetic fixture exercises the loader and estimator interfaces without a pretrained checkpoint or the full lens library.

```bash
python -m pip install -e ".[dev]"
python -m lensprobe.cli synth --root data/synthetic
python -m lensprobe.cli selftest --root data/synthetic
python -m pytest
```

For the reported experiment, use the [v3 configuration](configs/blindcac_v3.yaml) and the [subset builder](scripts/build_subset.py) with the [BlindCAC dataset](https://huggingface.co/datasets/Strange97/OmniLens2). The [training](notebooks/01_train_colab.ipynb) and [evaluation](notebooks/02_test_colab.ipynb) notebooks use that subset and its manifest. The descriptor convention and polar coordinates follow the [BlindCAC reference implementation](https://github.com/zju-jiangqi/BlindCAC).
