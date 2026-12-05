# LensProbe | Estimating a lens's MTF field from one photograph

> **Development disclosure.** I published this repository after the experiments, without uploading code and results to GitHub as the work progressed. I used AI-assisted programming and was responsible for manual code verification, dataset and workflow corrections, result analysis, and checking the optical model and its assumptions.

LensProbe estimates a spatially varying modulation transfer function (MTF) from one image of a lens held out during training. The goal is to measure how the lens transfers contrast at different spatial frequencies and field positions, with errors reported in physical image units. A polar-tagged set of image patches provides the observations. Log ratios between color-channel spectra provide a cue under the shared-scene approximation, and a low-rank basis fitted to training lenses makes the field estimation manageable. A dataset audit uncovered a lens-to-render pairing error before the final evaluation, so the loader checks correspondence and the evaluation splits by lens identity.

This was undergraduate research in Prof. Kai-Wei Wang’s group at Zhejiang University. My work covered the dataset audit, the field estimator, the evaluation and calibration protocol, and the comparison with the ridge baseline.

## Results

The final controlled split used **2,691 training lenses** and **300 held-out test lenses**, with **4,800 simulated test images**. The final model reached **0.0151 cycles/pixel MTF50 MAE**, **49.6% below a validation-tuned ridge baseline**. A paired bootstrap over lenses estimated a **45.1–53.7%** reduction interval, and the model improved on 290 of 300 lenses. In a 300-lens gallery it achieved **52.5% top-1** and **82.3% top-5** retrieval. The intervals after post-hoc calibration reached 0.67 held-out coverage at the nominal one-standard-deviation level, while their ranking of individual errors remained weak. Transfer to real cameras remains untested.

![MTF50 error by field position and paired comparison with ridge](report/figures/v3_error_vs_field.png)

[Final test metrics](results/final-test-summary.csv)

## Run and inspect

The synthetic fixture needs neither downloaded lens data nor a trained checkpoint:

```bash
python -m pip install -e ".[dev]"
python -m lensprobe.cli synth --root data/synthetic
python -m lensprobe.cli selftest --root data/synthetic
python -m pytest
```

The final experiment uses `configs/blindcac_v3.yaml` and the train/evaluate notebooks. Build the data subset with `scripts/build_subset.py` using the [NTIRE BlindCAC release](https://huggingface.co/datasets/Strange97/OmniLens2), then set the dataset root in the configuration or notebook. The data audit, evaluation protocol and uncertainty results are in the [technical report](report/LensProbe_Report.tex). The [BlindCAC reference implementation](https://github.com/zju-jiangqi/BlindCAC) supplies the descriptor format and polar-coordinate mapping reference.
