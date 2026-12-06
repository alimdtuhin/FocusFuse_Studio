# FocusFuse Studio

A multi-focus image fusion lab for combining two aligned photographs into one full-resolution RGB image. Compare pixel averaging, local sharpness selection and a learned three-scale U-Net. Inspect matching detail crops, inspect the focus map and export the result as a PNG.

![Original alpine calibration scene with the foreground in focus](assets/near.png)

## Learn the workflow

Start with [the project walkthrough](notebooks/00_project_walkthrough.ipynb) to run preprocessing, visual EDA, synthesis, a CNN training step and evaluation on the bundled example.

## Run the studio

From a fresh checkout with Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
streamlit run app.py
```

Choose **Alpine study** and click **Fuse images**. Move the detail window between the foreground pine branches and the distant ridges. For personal photographs, use matched dimensions and a fixed viewpoint. Motion or misalignment can produce doubled edges.

## Train and compare

PyTorch selects CUDA first, then Apple MPS, then CPU. Install a PyTorch build compatible with your accelerator. Set `FOCUSFUSE_DEVICE=cuda` or `mps` to require that backend. The two classical methods use SciPy.

```bash
python -m pytest -q
python -m focusfuse.train --smoke
# After acquiring and auditing BSDS500 (see data/README.md):
python -m focusfuse.train --output runs --epochs 1
python -m focusfuse.train --output runs --resume
python -m focusfuse.train --loss gradient --output runs/gradient
python -m focusfuse.evaluate --checkpoint runs/best.pt --output results/l1.csv
python -m focusfuse.evaluate --checkpoint runs/gradient/best.pt --output results/gradient.csv
```

The smoke run uses the bundled illustration and writes to runs/smoke. For the research experiment, each scene supplies eight complementary 128-pixel crops per epoch. The network predicts a per-pixel mixing weight. Training selects weights by full-resolution validation SSIM and stops after five unimproved epochs. The studio discovers runs/best.pt automatically.

Evaluation writes per-scene RGB SSIM, PSNR (positive infinity for an exact match), latency and mean absolute change on input reversal. Synthetic blur approximates defocus. Camera optics, occlusion boundaries and registration errors require independent visual review.

## Repository guide

| Path | Contents |
|---|---|
| src/focusfuse | Synthesis, network, classical methods, training, inference and evaluation |
| configs | Experiment defaults |
| notebooks | Project walkthrough and dataset audit |
| scripts | Dataset audit and original example generator |
| assets | Redistributable project-generated demonstration pair |
| tests | Fusion and checkpoint regression checks |
| results | Experiment status and reporting notes |

Full BSDS500 training and real-camera assessment are pending dataset acquisition. The smoke check establishes pipeline operation only.
