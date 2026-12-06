# Research data

From the repository root, run:

```bash
git clone --depth 1 https://github.com/BIDS/BSDS500 data/raw/bsds500
git clone --depth 1 https://github.com/mnnejati/LytroDataset data/raw/lytro
python scripts/audit.py
```

The audit requires all 200 train, 100 validation and 200 test JPGs and records dimensions and file hashes after checking scene IDs and decoded pixel hashes for duplication. Record the checkout revisions with `git -C data/raw/bsds500 rev-parse HEAD` and the equivalent Lytro command. Consult each upstream repository for attribution and usage terms. Raw research photographs are excluded from Git. Follow the Lytro authors’ archive instructions and use their 20 two-image scenes for qualitative review.

Acquisition timed out during development. A verified manifest and real-camera review are pending.
