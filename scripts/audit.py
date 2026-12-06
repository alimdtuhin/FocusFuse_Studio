"""Validate official BSDS splits before publishing the manifest."""
import csv
import hashlib
from pathlib import Path
from focusfuse.data import read, scenes

rows = []
seen = set()
for split in ("train","val","test"):
    for path in scenes(split):
        image = read(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pixels = hashlib.sha256(image.tobytes()).hexdigest()
        if path.stem in seen or pixels in seen:
            raise ValueError(f"Duplicate scene: {path}")
        seen.update((path.stem,pixels))
        rows.append((path.stem,"BSDS500",split,str(path),digest,*image.shape[:2]))
with Path("data/manifest.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(("scene","dataset","split","path","sha256","height","width"))
    writer.writerows(rows)
