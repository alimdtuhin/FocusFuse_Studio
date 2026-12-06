import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from .data import scenes, pairs, read
from .inference import fuse, load
from .train import ssim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/test.csv"))
    args = parser.parse_args()
    model = load(args.checkpoint)
    with args.output.open("w") as file:
        rows = csv.writer(file)
        rows.writerow(["scene","method","width","height","psnr_db","ssim","inference_ms","swap_mae"])
        for i,path in enumerate(scenes("test")):
            t = read(path)
            a,b,_ = pairs(t,np.random.default_rng([42,i]))
            for method in ("Average","Local sharpness","FusionNet"):
                start = perf_counter()
                pred,_ = fuse(a,b,method,model)
                ms = (perf_counter()-start)*1000
                swapped,_ = fuse(b,a,method,model)
                mse = np.mean((pred-t)**2)
                rows.writerow([path.stem,method,t.shape[1],t.shape[0],-10*np.log10(mse) if mse else np.inf,
                               ssim(t,pred),ms,np.abs(pred-swapped).mean()])


if __name__ == "__main__":
    main()
