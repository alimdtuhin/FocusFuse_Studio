"""Train with deterministic per-epoch crops and full-resolution validation."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader, Dataset
from .device import device as select_device
from .data import read, pairs, scenes
from .inference import tensor
from .model import FusionNet


class Crops(Dataset):
    def __init__(self, paths, cfg, epoch):
        self.paths, self.cfg, self.epoch = paths, cfg, epoch

    def __len__(self):
        return len(self.paths)*self.cfg["samples"]

    def __getitem__(self, index):
        rng = np.random.default_rng([self.cfg["seed"], self.epoch, index])
        t = read(self.paths[index % len(self.paths)])
        n = self.cfg["crop"]
        y,x = [rng.integers(0, dim-n+1) for dim in t.shape[:2]]
        t = np.rot90(t[y:y+n,x:x+n], int(rng.integers(4)))
        a,b,_ = pairs(t,rng)
        if rng.random() < .5:
            a,b = b,a
        return tensor(a),tensor(b),tensor(t)


def ssim(target, output):
    return structural_similarity(target,output,channel_axis=2,data_range=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--loss",choices=["l1","gradient"],default="l1")
    p.add_argument("--output",type=Path,default=Path("runs"))
    p.add_argument("--resume",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--epochs",type=int)
    args = p.parse_args()
    cfg = yaml.safe_load(Path("configs/base.yaml").read_text())
    train, val = ([Path("assets/near.png")],[Path("assets/far.png")]) if args.smoke else (scenes("train"), scenes("val"))
    if args.smoke:
        cfg.update(samples=1,epochs=1)
    torch.manual_seed(cfg["seed"])
    device = select_device()
    net = FusionNet().to(device)
    opt = torch.optim.Adam(net.parameters(),lr=cfg["lr"])
    out = args.output / "smoke" if args.smoke else args.output
    out.mkdir(exist_ok=True,parents=True)
    cfg.update(loss=args.loss, smoke=args.smoke)
    begin,best,stale = 0,-1.,0
    if args.resume:
        state = torch.load(out/"last.pt",map_location="cpu",weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Resume configuration differs from checkpoint.")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        begin,best,stale = state["epoch"],state["best"],state["stale"]
    elif (out/"last.pt").exists():
        raise ValueError("Select a new output directory or use --resume.")
    for epoch in range(begin,args.epochs or cfg["epochs"]):
        if stale >= cfg["patience"]:
            break
        start = time.monotonic()
        net.train()
        loader = DataLoader(Crops(train,cfg,epoch),batch_size=cfg["batch"],shuffle=True)
        for a,b,t in loader:
            a,b,t = [v.to(device) for v in (a,b,t)]
            pred,_ = net(a,b)
            delta = pred-t
            loss = delta.abs().mean()
            if args.loss == "gradient":
                loss += .05*sum(delta.diff(dim=k).abs().mean() for k in (2,3))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),float("inf"),error_if_nonfinite=True)
            opt.step()
        scores = []
        net.eval()
        with torch.no_grad():
            for i,path in enumerate(val):
                target = read(path)
                a,b,_ = pairs(target,np.random.default_rng([cfg["seed"],i]))
                pred,_ = net(*(tensor(v)[None].to(device) for v in (a,b)))
                scores.append(ssim(target,pred[0].permute(1,2,0).cpu().numpy()))
        score = float(np.mean(scores))
        stale = 0 if score > best else stale+1
        if stale == 0:
            best = score
            torch.save({"model":net.state_dict(),"epoch":epoch+1},out/"best.pt")
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                        epoch=epoch+1,best=best,stale=stale,config=cfg),out/"last.tmp")
        (out/"last.tmp").replace(out/"last.pt")
        with (out/"history.csv").open("a") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["epoch","validation_ssim","seconds"])
            writer.writerow([epoch+1,score,time.monotonic()-start])
        print(f"Epoch {epoch+1}: validation SSIM {score:.5f}",flush=True)


if __name__ == "__main__":
    main()
