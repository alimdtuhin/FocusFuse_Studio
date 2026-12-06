import numpy as np
import pytest
import torch
from focusfuse.data import pairs
from focusfuse.model import FusionNet
from focusfuse.inference import fuse, load


def test_complementary_pair_and_reload(tmp_path):
    target = np.random.default_rng(5).random((35,51,3),dtype=np.float32)
    a,b,mask = pairs(target,np.random.default_rng(9))
    assert np.allclose(a[mask[...,0]==1], target[mask[...,0]==1])
    model = FusionNet().eval()
    path = tmp_path/"weights.pt"
    torch.save({"model":model.state_dict()},path)
    out,_ = fuse(a,b,"FusionNet",load(path))
    assert out.shape == target.shape
    np.testing.assert_allclose(out,fuse(a,b,"FusionNet",model.to(next(load(path).parameters()).device))[0],atol=1e-6)
    for method in ("Average","Local sharpness"):
        np.testing.assert_allclose(fuse(a,b,method)[0],fuse(b,a,method)[0],atol=1e-6)
    with pytest.raises(ValueError):
        fuse(a,b[:-1],"Average")
