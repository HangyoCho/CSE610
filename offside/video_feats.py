"""Per-frame appearance features of the ball-centred crops (offside.ball_crops) from a frozen ImageNet ResNet18.

  python -m offside.video_feats <crops_dir> <out_dir>
Each crop (96x96, around the detected ball) -> ResNet18 up to global average pooling -> 512-d, stored as float16
<out_dir>/<clip>.npy of shape (T, 512). The kick TCN can then read them next to the track features (offside.tcn --video).
"""
import glob
import os
import sys

import numpy as np
import torch
import torchvision


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    files = sorted(glob.glob(os.path.join(src, "*.npz")))
    for i, f in enumerate(files):
        name = os.path.basename(f)[:-4]
        dst = os.path.join(out, name + ".npy")
        if os.path.exists(dst):
            continue
        crops = np.load(f)["crops"]                                   # (T, 96, 96, 3) BGR uint8
        feats = []
        with torch.no_grad():
            for s in range(0, len(crops), 256):
                x = torch.from_numpy(crops[s:s + 256][..., ::-1].copy()).to(dev).permute(0, 3, 1, 2).float() / 255.0
                feats.append(net((x - mean) / std).cpu().numpy().astype(np.float16))
        np.save(dst, np.concatenate(feats))
        print(f"{i + 1}/{len(files)} {name[-9:]}", flush=True)


if __name__ == "__main__":
    main()
