"""Train a motion encoder and encode fixed-length pairs of 3D joint sequences."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .moae import MotionAutoencoder, reconstruction_loss


def motions(x):
    if x.ndim == 4 and x.shape[-2:] == (44, 3):
        x = x.reshape(*x.shape[:2], 132)
    if (x.ndim != 3 or x.shape[-1] != 132 or not len(x) or not 1 <= x.shape[1] <= 256
            or x.dtype.kind not in "fiu" or not np.isfinite(x).all()):
        raise ValueError("Expected finite [N, T, 44, 3] or [N, T, 132] with 1 <= T <= 256")
    x = torch.as_tensor(x, dtype=torch.float32)
    return x - x[:, :, :3].repeat(1, 1, 44)


def fit(model, x, args):
    loader = DataLoader(x, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for epoch in range(args.epochs):
        total = 0.
        for batch in loader:
            batch = batch.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(batch)
            loss = reconstruction_loss(recon, batch)["total"]
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"Epoch {epoch + 1}   loss {total / len(x):.6f}")
    torch.save(model.state_dict(), args.output)


@torch.inference_mode()
def encode(model, x, args):
    model.eval()
    return torch.cat([model.encode(b.to(args.device)).cpu()
                      for b in x.split(args.batch_size)]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "encode"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    if args.output.exists():
        parser.error("Output already exists")
    torch.manual_seed(args.seed)
    model = MotionAutoencoder(132).to(args.device)
    if args.mode == "train":
        if args.weights:
            parser.error("--weights is only used for encoding")
        fit(model, motions(np.load(args.input, allow_pickle=False)), args)
    else:
        if not args.weights:
            parser.error("Encoding requires --weights")
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        with np.load(args.input, allow_pickle=False) as data:
            x, y = motions(data["generated"]), motions(data["recorded"])
            if len(x) != len(y):
                parser.error("Clip counts must match")
            extra = {k: data[k] for k in ("same_pairs", "different_pairs", "permutation") if k in data}
        with args.output.open("xb") as f:
            np.savez(f, generated=encode(model, x, args), recorded=encode(model, y, args), **extra)


if __name__ == "__main__":
    main()
