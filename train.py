import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

"""
Cross-RAG Training Script
Paper: Cross-RAG: Zero-Shot Retrieval-Augmented Time Series Forecasting via Cross-Attention

Usage (default / ETTh1 with Chronos-Bolt backbone):
  python3 train.py

Usage (simple backbone, lightweight):
  python3 train.py --backbone simple

Usage (different dataset):
  python3 train.py --data-path ./datasets/ETT-small/ETTh2.csv
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cross_rag.dataset import ForecastDataset
from cross_rag.retrieval import FAISSRetriever
from cross_rag.model import CrossRAG


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", default="./datasets/ETT-small/ETTh1.csv")
    p.add_argument("--target-col", default="OT")
    p.add_argument("--seq-len", default=512, type=int)
    p.add_argument("--pred-len", default=64, type=int)
    p.add_argument("--stride", default=1, type=int)

    p.add_argument("--backbone", default="chronos", choices=["chronos", "simple"])
    p.add_argument("--chronos-model", default="amazon/chronos-bolt-base",
                   help="Chronos-Bolt variant (tiny/mini/small/base)")
    p.add_argument("--d-model", default=256, type=int, help="d_model for simple backbone")
    p.add_argument("--patch-size", default=16, type=int, help="patch size for simple backbone")
    p.add_argument("--backbone-layers", default=3, type=int)

    p.add_argument("--k", default=15, type=int, help="number of retrieved samples")
    p.add_argument("--lam", default=0.7, type=float)
    p.add_argument("--nhead", default=8, type=int)
    p.add_argument("--dropout", default=0.2, type=float)

    p.add_argument("--lr", default=3e-4, type=float)
    p.add_argument("--weight-decay", default=0.01, type=float)
    p.add_argument("--batch-size", default=256, type=int)
    p.add_argument("--steps", default=10000, type=int)
    p.add_argument("--eval-freq", default=500, type=int)
    p.add_argument("--save-freq", default=2000, type=int)
    p.add_argument("--workers", default=2, type=int)

    p.add_argument("--output-dir", default="./checkpoints")
    p.add_argument("--resume", default="")
    return p.parse_args()


def build_knowledge_base(dataset: ForecastDataset):
    """Extract all (x, y) arrays from a dataset as numpy arrays."""
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
    xs, ys = [], []
    for x, y, _ in loader:
        xs.append(x.numpy())
        ys.append(y.numpy())
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def evaluate(model, dataset, all_x, all_y, retriever, k, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    mse_acc, mae_acc, n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y, _ in loader:
            I = retriever.retrieve(x.numpy(), k=k)
            R_x = torch.tensor(all_x[I], dtype=torch.float32).to(device)
            R_y = torch.tensor(all_y[I], dtype=torch.float32).to(device)
            y_hat = model(x.to(device), R_x, R_y)
            y = y.to(device)
            mse_acc += F.mse_loss(y_hat, y, reduction="sum").item()
            mae_acc += (y_hat - y).abs().sum().item()
            n += y.numel()
    model.train()
    return mse_acc / n, mae_acc / n


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")

    train_ds = ForecastDataset(
        args.data_path, args.target_col, args.seq_len, args.pred_len, args.stride, "train"
    )
    val_ds = ForecastDataset(
        args.data_path, args.target_col, args.seq_len, args.pred_len, args.stride, "val"
    )
    test_ds = ForecastDataset(
        args.data_path, args.target_col, args.seq_len, args.pred_len, args.stride, "test"
    )
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")

    print("Building knowledge base...")
    all_x, all_y = build_knowledge_base(train_ds)
    retriever = FAISSRetriever(all_x)
    print(f"Knowledge base: {all_x.shape}")

    print(f"Loading backbone: {args.backbone} ...")
    if args.backbone == "chronos":
        from cross_rag.backbone import ChronosBoltBackbone
        backbone = ChronosBoltBackbone(args.chronos_model)
    else:
        from cross_rag.backbone import SimpleTransformerBackbone
        backbone = SimpleTransformerBackbone(
            seq_len=args.seq_len, patch_size=args.patch_size,
            d_model=args.d_model, nhead=args.nhead, num_layers=args.backbone_layers,
        )

    model = CrossRAG(
        backbone=backbone,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        nhead=args.nhead,
        dropout=args.dropout,
        lam=args.lam,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    trained = sum(p.numel() for p in trainable)
    print(f"Params: {total:,} total, {trained:,} trainable ({100*trained/total:.1f}%)")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        print(f"Resumed from step {step}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, drop_last=True,
    )

    model.train()
    t0 = time.time()
    data_iter = iter(train_loader)

    print(f"Training for {args.steps} steps ...")
    while step < args.steps:
        try:
            x, y, idx = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, y, idx = next(data_iter)

        I = retriever.retrieve(
            x.numpy(), k=args.k, exclude_self=True, self_indices=idx.numpy()
        )
        R_x = torch.tensor(all_x[I], dtype=torch.float32).to(device)
        R_y = torch.tensor(all_y[I], dtype=torch.float32).to(device)

        y_hat = model(x.to(device), R_x, R_y)
        loss = F.mse_loss(y_hat, y.to(device))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        step += 1

        if step % 50 == 0:
            print(f"[{step}/{args.steps}] loss={loss.item():.4f}  elapsed={time.time()-t0:.0f}s")

        if step % args.eval_freq == 0:
            val_mse, val_mae = evaluate(model, val_ds, all_x, all_y, retriever, args.k, device)
            print(f"  → Val  MSE={val_mse:.4f}  MAE={val_mae:.4f}")

        if step % args.save_freq == 0:
            path = os.path.join(args.output_dir, f"crossrag_step{step:06d}.pth")
            torch.save(
                {"step": step, "state_dict": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "args": vars(args)},
                path,
            )
            print(f"  → Saved {path}")

    test_mse, test_mae = evaluate(model, test_ds, all_x, all_y, retriever, args.k, device)
    print(f"\nTest MSE={test_mse:.4f}  MAE={test_mae:.4f}")

    final_path = os.path.join(args.output_dir, "crossrag_final.pth")
    torch.save(
        {"step": step, "state_dict": model.state_dict(),
         "optimizer": optimizer.state_dict(), "args": vars(args)},
        final_path,
    )
    print(f"Saved final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
