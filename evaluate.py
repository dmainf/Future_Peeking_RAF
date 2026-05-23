import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

"""
Cross-RAG Zero-Shot Evaluation Script

Usage (evaluate a trained checkpoint on ETTh1):
  python3 evaluate.py --checkpoint ./checkpoints/crossrag_final.pth

Usage (evaluate on a different dataset):
  python3 evaluate.py --checkpoint ./checkpoints/crossrag_final.pth \\
                      --data-path ./datasets/ETT-small/ETTh2.csv

Usage (zero-shot: knowledge base from a different dataset than target):
  python3 evaluate.py --checkpoint ./checkpoints/crossrag_final.pth \\
                      --kb-path ./datasets/ETT-small/ETTh1.csv \\
                      --data-path ./datasets/ETT-small/ETTh2.csv
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cross_rag.dataset import ForecastDataset
from cross_rag.model import CrossRAG
from cross_rag.retrieval import FAISSRetriever


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    p.add_argument("--data-path", default="",
                   help="Target dataset (default: same as training)")
    p.add_argument("--kb-path", default="",
                   help="Knowledge base dataset (default: same as --data-path / training data)")
    p.add_argument("--target-col", default="", help="Override target column")
    p.add_argument("--seq-len", default=0, type=int, help="Override seq_len from checkpoint")
    p.add_argument("--pred-len", default=0, type=int, help="Override pred_len from checkpoint")
    p.add_argument("--k", default=0, type=int, help="Override k from checkpoint")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    return p.parse_args()


def main():
    args = parse_args()

    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = ckpt["args"]

    data_path = args.data_path or train_args["data_path"]
    kb_path = args.kb_path or data_path
    target_col = args.target_col or train_args["target_col"]
    seq_len = args.seq_len or train_args["seq_len"]
    pred_len = args.pred_len or train_args["pred_len"]
    k = args.k or train_args["k"]

    print(f"Target dataset : {data_path}")
    print(f"Knowledge base : {kb_path}")
    print(f"T={seq_len}  L={pred_len}  k={k}")

    kb_ds = ForecastDataset(kb_path, target_col, seq_len, pred_len, 1, "train")
    eval_ds = ForecastDataset(data_path, target_col, seq_len, pred_len, 1, args.split)
    print(f"KB: {len(kb_ds)}  Eval ({args.split}): {len(eval_ds)}")

    loader = DataLoader(kb_ds, batch_size=512, shuffle=False, num_workers=0)
    xs, ys = [], []
    for x, y, _ in loader:
        xs.append(x.numpy())
        ys.append(y.numpy())
    all_x = np.concatenate(xs, axis=0)
    all_y = np.concatenate(ys, axis=0)
    retriever = FAISSRetriever(all_x)

    backbone_type = train_args.get("backbone", "chronos")
    print(f"Loading backbone: {backbone_type} ...")
    if backbone_type == "chronos":
        from cross_rag.backbone import ChronosBoltBackbone
        backbone = ChronosBoltBackbone(train_args["chronos_model"])
    else:
        from cross_rag.backbone import SimpleTransformerBackbone
        backbone = SimpleTransformerBackbone(
            seq_len=seq_len, patch_size=train_args["patch_size"],
            d_model=train_args["d_model"], nhead=train_args["nhead"],
            num_layers=train_args["backbone_layers"],
        )

    model = CrossRAG(
        backbone=backbone,
        seq_len=seq_len,
        pred_len=pred_len,
        nhead=train_args["nhead"],
        dropout=train_args["dropout"],
        lam=train_args["lam"],
    ).to(device)

    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    eval_loader = DataLoader(eval_ds, batch_size=256, shuffle=False, num_workers=0)
    mse_acc, mae_acc, n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y, _ in eval_loader:
            I = retriever.retrieve(x.numpy(), k=k)
            R_x = torch.tensor(all_x[I], dtype=torch.float32).to(device)
            R_y = torch.tensor(all_y[I], dtype=torch.float32).to(device)
            y_hat = model(x.to(device), R_x, R_y)
            y = y.to(device)
            mse_acc += F.mse_loss(y_hat, y, reduction="sum").item()
            mae_acc += (y_hat - y).abs().sum().item()
            n += y.numel()

    mse = mse_acc / n
    mae = mae_acc / n
    print(f"\nResults on {args.split} split:")
    print(f"  MSE = {mse:.4f}")
    print(f"  MAE = {mae:.4f}")


if __name__ == "__main__":
    main()
