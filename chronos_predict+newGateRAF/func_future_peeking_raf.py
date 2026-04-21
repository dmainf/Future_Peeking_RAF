import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback
import os
from tqdm import tqdm
import warnings
import logging

import faiss
faiss.omp_set_num_threads(1)
from model_future_peeking_raf import ChronosBoltFiDModel

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
plt.rcParams['font.family'] = ['Hiragino Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

def _embed_contexts(model, raw_windows, batch_size=128):
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    all_embs = []
    for i in range(0, len(raw_windows), batch_size):
        batch = np.stack(raw_windows[i:i+batch_size]).astype('float32')
        ctx = torch.tensor(batch, dtype=dtype).to(device)
        mask = torch.ones(ctx.shape, dtype=torch.bool, device=device)
        with torch.no_grad():
            local_hidden, _, _, attention_mask = model.encode(context=ctx, mask=mask)
            attn_exp = attention_mask.unsqueeze(-1).to(local_hidden.dtype)
            emb = (local_hidden * attn_exp).sum(dim=1) / (attn_exp.sum(dim=1) + 1e-9)
        all_embs.append(emb.float().cpu().numpy())
    return np.concatenate(all_embs, axis=0).astype('float32')


CONFIG = {
    "model_name": "amazon/chronos-bolt-base",
    "prediction_length": 64,
    "context_length": 128,
    "retrieval_length": 128,
    "batch_size": 16,
    "output_dir": "Future_Peeking_RAF",
    "lora_output_dir": "Future_Peeking_RAF_checkpoints",
    "learning_rate": 1e-4,
    "num_steps": 10000,
    "patience": 3,
    "top_k": 3,
    "index_step": 5,
    "eval_steps": 500,
    "logging_steps": 100,
    "split_ratio": 0.9,
}



def extract_decile_books(df):
    total_sales = df.groupby('書名')['POS販売冊数'].sum().sort_values()
    labels = [f"{i*5}%" for i in range(1, 21)]
    categories = pd.qcut(total_sales, 20, labels=labels, duplicates='drop')
    deciles = {}
    for label, group in total_sales.groupby(categories, observed=True):
        book = group.index[len(group) // 2]
        deciles[book] = {
            "label": str(label),
            "file_prefix": str(label),
            "total_sales": group[book]
        }
    return deciles


class TimeSeriesRetriever:
    def __init__(self, context_length, retrieval_length, prediction_length):
        self.context_length = context_length
        self.retrieval_length = retrieval_length
        self.prediction_length = prediction_length
        self.index = None
        self.future_end_timestamps = None
        self.vectors_store = None
        self.futures_store = None
        self.model = None

    def build_index(self, df, model, step=30):
        self.model = model
        print(f"=== Building Embedding Index (len={self.retrieval_length}, step={step}) ===")
        total_needed = self.retrieval_length + self.prediction_length
        future_end_timestamps_list = []
        vectors_list = []
        futures_list = []
        for _, group in tqdm(df.groupby('書名', observed=True)):
            series = group.sort_values('日付')['POS販売冊数'].values.astype(np.float32)
            dates = group['日付'].values
            if len(series) < total_needed:
                continue
            n_valid = len(series) - total_needed + 1
            ctx_windows = np.lib.stride_tricks.sliding_window_view(series, self.retrieval_length)[:n_valid][::step]
            fut_windows = np.lib.stride_tricks.sliding_window_view(series[self.retrieval_length:], self.prediction_length)[:n_valid][::step]
            future_end_dates = dates[self.retrieval_length + self.prediction_length - 1: self.retrieval_length + self.prediction_length - 1 + n_valid][::step]
            vectors_list.append(ctx_windows)
            futures_list.append(fut_windows)
            future_end_timestamps_list.extend(future_end_dates)
        if not vectors_list:
            print("No vectors created.")
            return
        self.vectors_store = np.concatenate(vectors_list).astype('float32')
        self.futures_store = np.concatenate(futures_list).astype('float32')
        self.future_end_timestamps = pd.to_datetime(future_end_timestamps_list).values

        embeddings = _embed_contexts(model, self.vectors_store.astype('float32'))

        emb_dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(emb_dim)
        self.index.add(embeddings)
        print(f"Index built: {self.index.ntotal} vectors of dim {emb_dim}.")

    def search_batch(self, query_batch, query_dates, k=1):
        N = len(query_batch)
        query_embeddings = _embed_contexts(self.model, query_batch)

        search_k = min(k * 5 + 10, self.index.ntotal)
        query_dates_vec = pd.to_datetime(query_dates).values.reshape(-1, 1)

        D, I = self.index.search(query_embeddings, search_k)
        date_mask = self.future_end_timestamps[I] < query_dates_vec

        raf_ctx_list, raf_msk_list, raf_ratio_list, raf_fut_list = [], [], [], []
        for i in range(N):
            valid = I[i][date_mask[i]][:k]
            n = len(valid)
            ctx = np.full((k, self.retrieval_length), np.nan, dtype=np.float32)
            fut = np.full((k, self.prediction_length), np.nan, dtype=np.float32)
            msk = np.zeros((k, self.retrieval_length), dtype=bool)
            if n > 0:
                ctx[:n] = self.vectors_store[valid]
                fut[:n] = self.futures_store[valid]
                msk[:n] = True
            raf_ctx_list.append(ctx)
            raf_msk_list.append(msk)
            raf_fut_list.append(fut)

        return raf_ctx_list, raf_msk_list, raf_fut_list


class ChronosBoltFiDDataset(Dataset):
    def __init__(self, df, prediction_length, mode="train", split_ratio=0.9,
                 retriever=None, context_length=512,
                 top_k=1, decile_books=None):
        self.samples = []
        self.metadata = []
        sample_info = []
        retrieval_length = retriever.retrieval_length

        for book_name, group in tqdm(df.groupby('書名', observed=True), desc="Processing Groups"):
            series = group.sort_values('日付')['POS販売冊数'].values.astype(np.float32)
            dates = group['日付'].values
            total_len = len(series)
            if total_len <= prediction_length + context_length:
                continue

            if mode == "inference":
                target = series[-prediction_length:]
                query = series[:-prediction_length]
                query_date = dates[len(query) - 1]

                local_ctx = query[-context_length:] if len(query) >= context_length else query
                if len(local_ctx) < context_length:
                    local_ctx = np.concatenate([
                        np.full(context_length - len(local_ctx), np.nan, dtype=np.float32),
                        local_ctx
                    ])

                use_len = min(len(query), retrieval_length)
                query_slice = query[-use_len:]
                if use_len < retrieval_length:
                    query_slice = np.pad(query_slice, (retrieval_length - use_len, 0), 'constant')

                sample_info.append({
                    'is_inference': True,
                    'local_ctx': local_ctx,
                    'query_slice': query_slice,
                    'query_date': query_date,
                    'target': target,
                    'query_raw': query,
                    'book_name': book_name,
                })
            else:
                max_start = total_len - 2 * prediction_length
                split_idx = int(max_start * split_ratio)
                indices = range(0, split_idx) if mode == "train" else range(split_idx, max_start)
                for i in indices:
                    target = series[i: i + prediction_length]
                    ctx_start = max(0, i - context_length)
                    local_ctx = series[ctx_start: i]

                    if len(local_ctx) == 0:
                        continue

                    if len(local_ctx) < context_length:
                        local_ctx = np.concatenate([
                            np.full(context_length - len(local_ctx), np.nan, dtype=np.float32),
                            local_ctx
                        ])

                    q_start = max(0, i - retrieval_length)
                    query_slice = series[q_start:i]
                    if len(query_slice) < retrieval_length:
                        query_slice = np.pad(query_slice, (retrieval_length - len(query_slice), 0), 'constant')

                    sample_info.append({
                        'is_inference': False,
                        'local_ctx': local_ctx,
                        'query_slice': query_slice,
                        'query_date': dates[max(0, i - 1)],
                        'target': target,
                    })

        query_matrix = np.stack([info['query_slice'] for info in sample_info])
        query_dates_arr = np.array([info['query_date'] for info in sample_info])

        raf_contexts, raf_masks, raf_futures = retriever.search_batch(
            query_matrix, query_dates_arr, k=top_k
        )

        for idx, info in enumerate(tqdm(sample_info, desc="Building Samples")):
            raf_msk = raf_masks[idx]
            if not info['is_inference'] and not raf_msk.any():
                continue

            sample = {
                "context": info['local_ctx'],
                "raf_context": raf_contexts[idx],
                "raf_mask": raf_msk,
                "raf_future": raf_futures[idx],
            }

            if info['is_inference']:
                self.metadata.append({
                    "id": info['book_name'],
                    "target": info['target'],
                    "query": info['query_raw'],
                })
            else:
                sample["target"] = info['target']

            self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        ctx = s["context"].astype(np.float32)
        valid_mask = ~np.isnan(ctx)
        result = {
            "context": torch.from_numpy(np.nan_to_num(ctx, nan=0.0)),
            "mask": torch.from_numpy(valid_mask),
            "raf_context": torch.from_numpy(np.nan_to_num(s["raf_context"], nan=0.0)),
            "raf_mask": torch.from_numpy(s["raf_mask"]),
            "raf_future": torch.from_numpy(np.nan_to_num(s["raf_future"], nan=0.0)),
        }
        if "target" in s:
            target = s["target"].astype(np.float32)
            result["target"] = torch.from_numpy(np.nan_to_num(target, nan=0.0))
            result["target_mask"] = torch.from_numpy(~np.isnan(target))
        return result


def fid_collate_fn(batch):
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0]}


class ChronosFiDTrainer(Trainer):
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            loss = outputs.loss
        return (loss.detach(), None, None)

    def create_optimizer(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            params, lr=self.args.learning_rate, weight_decay=self.args.weight_decay
        )
        return self.optimizer


def save_loss_plot(log_history, output_dir, filename="loss_curve.png"):
    history = pd.DataFrame(log_history)
    plt.figure(figsize=(10, 6))
    if "loss" in history.columns:
        train = history.dropna(subset=["loss"])
        plt.plot(train["step"], train["loss"], label="Training Loss", color="blue", alpha=0.6)
    if "eval_loss" in history.columns:
        val = history.dropna(subset=["eval_loss"])
        plt.plot(val["step"], val["eval_loss"], label="Validation Loss", color="red", linewidth=2, marker='o')
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Curve")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path)
    plt.close()
    print(f"Loss curve saved to: {save_path}")


def _get_device_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    elif torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def train_model(df, retriever):
    print("\n=== Training Model ===", flush=True)
    device, dtype = _get_device_dtype()
    print(f"Using device: {device}, dtype: {dtype}", flush=True)
    model = ChronosBoltFiDModel.from_pretrained(
        CONFIG["model_name"], torch_dtype=dtype
    ).to(device)
    model.chronos_config.context_length = CONFIG["context_length"]
    model.config.chronos_config["context_length"] = CONFIG["context_length"]
    for param in model.parameters():
        param.requires_grad = False
    for param in model.cross_attn.parameters():
        param.requires_grad = True
    for param in model.cross_attn_norm.parameters():
        param.requires_grad = True

    common_args = {
        "df": df, "prediction_length": CONFIG["prediction_length"],
        "retriever": retriever, "context_length": CONFIG["context_length"],
        "top_k": CONFIG["top_k"]
    }
    train_ds = ChronosBoltFiDDataset(mode="train", **common_args)
    val_ds = ChronosBoltFiDDataset(mode="val", **common_args)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    args = TrainingArguments(
        output_dir=CONFIG["lora_output_dir"],
        per_device_train_batch_size=CONFIG["batch_size"],
        per_device_eval_batch_size=CONFIG["batch_size"],
        learning_rate=CONFIG["learning_rate"],
        lr_scheduler_type="constant",
        max_steps=CONFIG["num_steps"],
        eval_strategy="steps", eval_steps=CONFIG["eval_steps"],
        save_strategy="steps", save_steps=CONFIG["eval_steps"],
        logging_steps=CONFIG["logging_steps"], report_to="none",
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, save_total_limit=1,
        remove_unused_columns=False,
    )
    trainer = ChronosFiDTrainer(
        model=model, args=args, train_dataset=train_ds,
        eval_dataset=val_ds, data_collator=fid_collate_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=CONFIG["patience"])]
    )
    trainer.train()
    save_loss_plot(trainer.state.log_history, CONFIG["lora_output_dir"], "loss_curve.png")
    save_path = os.path.join(CONFIG["lora_output_dir"], "future_peeking_heads.pt")
    torch.save({
        'cross_attn': model.cross_attn.state_dict(),
        'cross_attn_norm': model.cross_attn_norm.state_dict(),
    }, save_path)
    return save_path


def load_model(gate_heads_path=None):
    device, dtype = _get_device_dtype()
    model = ChronosBoltFiDModel.from_pretrained(
        CONFIG["model_name"], torch_dtype=dtype
    ).to(device)
    model.chronos_config.context_length = CONFIG["context_length"]
    model.config.chronos_config["context_length"] = CONFIG["context_length"]
    if gate_heads_path and os.path.exists(gate_heads_path):
        state = torch.load(gate_heads_path, map_location=device)
        model.cross_attn.load_state_dict(state['cross_attn'])
        model.cross_attn_norm.load_state_dict(state['cross_attn_norm'])
        print(f"Loaded heads from {gate_heads_path}")
    return model


def run_inference(model, dataset):
    print(f"\n=== Inference ===")
    loader = DataLoader(
        dataset, batch_size=CONFIG["batch_size"], shuffle=False,
        collate_fn=fid_collate_fn,
    )
    device = next(model.parameters()).device
    pred_len = CONFIG["prediction_length"]
    model.eval()
    forecasts = []
    for batch in tqdm(loader):
        batch_gpu = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            output = model(**batch_gpu)
            preds = output.quantile_preds[:, :, :pred_len].cpu()
        forecasts.extend(list(preds))
    return forecasts


def save_results(samples, forecasts, decile_books):
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    os.makedirs(f"{CONFIG['output_dir']}/All_predict", exist_ok=True)
    count = 0
    for i, sample in enumerate(tqdm(samples, desc="Saving Plots")):
        book_name = sample['id']
        pred = forecasts[i].numpy()
        target = sample["target"]
        history = sample.get("query", np.array([]))
        len_history = len(history)
        fig, ax = plt.subplots(figsize=(12, 6))
        if len_history > 0:
            plot_start = max(0, len_history - 200)
            ax.plot(range(plot_start, len_history), history[plot_start:],
                    label="History", color="black", alpha=0.5)
        x_pred = range(len_history, len_history + len(target))
        ax.plot(x_pred, target, label="Actual", color="gray", linestyle="--")
        median = pred[pred.shape[0] // 2]
        low = pred[0] if pred.shape[0] > 1 else median
        high = pred[-1] if pred.shape[0] > 1 else median
        ax.plot(x_pred, median, label="Forecast", color="blue")
        ax.fill_between(x_pred, low, high, color="blue", alpha=0.2)
        if len_history > 0:
            ax.axvline(x=len_history, color="red", linestyle=":", alpha=0.7, label="Forecast Start")
        title = f"{book_name}"
        if book_name in decile_books:
            title = f"[{decile_books[book_name]['label']}] {title}"
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        safe_name = str(book_name).replace("/", "_")
        fname = f"{safe_name}.png"
        if book_name in decile_books:
            fname = f"{decile_books[book_name]['file_prefix']}_{fname}"
            fig.savefig(f"{CONFIG['output_dir']}/{fname}")
        else:
            fig.savefig(f"{CONFIG['output_dir']}/All_predict/{fname}")
        plt.close(fig)
        count += 1
    print(f"Saved {count} plots.")


def evaluate_predictions(samples, forecasts):
    pred_array = np.stack([f.numpy() for f in forecasts])
    n = pred_array.shape[1]
    q_indices = [0, n // 2, n - 1]

    rows = []
    for i, sample in enumerate(samples):
        book_name = sample['id']
        target = sample["target"]
        pred = pred_array[i]
        for day in range(len(target)):
            rows.append({
                "書名": book_name, "day": day, "actual": target[day],
                "q0.1": pred[q_indices[0], day],
                "q0.5": pred[q_indices[1], day],
                "q0.9": pred[q_indices[2], day],
            })

    df_out = pd.DataFrame(rows)
    fname = "predictions_all.csv"
    df_out.to_csv(f"{CONFIG['output_dir']}/{fname}", index=False)
    print(f"Saved {df_out['書名'].nunique()} books, {len(df_out)} rows → {CONFIG['output_dir']}/{fname}")
