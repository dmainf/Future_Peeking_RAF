import pandas as pd
import numpy as np
import os
from func_future_peeking_raf import *

DO_TRAIN = True


def main():
    CONFIG["lora_output_dir"] = "Future_Peeking_RAF_checkpoints"

    print("=== Loading Data ===")
    required_cols = ['書名', '日付', 'POS販売冊数']
    df = pd.read_parquet('data/df_for.parquet', columns=required_cols)
    print("Complete!")

    retriever = TimeSeriesRetriever(
        context_length=CONFIG["context_length"],
        retrieval_length=CONFIG["retrieval_length"],
        prediction_length=CONFIG["prediction_length"],
    )
    dates_sorted = np.sort(df['日付'].unique())
    cutoff = dates_sorted[int(len(dates_sorted) * CONFIG["split_ratio"])]
    df_train = df[df['日付'] < cutoff]

    print("=== Loading model for embedding-based index ===")
    embed_model = load_model(None)
    retriever.build_index(df_train, embed_model, step=CONFIG["index_step"])

    gate_heads_path = None

    if DO_TRAIN:
        gate_heads_path = train_model(df, retriever=retriever)
    else:
        possible_path = os.path.join(CONFIG["lora_output_dir"], "future_peeking_heads.pt")
        if os.path.exists(possible_path):
            gate_heads_path = possible_path
            print(f"Using existing heads: {gate_heads_path}")
        else:
            print("future_peeking_heads.pt not found. Running with untrained model.")

    CONFIG["output_dir"] = "Future_Peeking_RAF"

    print(f"\n=== Starting Inference ===")
    decile_books = extract_decile_books(df)

    model = load_model(gate_heads_path)

    infer_ds = ChronosBoltFiDDataset(
        df=df, prediction_length=CONFIG["prediction_length"],
        mode="inference", retriever=retriever,
        context_length=CONFIG["context_length"],
        top_k=CONFIG["top_k"], decile_books=decile_books
    )
    print(f"Prepared {len(infer_ds)} valid samples for inference.")

    forecasts = run_inference(model, infer_ds)
    save_results(infer_ds.metadata, forecasts, decile_books)
    evaluate_predictions(infer_ds.metadata, forecasts)
    print("Inference and saving complete.")


if __name__ == "__main__":
    main()
