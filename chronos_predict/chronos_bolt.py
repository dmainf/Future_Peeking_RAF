import pandas as pd
from func_chronos_bolt import *


def main():
    print("=== Loading Data ===")
    required_cols = ['書名', '日付', 'POS販売冊数']
    df = pd.read_parquet('data/df_for.parquet', columns=required_cols)
    print("Complete!")

    CONFIG["output_dir"] = "noRAF"

    print(f"\n=== Starting Inference ===")
    decile_books = extract_decile_books(df)

    model = load_model()

    infer_ds = ChronosBoltDataset(
        df=df, prediction_length=CONFIG["prediction_length"],
        mode="inference", context_length=CONFIG["context_length"],
        decile_books=decile_books
    )
    print(f"Prepared {len(infer_ds)} valid samples for inference.")

    forecasts = run_inference(model, infer_ds)
    save_results(infer_ds.metadata, forecasts, decile_books)
    evaluate_predictions(infer_ds.metadata, forecasts)
    print("Inference and saving complete.")


if __name__ == "__main__":
    main()
