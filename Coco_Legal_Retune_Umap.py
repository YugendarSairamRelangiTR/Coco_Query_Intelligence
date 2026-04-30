"""
retune_umap_upd.py — Re-run UMAP projection with different parameters
Uses saved raw embeddings (.npy files) so you DON'T need to re-embed.

Usage:
    python retune_umap_upd.py

Fits UMAP on the FULL dataset (no sampling) for the most accurate projections.
WARNING: Requires ~16–32GB RAM for 300K records at 768-dim embeddings.
         If you hit memory errors, add 'n_epochs': 200 to UMAP_PARAMS.
"""

import os
import tempfile

# Must be set BEFORE numba/umap imports
numba_cache_dir = os.path.join(tempfile.gettempdir(), "numba_cache")
os.makedirs(numba_cache_dir, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = numba_cache_dir

import gc
import logging
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import joblib
import umap.umap_ as umap

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# ─────────────────────────────────────────────────────────────────────────────
# TUNE THESE PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
UMAP_PARAMS = {
    "n_neighbors":  10,
    "min_dist":     0.01,
    "spread":       1.0,
    "metric":       "cosine",
    "random_state": 42,
    "low_memory":   True,
}
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR         = os.path.dirname(os.path.abspath(__file__))
MONTHLY_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "processed_months")
UMAP_MODEL_PATH    = os.path.join(SCRIPT_DIR, "global_umap_model.sav")
BATCH_SIZE         = 20_000

PARQUET_PATH = os.path.join(MONTHLY_OUTPUT_DIR, "processed_data.parquet")
EMB_PATH     = os.path.join(MONTHLY_OUTPUT_DIR, "embeddings.npy")


# =============================================================================
# ── CORE FIX: write parquet with plain Utf8, never LargeUtf8 ─────────────────
#
#  DuckDB's  COPY (SELECT * FROM df) TO '...' (FORMAT PARQUET)
#  writes every string column as LargeUtf8 (Arrow type-20).
#  The embedding-atlas WASM/JS reader doesn't support type-20 and throws:
#      "Uncaught Error: Unrecognized type: LargeUtf8 (20)"
#
#  _write_parquet_utf8() builds an explicit pa.schema() that pins every
#  string column to pa.string() (Utf8 / type-5) before writing.
# =============================================================================

def _write_parquet_utf8(df: pd.DataFrame, path: str) -> None:
    """
    Write DataFrame to Parquet with all string columns typed as pa.string()
    (Utf8 / type-5) instead of pa.large_string() (LargeUtf8 / type-20).

    Never use duckdb COPY for files consumed by embedding-atlas — it always
    outputs LargeUtf8 which crashes the browser WASM reader.
    """
    # 1. Coerce all object columns to plain Python str
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str)

    # 2. Build an explicit Arrow schema — string → pa.string() (Utf8)
    fields = []
    for col in df.columns:
        dtype = df[col].dtype
        if dtype == object:
            arrow_type = pa.string()       # ← Utf8 (type-5), safe for JS
        elif dtype == "float64":
            arrow_type = pa.float64()
        elif dtype == "float32":
            arrow_type = pa.float32()
        elif dtype == "int64":
            arrow_type = pa.int64()
        elif dtype == "int32":
            arrow_type = pa.int32()
        elif dtype == "bool":
            arrow_type = pa.bool_()
        else:
            arrow_type = pa.from_numpy_dtype(dtype)
        fields.append(pa.field(col, arrow_type))

    schema = pa.schema(fields)
    table  = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, path, compression="snappy")
    logging.info(
        f"💾 Parquet written (Utf8-safe): {len(df):,} rows, "
        f"{len(df.columns)} cols → {path}"
    )


def main():
    # 1. Load embeddings and parquet
    if not os.path.exists(EMB_PATH):
        print(f"❌ No embeddings found at {EMB_PATH}. Run the embedding pipeline first.")
        return
    if not os.path.exists(PARQUET_PATH):
        print(f"❌ No parquet found at {PARQUET_PATH}. Run the embedding pipeline first.")
        return

    logging.info("📂 Loading embeddings and parquet...")
    combined_embs = np.load(EMB_PATH)
    df            = pd.read_parquet(PARQUET_PATH)

    if len(combined_embs) != len(df):
        print(
            f"❌ Size mismatch: {len(combined_embs):,} embeddings vs "
            f"{len(df):,} parquet rows. Re-run the embedding pipeline."
        )
        return

    total_records = len(combined_embs)
    logging.info(f"✅ Loaded {total_records:,} records | {combined_embs.shape[1]}-dim embeddings")
    logging.info(f"💾 Embeddings array RAM: {combined_embs.nbytes / 1e9:.2f} GB")

    # 2. Fit UMAP on full dataset
    logging.info(f"\n🗺️  Fitting UMAP on {total_records:,} records — params: {UMAP_PARAMS}")
    logging.info("⏳ This will take 15–30 minutes. Do not interrupt.")

    reducer = umap.UMAP(**UMAP_PARAMS)
    reducer.fit(combined_embs)
    logging.info(f"✅ UMAP fitted on {total_records:,} records")

    joblib.dump(reducer, UMAP_MODEL_PATH)
    logging.info(f"💾 Saved UMAP model → {UMAP_MODEL_PATH}")

    # 3. Transform in batches to avoid memory spikes
    projections = np.zeros((total_records, 2))
    for start in range(0, total_records, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total_records)
        projections[start:end] = reducer.transform(combined_embs[start:end])
        logging.info(f"  Projected {end:,}/{total_records:,} records...")

    del reducer, combined_embs
    gc.collect()

    # 4. Write projections back — ⚠️ MUST use _write_parquet_utf8, NOT duckdb COPY
    df["projection_x"] = projections[:, 0]
    df["projection_y"] = projections[:, 1]

    _write_parquet_utf8(df, PARQUET_PATH)   # ← THE FIX: replaces duckdb COPY
    logging.info(f"✅ Updated parquet with new projections ({total_records:,} records)")

    logging.info(f"🎉 Done! All {total_records:,} records re-projected.")
    print(f"\n{'='*60}")
    print("UMAP Parameters Used:")
    for k, v in UMAP_PARAMS.items():
        print(f"  {k}: {v}")
    print(f"Total records: {total_records:,}")
    print(f"{'='*60}")
    print("\nNext: streamlit run app.py")


if __name__ == "__main__":
    main()