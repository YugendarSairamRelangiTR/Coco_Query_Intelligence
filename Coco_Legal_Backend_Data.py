# ── Standard library imports — ALL at the top (fixes SageMaker NameError) ─────
import os
import tempfile
import logging
import glob
import json

# Must be set BEFORE numba/umap imports
numba_cache_dir = os.path.join(tempfile.gettempdir(), "numba_cache")
os.makedirs(numba_cache_dir, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = numba_cache_dir

# ── Third-party imports ────────────────────────────────────────────────────────
import pandas as pd
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import joblib
from datetime import datetime
from snowflake.snowpark import Session
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.backends import default_backend

# Advanced ML Libraries
from sentence_transformers import SentenceTransformer
import umap.umap_ as umap

from config import (
    load_metadata, save_metadata, reset_metadata,
    is_running, MONTHLY_OUTPUT_DIR, meta_lock, APP_DIR,
)

# ── Paths anchored to APP_DIR ──────────────────────────────────────────────────
UMAP_MODEL_PATH     = os.path.join(APP_DIR, "global_umap_model.sav")
OWNER_PRIV_KEY_PATH = os.path.join(APP_DIR, "privkey.p8")

MASTER_PARQUET = os.path.join(MONTHLY_OUTPUT_DIR, "processed_data.parquet")
MASTER_EMB     = os.path.join(MONTHLY_OUTPUT_DIR, "embeddings.npy")
CHUNK_SIZE     = 10_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


# ═════════════════════════════════════════════════════════════════════════════
#  PARQUET WRITER  ─  always writes Utf8 (not LargeUtf8)
# ═════════════════════════════════════════════════════════════════════════════

def _write_parquet_utf8(df: pd.DataFrame, path: str) -> None:
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str)
    fields = []
    for col in df.columns:
        dtype = df[col].dtype
        if dtype == object:
            arrow_type = pa.string()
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


# ═════════════════════════════════════════════════════════════════════════════
#  TEXT CLEANING
# ═════════════════════════════════════════════════════════════════════════════

_CANNED_EXACT: frozenset = frozenset([
    "could you briefly explain how to get started with the ai-assisted research in westlaw",
    "start ai-assisted research in westlaw",
    "start ai-assisted research us in westlaw",
    "start ai deep research in westlaw",
    "what else can you do",
    "please list all of your skills",
    "please list all your skills",
    "help me draft a document",
    "spellcheck",
    "search & summarize practical law us",
    "search and summarize practical law us",
    "search a database",
    "run draft discovery requests",
    "run respond to discovery requests",
    "run draft a demand letter",
    "ask a legal question",
])

_CANNED_PREFIXES: tuple = (
    "explain how to get started with the ai-assisted research",
    "explain how to get started with the",
    "explain how to get started with",
    "could you briefly explain how to get started",
)

_STRIP_TRAILING = str.maketrans("", "", ".?!")


def _normalise(text: str) -> str:
    return text.strip().lower().translate(_STRIP_TRAILING).strip()


def _is_canned(text: str) -> bool:
    norm = _normalise(text)
    if not norm:
        return True
    if norm in _CANNED_EXACT:
        return True
    if len(norm) <= 140:
        for prefix in _CANNED_PREFIXES:
            if norm.startswith(prefix):
                return True
    return False


_RAW_FILLERS: list = [
    "dear sir,", "dear madam,", "dear team,",
    "dear sir.", "dear madam.", "dear team.",
    "good morning,", "good afternoon,", "good evening,",
    "good morning ", "good afternoon ", "good evening ",
    "hi there,", "hi there!", "hi there.",
    "hello there,", "hello there!", "hello there.",
    "hi,", "hi!", "hi.", "hi ",
    "hello,", "hello!", "hello.", "hello ",
    "hey,", "hey!", "hey.", "hey ",
    "thank you.", "thank you!", "thank you,", "thank you ",
    "thanks.", "thanks!", "thanks,", "thanks ",
    "essentially, ", "essentially ",
    "basically, ", "basically ",
    "actually, ", "actually ",
    "okay, ", "okay ",
    "ok, ", "ok ",
    "well, ", "well ",
    "so, ", "so ",
    "if possible, ", "if possible ",
    "if you can, ", "if you can ",
    "if you could, ", "if you could ",
    "if you don't mind, ", "if you don't mind ",
    "it would be great ", "that would be great ",
    "it would be helpful ", "that would be helpful ",
    "it would be nice ", "that would be nice ",
    "just ", "kindly ", "briefly ", "quickly ",
    "can you provide me with a ",
    "can you provide me with ",
    "can you provide me ",
    "can you give me a detailed ",
    "can you give me a ",
    "can you give me ",
    "can you please help me to ",
    "can you please help me ",
    "can you please ",
    "can you briefly ",
    "can you kindly ",
    "can you help me to ",
    "can you help me ",
    "can you draft a ",
    "can you draft ",
    "can you produce a ",
    "can you produce ",
    "can you create a ",
    "can you create ",
    "can you ",
    "could you please ",
    "could you briefly ",
    "could you kindly ",
    "could you help me to ",
    "could you help me ",
    "could you ",
    "would you please ",
    "would you briefly ",
    "would you kindly ",
    "would you ",
    "i'd like you to ",
    "i'd like to ",
    "i would like you to ",
    "i would like to ",
    "i want you to ",
    "i want to ",
    "i need you to ",
    "i need to ",
    "i require you to ",
    "i require to ",
    "i'm looking to ",
    "i'm looking for ",
    "i'm trying to ",
    "i'm wondering if you can ",
    "i'm wondering ",
    "i'm hoping you can ",
    "i'm hoping ",
    "i am looking to ",
    "i am looking for ",
    "i am trying to ",
    "i am wondering if you can ",
    "i am wondering ",
    "i am hoping you can ",
    "i am hoping ",
    "could i get a ",
    "could i get ",
    "could i have a ",
    "could i have ",
    "could i request a ",
    "could i request ",
    "can i get a ",
    "can i get ",
    "can i have a ",
    "can i have ",
    "can i request a ",
    "can i request ",
    "give me a detailed ",
    "give me a ",
    "give me ",
    "please help me to ",
    "please help me ",
    "please help us to ",
    "please help us ",
    "please ",
    "help me to ",
    "help me ",
]

_FILLERS_SORTED: tuple = tuple(sorted(_RAW_FILLERS, key=len, reverse=True))


def _strip_fillers(text: str) -> str:
    text = " ".join(text.split())
    changed = True
    while changed:
        changed = False
        lower = text.lower()
        for filler in _FILLERS_SORTED:
            if lower.startswith(filler):
                text = text[len(filler):]
                text = " ".join(text.split())
                changed = True
                break
    return text.strip()


def extract_intent(text_series: pd.Series) -> pd.Series:
    MAX_WORDS = 350

    def _process_one(text):
        if not isinstance(text, str) or not text.strip():
            return ""
        parts = [p.strip() for p in text.split("||")]
        meaningful: list = []
        seen_lower: set  = set()
        for part in parts:
            if not part or _is_canned(part):
                continue
            cleaned = _strip_fillers(part)
            if not cleaned or _is_canned(cleaned) or len(cleaned) < 5:
                continue
            key = cleaned.lower()[:60]
            if key in seen_lower:
                continue
            seen_lower.add(key)
            meaningful.append(cleaned)
        if not meaningful:
            return ""
        joined = " . ".join(meaningful)
        words  = joined.split()
        return " ".join(words[:MAX_WORDS]) if len(words) > MAX_WORDS else joined

    return text_series.apply(_process_one)


# ═════════════════════════════════════════════════════════════════════════════
#  SNOWFLAKE CONNECTION
# ═════════════════════════════════════════════════════════════════════════════

def create_snowflake_session():
    try:
        with open("privkey.p8", "rb") as f:
            p_key = serialization.load_pem_private_key(
                f.read(),
                password="+fd7RNO@ey+KcbYSEjsW".encode(),
                backend=default_backend(),
            )
        pkb = p_key.private_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        conn_params = {
            "account":       "a206448_prod.us-east-1",
            "user":          "PRODUCT_ANALYTICS",
            "role":          "A208177_PRODUCT_ANALYTICS_DATA_MDS_OWNER",
            "warehouse":     "A208177_PRODUCT_ANALYTICS_DATA_MDS_WH",
            "database":      "MYDATASPACE",
            "schema":        "A208177_PRODUCT_ANALYTICS_DATA",
            "private_key":   pkb,
            "login_timeout": 300,
        }
        return Session.builder.configs(conn_params).create()
    except Exception as e:
        logging.error(f"❌ Snowflake connection failed: {e}")
        return None


# ═════════════════════════════════════════════════════════════════════════════
#  DATA CLEANING
# ═════════════════════════════════════════════════════════════════════════════

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["USER_TEXT_CLEAN", "CHAT_ID"])
    df["USER_TEXT_CLEAN"] = df["USER_TEXT_CLEAN"].astype(str).str.strip()
    df = df[df["USER_TEXT_CLEAN"] != ""]
    df = df[df["USER_TEXT_CLEAN"].str.lower() != "nan"]
    for col in ["SKILLS", "PRACTICE_AREA", "L1_CATEGORY", "L2_CATEGORY"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    df = df.drop_duplicates(subset=["CHAT_ID"])
    return df.reset_index(drop=True)


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

def pull_and_process_background():
    os.makedirs(MONTHLY_OUTPUT_DIR, exist_ok=True)

    with meta_lock:
        meta = load_metadata()
        meta["status"]            = "running"
        meta["message"]           = "Connecting to Snowflake..."
        meta["progress_pct"]      = 0.0
        meta["records_processed"] = 0
        save_metadata(meta)

    session = create_snowflake_session()
    if not session:
        with meta_lock:
            meta = load_metadata()
            meta["status"]  = "idle"
            meta["message"] = "Error: Snowflake connection failed."
            save_metadata(meta)
        return

    try:
        total_rows = session.sql(
            "SELECT COUNT(*) as CNT FROM COCO_QUERIES_CATEGORIZED "
            "WHERE USER_TEXT_CLEAN IS NOT NULL AND USER_TEXT_CLEAN != ''"
        ).collect()[0]["CNT"]
        logging.info(f"📊 Total rows to process: {total_rows:,}")
    except Exception as e:
        logging.error(f"❌ Failed to get row count: {e}")
        session.close()
        return

    total_chunks = (total_rows + CHUNK_SIZE - 1) // CHUNK_SIZE
    logging.info(f"📦 Will process in {total_chunks} chunks of {CHUNK_SIZE:,} rows each")
    session.close()

    logging.info("🧠 Loading 'all-mpnet-base-v2'...")
    embedding_model = SentenceTransformer("all-mpnet-base-v2")

    JUNK_SEEDS = [
        "explain how to get started with the skill",
        "start AI-Assisted Research in Westlaw",
        "what else can you do",
        "please list all of your skills",
        "search and summarize practical law",
        "explain how to get started with timeline skill",
        "explain how to get started with database skill",
        "explain how to get started with draft skill",
        "explain how to get started with summarize skill",
        "explain how to get started with review documents skill",
        "explain how to get started with deposition skill",
        "explain how to get started with search a database skill",
        "run draft discovery requests",
        "run respond to discovery requests",
        "run draft a demand letter",
        "search a database",
        "ask a legal question",
        "help me draft a document",
        "spellcheck",
        "start AI Deep Research in Westlaw",
    ]
    JUNK_THRESHOLD  = 0.85
    junk_embeddings = embedding_model.encode(JUNK_SEEDS)
    junk_norms      = np.linalg.norm(junk_embeddings, axis=1)
    logging.info(f"🛡️ {len(JUNK_SEEDS)} junk seed patterns loaded (threshold={JUNK_THRESHOLD})")

    all_dfs: list        = []
    all_embeddings: list = []

    for chunk_idx in range(total_chunks):
        offset = chunk_idx * CHUNK_SIZE
        logging.info(f"\n--- Chunk {chunk_idx + 1}/{total_chunks} (rows {offset:,} → {offset + CHUNK_SIZE:,}) ---")

        with meta_lock:
            meta = load_metadata()
            meta["message"]      = f"Chunk {chunk_idx + 1}/{total_chunks}: fetching from Snowflake..."
            meta["progress_pct"] = chunk_idx / total_chunks
            save_metadata(meta)

        chunk_session = create_snowflake_session()
        if not chunk_session:
            continue
        try:
            query = f"""
            SELECT CHAT_ID, USER_TEXT_CLEAN,
                   SKILLS, PRACTICE_AREA, L1_CATEGORY, L2_CATEGORY
            FROM COCO_QUERIES_CATEGORIZED
            WHERE USER_TEXT_CLEAN IS NOT NULL AND USER_TEXT_CLEAN != ''
            ORDER BY CHAT_ID
            LIMIT {CHUNK_SIZE} OFFSET {offset}
            """
            chunk_df = chunk_session.sql(query).to_pandas()
        except Exception as e:
            logging.error(f"❌ Fetch error on chunk {chunk_idx + 1}: {e}")
            chunk_session.close()
            continue
        chunk_session.close()

        if chunk_df.empty:
            logging.info("⏭️ Empty chunk, skipping.")
            continue

        chunk_df = clean_dataframe(chunk_df)
        if chunk_df.empty:
            continue

        chunk_df["USER_TEXT_CLEAN"] = extract_intent(chunk_df["USER_TEXT_CLEAN"])
        chunk_df = chunk_df[chunk_df["USER_TEXT_CLEAN"].str.len() > 5].reset_index(drop=True)
        if chunk_df.empty:
            continue

        logging.info(f"🔢 Embedding {len(chunk_df):,} records...")
        raw_embeddings = embedding_model.encode(
            chunk_df["USER_TEXT_CLEAN"].tolist(),
            batch_size=64,
            show_progress_bar=True,
        )

        emb_norms      = np.linalg.norm(raw_embeddings, axis=1, keepdims=True)
        cos_sim_matrix = np.dot(raw_embeddings, junk_embeddings.T) / (emb_norms * junk_norms)
        max_junk_sim   = cos_sim_matrix.max(axis=1)
        is_real        = max_junk_sim < JUNK_THRESHOLD
        logging.info(f"🗑️ Junk removed: {(~is_real).sum():,} | Kept: {is_real.sum():,}")

        chunk_df       = chunk_df[is_real].reset_index(drop=True)
        raw_embeddings = raw_embeddings[is_real]

        if len(chunk_df) == 0:
            continue

        all_dfs.append(chunk_df)
        all_embeddings.append(raw_embeddings)

        with meta_lock:
            meta = load_metadata()
            meta["records_processed"] = sum(len(d) for d in all_dfs)
            meta["message"] = (
                f"Chunk {chunk_idx + 1}/{total_chunks} done — "
                f"{meta['records_processed']:,} records so far"
            )
            save_metadata(meta)

    if not all_dfs:
        logging.warning("⚠️ No records survived cleaning/filtering. Nothing to save.")
        with meta_lock:
            meta = load_metadata()
            meta["status"]  = "idle"
            meta["message"] = "Warning: no records to save after filtering."
            save_metadata(meta)
        return

    logging.info("🔗 Combining all chunks...")
    final_df   = pd.concat(all_dfs, ignore_index=True).drop_duplicates(subset=["CHAT_ID"])
    final_embs = np.vstack(all_embeddings)
    final_embs = final_embs[final_df.index]
    final_df   = final_df.reset_index(drop=True)
    logging.info(f"✅ Final dataset: {len(final_df):,} records")

    with meta_lock:
        meta = load_metadata()
        meta["message"] = "Running UMAP projection..."
        save_metadata(meta)

    logging.info("🗺️ Training UMAP on full dataset...")
    reducer     = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
    projections = reducer.fit_transform(final_embs)
    joblib.dump(reducer, UMAP_MODEL_PATH)
    logging.info(f"💾 UMAP model saved to {UMAP_MODEL_PATH}")

    final_df["projection_x"] = projections[:, 0]
    final_df["projection_y"] = projections[:, 1]

    logging.info("💾 Saving final parquet (Utf8-safe) and embeddings...")
    _write_parquet_utf8(final_df, MASTER_PARQUET)

    np.save(MASTER_EMB, final_embs)
    logging.info(f"💾 Embeddings saved: {final_embs.shape} → {MASTER_EMB}")

    with meta_lock:
        meta = load_metadata()
        meta["status"]              = "idle"
        meta["progress_pct"]        = 1.0
        meta["records_processed"]   = len(final_df)
        meta["total_records_saved"] = len(final_df)
        meta["message"]             = f"Done! {len(final_df):,} records processed and saved."
        meta["batches"] = [{"filename": "processed_data.parquet", "rows": len(final_df)}]
        save_metadata(meta)

    logging.info("✅ Pipeline complete. System idle.")


if __name__ == "__main__":
    pull_and_process_background()