"""
build_index.py — one-time, OFFLINE prebuild of Bezel's product index.
====================================================================

Why this exists
---------------
The live app should NOT download the dataset, download thousands of images,
and run CLIP on every visit — that is slow and blows past Streamlit Cloud's
free-tier memory/time limits. Instead we do all the heavy lifting ONCE here,
locally, and save the finished index to disk. The deployed app then just
*loads* these artifacts at startup and answers queries instantly.

What it produces  (written to ./artifacts/)
-------------------------------------------
  bezel_index.faiss      the FAISS similarity index (fused CLIP text+image)
  bezel_products.parquet the product metadata for each indexed row
  bezel_meta.json        build info (model, sample size, product count, dims)

How it works
------------
It reuses the EXACT logic already in ../chatbot.py (load_and_preprocess,
CLIP text + image embedding, FAISS fusion) by building a ChatbotPipeline and
then serialising its `.index` and `.df`. No retrieval logic is duplicated.

Run
---
    # from inside the "part 2" folder:
    export OPENAI_API_KEY=sk-...                      # any valid key (not billed here)
    export PRODUCT_CSV_PATH=/path/to/amazon.csv       # optional; else kagglehub
    export BEZEL_SAMPLE_SIZE=500                       # optional; default 500
    python build_index.py

Note: the OpenAI key is only needed to construct the pipeline object; building
the index uses local CLIP embeddings, so NO OpenAI calls (and no billing)
happen during this step.
"""

import json
import os
import sys
from pathlib import Path

import faiss

# ── Make the existing backend importable ──────────────────────────────────────
# chatbot.py lives one level up, in the "Final with UI" folder.
HERE   = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))

from chatbot import ChatbotPipeline  # noqa: E402  (after sys.path tweak)

# ── Configuration ─────────────────────────────────────────────────────────────
SAMPLE_SIZE  = int(os.environ.get("BEZEL_SAMPLE_SIZE", 500))
ARTIFACT_DIR = HERE / "artifacts"
INDEX_PATH   = ARTIFACT_DIR / "bezel_index.faiss"
DF_PATH      = ARTIFACT_DIR / "bezel_products.parquet"
META_PATH    = ARTIFACT_DIR / "bezel_meta.json"

# Columns the app needs at query time (keep the artifact small + tidy).
KEEP_COLS = [
    "product_name", "category", "about_product", "selling_price",
    "product_url", "image_url", "product_text",
]


def main() -> None:
    api_key  = os.environ.get("OPENAI_API_KEY", "sk-build-only-not-billed")
    csv_path = os.environ.get("PRODUCT_CSV_PATH") or None

    print(f"⚙️  Building Bezel's index — sample_size={SAMPLE_SIZE}")
    print(f"    data source: {csv_path or 'kagglehub auto-download'}")

    # Reuse the real pipeline: this runs load_and_preprocess + CLIP text/image
    # embedding + FAISS fusion, exactly as the app does — just once, offline.
    pipeline = ChatbotPipeline(
        csv_path=csv_path,
        openai_api_key=api_key,
        sample_size=SAMPLE_SIZE,
    )

    n = pipeline.index.ntotal
    dim = pipeline.index.d
    print(f"✅ Indexed {n} products in a {dim}-dim fused CLIP space.")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) FAISS index
    faiss.write_index(pipeline.index, str(INDEX_PATH))

    # 2) Product metadata (only the columns we actually use)
    cols = [c for c in KEEP_COLS if c in pipeline.df.columns]
    pipeline.df[cols].to_parquet(DF_PATH, index=False)

    # 3) Build info
    META_PATH.write_text(json.dumps({
        "bot_name":     "Bezel",
        "clip_model":   "openai/clip-vit-base-patch32",
        "chat_model":   "gpt-4.1-mini",
        "sample_size":  SAMPLE_SIZE,
        "product_count": int(n),
        "embedding_dim": int(dim),
        "columns":      cols,
    }, indent=2))

    print("\n📦 Saved artifacts:")
    for p in (INDEX_PATH, DF_PATH, META_PATH):
        size_kb = p.stat().st_size / 1024
        print(f"    {p.relative_to(HERE)}  ({size_kb:,.1f} KB)")
    print("\n🎉 Done. Commit the artifacts/ folder so the deployed app can load it.")


if __name__ == "__main__":
    main()
