"""
chatbot.py
----------
Core backend for the Multimodal Amazon Product Chatbot.

Pipeline:
  1. Resolve the Amazon product CSV (KaggleHub auto-download by default).
  2. Generate text embeddings  – OpenAI text-embedding-3-small.
  3. Generate image embeddings – CLIP ViT-B/32.
  4. Index both spaces with FAISS (cosine similarity via L2-normalised IP).
  5. Retrieve by text query OR uploaded image.
  6. Generate a grounded answer with GPT-4.1-mini (RAG).
  7. Evaluate retrieval quality with Recall@K.

Environment variables
---------------------
  OPENAI_API_KEY   required
  KAGGLE_USERNAME / KAGGLE_KEY  (or ~/.kaggle/kaggle.json)
  PRODUCT_CSV_PATH optional override to skip Kaggle download
  SAMPLE_SIZE      optional, default 5000

Usage
-----
  from chatbot import ChatbotPipeline
  bot = ChatbotPipeline(openai_api_key="sk-...")
  answer, results = bot.chat("wireless bluetooth speaker")
  answer, results = bot.chat("What is this?", image=pil_image)
  metrics = bot.evaluate()
"""

# ── macOS / multiprocessing safety: must come before torch is imported ───────
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS",        "1")
os.environ.setdefault("MKL_NUM_THREADS",        "1")

import logging
import re
import warnings

warnings.filterwarnings("ignore")

# Silence HuggingFace "slow processor" and other non-critical messages
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.WARNING)

import faiss
import numpy as np
import pandas as pd
import requests
import torch
from io import BytesIO
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor
from openai import OpenAI

# Limit intra-op threads – prevents semaphore leak on macOS under Streamlit
torch.set_num_threads(1)

log = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAMPLE_SIZE       = int(os.getenv("SAMPLE_SIZE", 5000))
KAGGLE_DATASET    = "promptcloud/amazon-product-dataset-2020"
KAGGLE_CSV_RELPATH = (
    "home/sdf/"
    "marketing_sample_for_amazon_com-ecommerce__20200101_20200131__10k_data.csv"
)
CLIP_MODEL_NAME    = "openai/clip-vit-base-patch32"
OPENAI_EMBED_MODEL = "text-embedding-3-small"
OPENAI_CHAT_MODEL  = "gpt-4.1-mini"

SYSTEM_PROMPT = """
You are a knowledgeable shopping assistant with access to a product catalogue.
Answer the user's question using ONLY the product information provided in the context.

Guidelines:
- For feature/spec questions ("What are the features of X?"): list key features using bullet points.
- For comparison questions ("Compare X and Y"): use a structured side-by-side format.
- For recommendation questions ("What's the best X for Y?"): recommend with name, price, and reasoning.
- For general queries: give a concise, helpful answer grounded in the product data.
- For product identification questions ("What product is this?"): identify the most relevant product
  with its name and briefly explain its usage.
- For product image requests: briefly describe the product and mention key features.
- Always mention product name and price when relevant.
- If the context does not contain enough information, say so honestly.
- Do NOT invent specifications or features not present in the context.
""".strip()

EVALUATION_QUERIES = [
    {"query": "wireless bluetooth speaker",   "expected_keyword": "speaker"},
    {"query": "skateboard for outdoor riding", "expected_keyword": "skate"},
    {"query": "fitness activity tracker watch","expected_keyword": "fitness"},
    {"query": "kitchen mixer for baking",      "expected_keyword": "mixer"},
    {"query": "science kit for children",      "expected_keyword": "science"},
]


# ---------------------------------------------------------------------------
# Kaggle dataset resolution
# ---------------------------------------------------------------------------

def resolve_csv_path(csv_path: str | None = None) -> str:
    """
    Return the CSV path, downloading from Kaggle if not available locally.

    Priority:
      1. csv_path argument (if the file exists)
      2. PRODUCT_CSV_PATH environment variable
      3. kagglehub auto-download
    """
    if csv_path and os.path.exists(csv_path):
        return csv_path

    env_path = os.environ.get("PRODUCT_CSV_PATH", "")
    if env_path and os.path.exists(env_path):
        return env_path

    try:
        import kagglehub  # type: ignore
        log.info("Downloading dataset from Kaggle: %s", KAGGLE_DATASET)
        root = kagglehub.dataset_download(KAGGLE_DATASET)
        log.info("Dataset cached at: %s", root)

        candidate = os.path.join(root, KAGGLE_CSV_RELPATH)
        if os.path.exists(candidate):
            return candidate

        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                if fname.endswith(".csv"):
                    found = os.path.join(dirpath, fname)
                    log.info("Using CSV: %s", found)
                    return found

        raise FileNotFoundError(f"No CSV found under: {root}")

    except ImportError:
        raise ImportError(
            "kagglehub is not installed. Run:  pip install kagglehub\n"
            "Or set PRODUCT_CSV_PATH to your local CSV."
        ) from None


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _clean_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = text.replace("&#124;", " | ").replace("&amp;", "&").replace("|", ". ")
    return re.sub(r"\s+", " ", text).strip()


def _build_product_text(row: pd.Series) -> str:
    parts = []
    if pd.notna(row.get("product_name")):
        parts.append(f"Product: {row['product_name']}")
    if pd.notna(row.get("category")):
        parts.append(f"Category: {row['category']}")
    if pd.notna(row.get("about_product")):
        parts.append(f"Description: {str(row['about_product'])[:500]}")
    return " ".join(parts)


def _extract_first_image_url(image_field) -> str | None:
    if pd.isna(image_field):
        return None
    urls = [
        u.strip()
        for u in str(image_field).replace("&#124;", "|").split("|")
        if u.strip().startswith("http") and "transparent-pixel" not in u
    ]
    return urls[0] if urls else None


def _load_image_from_url(url: str, timeout: int = 10) -> Image.Image | None:
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    except Exception:
        return None


def load_and_preprocess(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = (
        df.columns.str.strip().str.lower()
        .str.replace(" ", "_").str.replace("-", "_")
    )
    df = df.dropna(axis=1, how="all")

    core_cols = [
        "uniq_id", "product_name", "category", "selling_price",
        "about_product", "product_specification", "technical_details",
        "image", "product_url",
    ]
    product_df = df[[c for c in core_cols if c in df.columns]].copy()

    for col in ["product_name", "category", "about_product",
                "selling_price", "product_specification", "technical_details"]:
        if col in product_df.columns:
            product_df[col] = product_df[col].apply(_clean_text)

    product_df["product_text"] = product_df.apply(_build_product_text, axis=1)
    product_df["image_url"]    = product_df["image"].apply(_extract_first_image_url)

    usable = product_df[
        (product_df["product_text"].str.len() > 50) &
        (product_df["image_url"].notna())
    ].copy()
    return usable.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Embedding engine
# ---------------------------------------------------------------------------

class EmbeddingEngine:
    """OpenAI text embeddings + CLIP image embeddings."""

    def __init__(self, openai_api_key: str):
        self.client = OpenAI(api_key=openai_api_key)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        log.info("Loading CLIP (%s) on %s …", CLIP_MODEL_NAME, self.device)
        self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained(
            CLIP_MODEL_NAME, use_fast=True
        )
        self.clip_model.eval()
        log.info("CLIP ready.")

    # ── text (CLIP text encoder) ──────────────────────────────────────────
    # Uses CLIP's text encoder so text and image embeddings share the same
    # 512-dim space, enabling true cross-modal retrieval as required by the
    # project spec.  Note: CLIP truncates at 77 tokens.

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        all_emb: list[np.ndarray] = []
        for i in tqdm(range(0, len(texts), batch_size),
                      desc="Text embeddings", leave=False):
            batch = texts[i : i + batch_size]
            inputs = self.clip_processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(self.device)
            with torch.no_grad():
                features = self.clip_model.get_text_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
            all_emb.append(features.cpu().numpy().astype("float32"))
        return np.vstack(all_emb)

    def embed_query(self, query: str) -> np.ndarray:
        inputs = self.clip_processor(
            text=[query],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self.device)
        with torch.no_grad():
            features = self.clip_model.get_text_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype("float32").reshape(1, -1)

    # ── image (CLIP) ──────────────────────────────────────────────────────

    def _clip_embed(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self.clip_processor(
            images=images, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            out      = self.clip_model.vision_model(pixel_values=inputs["pixel_values"])
            features = self.clip_model.visual_projection(out.pooler_output)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype("float32")

    def embed_image_urls(
        self, urls: list[str], batch_size: int = 16
    ) -> tuple[np.ndarray, list[int]]:
        all_emb: list[np.ndarray] = []
        valid_idx: list[int]      = []

        for i in tqdm(range(0, len(urls), batch_size),
                      desc="Image embeddings", leave=False):
            images, idxs = [], []
            for j, url in enumerate(urls[i : i + batch_size]):
                img = _load_image_from_url(url)
                if img is not None:
                    images.append(img)
                    idxs.append(i + j)
            if not images:
                continue
            all_emb.append(self._clip_embed(images))
            valid_idx.extend(idxs)

        if not all_emb:
            return np.array([]), []
        return np.vstack(all_emb), valid_idx

    def embed_pil_image(self, image: Image.Image) -> np.ndarray:
        return self._clip_embed([image])


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

class ChatbotPipeline:
    """
    End-to-end multimodal product chatbot.

    Parameters
    ----------
    csv_path : str | None
        Path to the Amazon CSV.  None → auto-download via kagglehub.
    openai_api_key : str | None
        Defaults to the OPENAI_API_KEY env var.
    sample_size : int
        Rows to embed (default: SAMPLE_SIZE env var or 5000).
    """

    def __init__(
        self,
        csv_path: str | None = None,
        openai_api_key: str | None = None,
        sample_size: int = SAMPLE_SIZE,
    ):
        api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "Provide openai_api_key or set the OPENAI_API_KEY env var."
            )

        self.engine        = EmbeddingEngine(api_key)
        self.openai_client = self.engine.client
        self.df            = None
        self.index         = None   # unified CLIP embedding index (text + image)

        resolved = resolve_csv_path(csv_path)
        self._build(resolved, sample_size)

    # ── load a pre-built index (deployment path) ──────────────────────────
    @classmethod
    def from_prebuilt(cls, index_path, df_path, openai_api_key: str | None = None):
        """
        Construct a pipeline from artifacts saved by build_index.py, skipping
        the heavy build entirely. CLIP is still loaded (needed to encode live
        text/image queries), but no dataset download or image embedding runs.
        """
        api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "Provide openai_api_key or set the OPENAI_API_KEY env var."
            )

        self = cls.__new__(cls)                 # bypass __init__/_build
        self.engine        = EmbeddingEngine(api_key)
        self.openai_client = self.engine.client
        self.index         = faiss.read_index(str(index_path))
        self.df            = pd.read_parquet(df_path)
        log.info("Loaded prebuilt index — %d products", self.index.ntotal)
        return self

    # ── index construction ────────────────────────────────────────────────

    def _build(self, csv_path: str, sample_size: int) -> None:
        log.info("Loading & preprocessing data …")
        usable = load_and_preprocess(csv_path)

        work_df = usable.sample(
            n=min(sample_size, len(usable)), random_state=42
        ).reset_index(drop=True)
        log.info("Sample: %d rows", len(work_df))

        text_emb = self.engine.embed_texts(work_df["product_text"].tolist())

        img_emb, valid_idx = self.engine.embed_image_urls(
            work_df["image_url"].tolist()
        )

        self.df        = work_df.iloc[valid_idx].reset_index(drop=True)
        valid_text_emb = text_emb[valid_idx]
        log.info("Valid rows after image filter: %d", len(self.df))

        # ── Fuse text + image into one shared CLIP embedding space ────────
        # Both encoders output 512-dim unit vectors in the same CLIP space,
        # so averaging them produces a single representation per product that
        # captures both visual and textual signals.  One unified index means
        # a text query and an image query both search the same space →
        # true cross-modal retrieval.
        fused_emb = (valid_text_emb + img_emb) / 2.0
        faiss.normalize_L2(fused_emb)

        self.index = faiss.IndexFlatIP(fused_emb.shape[1])   # 512-dim
        self.index.add(fused_emb)

        log.info("FAISS unified index ready — %d products", self.index.ntotal)

    # ── retrieval ─────────────────────────────────────────────────────────

    def _result_cols(self) -> list[str]:
        want = ["product_name", "category", "about_product",
                "selling_price", "product_url", "image_url", "score"]
        return [c for c in want if c in self.df.columns]

    def _select_cols(self, res: pd.DataFrame) -> list[str]:
        # Keep the wanted display columns plus the per-row score we just added.
        cols = self._result_cols()
        if "score" in res.columns and "score" not in cols:
            cols = cols + ["score"]
        return cols

    def retrieve_by_text(self, query: str, top_k: int = 5) -> pd.DataFrame:
        q = self.engine.embed_query(query)
        faiss.normalize_L2(q)
        scores, idx = self.index.search(q, top_k)
        res = self.df.iloc[idx[0]].copy()
        res["score"] = scores[0]
        return res[self._select_cols(res)]

    def retrieve_by_image(self, image: Image.Image, top_k: int = 5) -> pd.DataFrame:
        q = self.engine.embed_pil_image(image)
        faiss.normalize_L2(q)
        scores, idx = self.index.search(q, top_k)
        res = self.df.iloc[idx[0]].copy()
        res["score"] = scores[0]
        return res[self._select_cols(res)]

    # ── context builder ───────────────────────────────────────────────────

    @staticmethod
    def _build_context(df: pd.DataFrame, max_products: int = 3) -> str:
        blocks = []
        for i, (_, row) in enumerate(df.head(max_products).iterrows(), start=1):
            blocks.append(
                f"Product {i}\n"
                f"Name: {row.get('product_name','N/A')}\n"
                f"Category: {row.get('category','N/A')}\n"
                f"Price: {row.get('selling_price','N/A')}\n\n"
                f"Description:\n{row.get('about_product','N/A')}\n\n"
                f"Product URL:\n{row.get('product_url','N/A')}"
            )
        return "\n\n".join(blocks)

    # ── RAG ───────────────────────────────────────────────────────────────

    def chat(
        self,
        query: str | None = None,
        image: Image.Image | None = None,
        top_k: int = 5,
        max_products: int = 3,
    ) -> tuple[str, pd.DataFrame]:
        """Return (answer, retrieved_df)."""
        if image is not None:
            retrieved = self.retrieve_by_image(image, top_k=top_k)
            if not query or not query.strip():
                query = "Identify this product and describe its features and usage."
        else:
            if not query or not query.strip():
                raise ValueError("Provide a text query or an image.")
            retrieved = self.retrieve_by_text(query, top_k=top_k)

        context = self._build_context(retrieved, max_products)
        resp = self.openai_client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"User Question:\n{query}\n\n"
                        f"Retrieved Product Information:\n{context}\n\n"
                        "Answer using ONLY the retrieved product information."
                    ),
                },
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content, retrieved

    # ── evaluation ────────────────────────────────────────────────────────

    def evaluate(
        self,
        eval_queries: list[dict] | None = None,
        k_values: list[int] | None = None,
    ) -> dict[str, float]:
        """Compute Recall@K.  Returns {"Recall@1": 0.6, "Recall@5": 0.8, …}."""
        queries = eval_queries or EVALUATION_QUERIES
        ks      = k_values or [1, 5, 10]
        out     = {}
        for k in ks:
            hits = 0
            for item in queries:
                kw      = item["expected_keyword"].lower()
                results = self.retrieve_by_text(item["query"], top_k=k)
                names   = results["product_name"].fillna("").str.lower().tolist()
                if any(kw in n for n in names):
                    hits += 1
            out[f"Recall@{k}"] = round(hits / len(queries), 4)
        return out
