"""
app.py  –  Streamlit UI for "Ask Bezel", the Multimodal Product Chatbot
-----------------------------------------------------------------------
Bezel is a persona-driven shopping assistant built on the same backend:
CLIP (text + image) retrieval over a FAISS index, answers from gpt-4.1-mini.

Tabs
  1. 💬 Ask Bezel   – text + optional image, a "Bezel says" answer + product picks
  2. 📊 Evaluation  – Recall@K benchmark with chart and per-query table

Run
---
  streamlit run app.py

Environment variables
---------------------
  OPENAI_API_KEY          required
  KAGGLE_USERNAME / KEY   for auto-download (or ~/.kaggle/kaggle.json)
  PRODUCT_CSV_PATH        optional – skip Kaggle, use a local CSV
  SAMPLE_SIZE             optional, default 5000
"""

# ── macOS / multiprocessing safety (must precede torch import) ────────────────
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS",        "1")
os.environ.setdefault("MKL_NUM_THREADS",        "1")

import html
import json
import logging
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from chatbot import ChatbotPipeline, EVALUATION_QUERIES

logging.getLogger("transformers").setLevel(logging.ERROR)

# ─────────────────────────────────────────────────────────────────────────────
# Brand
# ─────────────────────────────────────────────────────────────────────────────
BOT_NAME = "Bezel"
INDIGO   = "#5B5BD6"

# ─────────────────────────────────────────────────────────────────────────────
# Prebuilt index artifacts (created by build_index.py)
# ─────────────────────────────────────────────────────────────────────────────
ARTIFACT_DIR = Path(__file__).parent / "artifacts"
INDEX_PATH   = ARTIFACT_DIR / "bezel_index.faiss"
DF_PATH      = ARTIFACT_DIR / "bezel_products.parquet"
META_PATH    = ARTIFACT_DIR / "bezel_meta.json"

try:
    META = json.loads(META_PATH.read_text())
except Exception:
    META = {}
PRODUCT_COUNT = META.get("product_count", "—")


def _catalog_label(n) -> str:
    """Friendly catalog size, e.g. 1,000+ products."""
    if isinstance(n, int) and n >= 1000:
        return f"{(n // 1000) * 1000:,}+ products"
    if isinstance(n, int):
        return f"{n:,} products"
    return "the catalog"


CATALOG_LABEL = _catalog_label(PRODUCT_COUNT)


def get_api_key() -> str:
    """Read the OpenAI key from Streamlit secrets first, then the environment."""
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("OPENAI_API_KEY", "")

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"Ask {BOT_NAME}",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — Lumen / indigo theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
.stApp {{ background:#F7F7FB; }}
.block-container {{ padding-top:3.6rem; max-width:1050px; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background:#EEECFB; }}
section[data-testid="stSidebar"] * {{ color:#2A2640 !important; }}
section[data-testid="stSidebar"] .stTextInput input {{
    background:#FFFFFF; border:1px solid #D9D5F2; border-radius:10px;
}}

/* Hero */
.bz-hero {{ text-align:center; margin:10px 0 18px; }}
.bz-avatar {{
    width:64px; height:64px; border-radius:18px; background:{INDIGO};
    color:#fff; display:flex; align-items:center; justify-content:center;
    font-size:30px; margin:0 auto 10px;
}}
.bz-title {{ font-size:28px; font-weight:800; color:#1E1E2A; line-height:1.1; }}
.bz-title .accent {{ color:{INDIGO}; }}
.bz-tag {{ font-size:14px; color:#6E6E80; margin-top:4px; }}
.bz-disc {{ font-size:12px; color:#A0A0B0; font-style:italic; margin-top:5px; }}

/* Chat bubbles */
.user-bubble {{
    background:{INDIGO}; color:#fff; padding:11px 15px;
    border-radius:16px 16px 4px 16px; margin:8px 0; max-width:78%;
    margin-left:auto; word-wrap:break-word; font-size:14.5px;
}}

/* Bezel answer card */
.bz-answer {{
    background:#fff; border:1px solid #E6E6EF; border-radius:14px;
    padding:15px 17px; margin:8px 0; max-width:90%;
}}
.bz-answer .head {{ display:flex; align-items:center; gap:9px; margin-bottom:8px; }}
.bz-answer .badge {{
    width:28px; height:28px; border-radius:8px; background:{INDIGO}; color:#fff;
    display:flex; align-items:center; justify-content:center; font-size:15px;
}}
.bz-answer .who {{ font-weight:700; font-size:14px; color:#1E1E2A; }}
.bz-answer .grounded {{ font-size:11px; color:#9A9AAB; margin-left:auto; }}
.bz-answer .body {{ font-size:14.5px; line-height:1.65; color:#3A3A48; }}

/* Product picks — single-HTML responsive grid */
.bz-picks-label {{
    font-size:11.5px; color:#8A8A99; font-weight:700; letter-spacing:.04em;
    margin:16px 0 10px;
}}
.bz-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
.bz-card {{
    background:#fff; border:1px solid #E6E6EF; border-radius:14px; padding:13px;
    display:flex; flex-direction:column;
}}
.bz-card-top {{ display:flex; gap:11px; }}
.bz-thumb-box {{
    width:58px; height:58px; flex:0 0 auto; border-radius:10px; overflow:hidden;
    background:#F1F0FB; display:flex; align-items:center; justify-content:center;
    font-size:24px; color:#9A8FE0;
}}
.bz-thumb-box img {{ width:100%; height:100%; object-fit:cover; }}
.bz-card .nm {{ font-weight:700; font-size:13px; color:#1E1E2A; line-height:1.3;
    overflow:hidden; text-overflow:ellipsis; display:-webkit-box;
    -webkit-line-clamp:2; -webkit-box-orient:vertical; }}
.bz-card .cat {{ font-size:11px; color:#8A8A99; margin:3px 0 4px; }}
.bz-card .price {{ font-size:15px; font-weight:800; color:#1E1E2A; }}
.bz-bar-wrap {{ display:flex; align-items:center; gap:8px; margin-top:11px; }}
.bz-bar-bg {{ flex:1; height:6px; background:#EEEEF5; border-radius:4px; overflow:hidden; }}
.bz-bar-fill {{ height:100%; background:{INDIGO}; border-radius:4px; }}
.bz-bar-num {{ font-size:11px; color:#4F46C4; font-weight:700; min-width:32px; text-align:right; }}
.bz-link {{ font-size:11.5px; color:{INDIGO}; text-decoration:none; margin-top:8px;
    display:inline-block; }}

/* Inputs / buttons */
.stTextInput input {{ border-radius:12px !important; border:1.5px solid #E0DEF2 !important;
    height:46px; font-size:15px; }}
/* Primary button (Ask Bezel) — solid indigo */
.stButton button[kind="primary"] {{
    border-radius:12px; font-weight:700; background:{INDIGO}; color:#fff;
    border:none; padding:10px 16px; height:46px;
}}
.stButton button[kind="primary"]:hover {{ background:#4A47C0; color:#fff; }}
/* Secondary buttons (chips + clear) — lighter, clearly distinct from the Ask box */
.stButton button[kind="secondary"] {{
    border-radius:20px; font-weight:500; background:#EEF0FE; color:{INDIGO};
    border:1px solid #E0DEF2; padding:8px 14px; font-size:13.5px;
}}
.stButton button[kind="secondary"]:hover {{
    background:#E2E5FC; color:#3A37B0; border-color:{INDIGO};
}}
/* Camera popover trigger */
div[data-testid="stPopover"] button {{
    height:46px; border-radius:12px; background:#F1F0FB; color:{INDIGO};
    border:1px solid #E0DEF2; font-weight:700;
}}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
for key, default in [
    ("pipeline",      None),
    ("chat_history",  []),
    ("eval_results",  None),
    ("index_built",   False),
    ("uploader_key",  0),      # incremented to programmatically reset the file uploader
    ("pending_image", None),   # (pil_image, filename) held until next send
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────────────────────────────────────────
# Load the prebuilt index at startup (cached across reruns).
# No Kaggle download, no image embedding, no build button — it just loads.
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=f"⏳ Waking up {BOT_NAME}…")
def load_pipeline(api_key: str):
    return ChatbotPipeline.from_prebuilt(INDEX_PATH, DF_PATH, api_key)


api_key = get_api_key()

# ── Sidebar — retrieval controls only (no key, no data source) ───────────────
with st.sidebar:
    st.markdown(f"## 🤖 Ask {BOT_NAME}")
    st.caption("CLIP ViT-B/32 (text + image) · GPT-4.1-mini")
    st.markdown("---")
    st.markdown("#### ⚙️ Controls")
    top_k            = st.slider("Top-K retrieved products", 1, 10, 5)
    max_products_ctx = st.slider("Products passed to LLM", 1, 5, 3)

# ── Resolve the pipeline ──────────────────────────────────────────────────────
if not api_key:
    st.error(
        "⚠️ No OpenAI key configured. Add `OPENAI_API_KEY` to "
        "`.streamlit/secrets.toml` (locally) or the Streamlit Cloud Secrets panel."
    )
    st.stop()

if not INDEX_PATH.exists():
    st.error(
        "⚠️ Prebuilt index not found. Run `python build_index.py` to create "
        "`artifacts/bezel_index.faiss` first."
    )
    st.stop()

try:
    st.session_state.pipeline    = load_pipeline(api_key)
    st.session_state.index_built = True
except Exception as exc:
    st.error(f"Failed to load the index: {exc}")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _process_query(user_text: str, pil_image, image_name) -> None:
    """Append the user turn, run the pipeline, append Bezel's reply."""
    st.session_state.chat_history.append({
        "role": "user", "content": user_text, "image_name": image_name,
    })
    st.session_state.pending_image = None
    st.session_state.uploader_key += 1

    with st.spinner(f"🔍 {BOT_NAME} is searching the catalog…"):
        try:
            answer, retrieved = st.session_state.pipeline.chat(
                query        = user_text or None,
                image        = pil_image,
                top_k        = top_k,
                max_products = max_products_ctx,
            )
            st.session_state.chat_history.append({
                "role": "assistant", "content": answer, "retrieved": retrieved,
            })
        except Exception as exc:
            st.session_state.chat_history.append({
                "role": "assistant", "content": f"⚠️ Error: {exc}", "retrieved": None,
            })


def _render_picks(retrieved_df: pd.DataFrame) -> None:
    """Render the whole product grid as one self-contained HTML block."""
    if retrieved_df is None or retrieved_df.empty:
        return

    # Scale match bars relative to the best score in this result set.
    scores = retrieved_df.get("score")
    max_score = float(scores.max()) if scores is not None and len(scores) else 1.0
    if max_score <= 0:
        max_score = 1.0

    cards = []
    for row in retrieved_df.to_dict("records"):
        name     = html.escape(str(row.get("product_name", "Unknown product")))
        price    = html.escape(str(row.get("selling_price", "N/A")))
        category = html.escape(str(row.get("category", ""))[:60])
        url      = html.escape(str(row.get("product_url", "")))
        img_url  = html.escape(str(row.get("image_url", "")))
        score    = float(row.get("score", 0.0) or 0.0)
        pct      = max(4, min(100, round(score / max_score * 100)))

        thumb = (f"<img src='{img_url}' alt='' loading='lazy'>"
                 if img_url and img_url != "nan" else "🖼️")
        link  = (f"<a class='bz-link' href='{url}' target='_blank'>🔗 View on Amazon</a>"
                 if url and url != "nan" else "")
        cards.append(f"""
        <div class="bz-card">
            <div class="bz-card-top">
                <div class="bz-thumb-box">{thumb}</div>
                <div>
                    <div class="nm">{name}</div>
                    <div class="cat">{category}</div>
                    <div class="price">{price}</div>
                </div>
            </div>
            <div class="bz-bar-wrap">
                <div class="bz-bar-bg"><div class="bz-bar-fill" style="width:{pct}%"></div></div>
                <span class="bz-bar-num">{pct}%</span>
            </div>
            {link}
        </div>""")

    st.markdown(
        f"<div class='bz-picks-label'>🛍️ {BOT_NAME.upper()}'S TOP PICKS</div>"
        f"<div class='bz-grid'>{''.join(cards)}</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Hero
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="bz-hero">
        <div class="bz-avatar">🤖</div>
        <div class="bz-title">Ask <span class="accent">{BOT_NAME}</span></div>
        <div class="bz-tag">Your slightly-too-confident AI shopping expert.</div>
        <div class="bz-disc">Not affiliated with any actual billionaire.
            Sees pictures, reads minds (sort of).</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat = st.container()


# ══════════════════════════════════════════════════════════════════════════════
# ASK BEZEL
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    # ══ SEARCH BAR (always on top — never scroll to ask) ══════════════════════
    col_query, col_cam, col_send = st.columns([7, 1, 1.7])

    with col_query:
        user_text = st.text_input(
            "Ask Bezel…",
            key="user_input",
            placeholder="e.g. What's the best Bluetooth speaker under $50?",
            label_visibility="collapsed",
        )

    with col_cam:
        with st.popover("📷", help=f"Show {BOT_NAME} a product image", use_container_width=True):
            raw_upload = st.file_uploader(
                "Upload a product image",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"uploader_{st.session_state.uploader_key}",
            )
            if raw_upload is not None:
                pil_img = Image.open(raw_upload).convert("RGB")
                if (st.session_state.pending_image is None
                        or st.session_state.pending_image[1] != raw_upload.name):
                    st.session_state.pending_image = (pil_img, raw_upload.name)
                    st.rerun()

    with col_send:
        send_btn = st.button(f"Ask {BOT_NAME}", type="primary", use_container_width=True)

    # Example chips (pills) inline with a "Try:" label, vertically centered
    chip_label, *chip_cols = st.columns(
        [0.6, 1.6, 1.5, 1.2, 2], vertical_alignment="center"
    )
    chip_label.markdown(
        "<div style='color:#9A9AAB;font-size:14px;'>Try:</div>",
        unsafe_allow_html=True,
    )
    EXAMPLES = ["fitness tracker watch", "science kit for kids", "surprise me"]
    chip_queries = {"surprise me": "surprise me with a cool gadget under $40"}
    for c, example in zip(chip_cols, EXAMPLES):
        if c.button(example, key=f"chip_{example}", type="secondary",
                    use_container_width=True):
            _process_query(chip_queries.get(example, example), None, None)
            st.rerun()

    # Staged image preview (shows the photo Bezel will look at next)
    if st.session_state.pending_image is not None:
        pil_preview, img_name = st.session_state.pending_image
        prev_col, btn_col = st.columns([6, 1])
        with prev_col:
            st.image(pil_preview, width=110,
                     caption=f"📷 {img_name} — attached to your next question")
        with btn_col:
            if st.button("✕ Remove", key="remove_image"):
                st.session_state.pending_image = None
                st.session_state.uploader_key += 1
                st.rerun()

    # ── Handle send ───────────────────────────────────────────────────────────
    has_image = st.session_state.pending_image is not None
    if send_btn and (user_text.strip() or has_image):
        pil_image, image_name = (
            st.session_state.pending_image if has_image else (None, None)
        )
        _process_query(user_text.strip(), pil_image, image_name)
        st.rerun()

    # ══ RESULTS (below the bar, newest first → no scrolling) ══════════════════
    hist = st.session_state.chat_history
    if hist:
        if st.button("🗑️ Clear conversation", type="secondary"):
            st.session_state.chat_history = []
            st.rerun()

        pairs = [
            (hist[i], hist[i + 1])
            for i in range(0, len(hist) - 1, 2)
            if hist[i]["role"] == "user" and hist[i + 1]["role"] == "assistant"
        ]
        for user_msg, asst in reversed(pairs):
            img_label = (
                f"📷 <em>{html.escape(str(user_msg['image_name']))}</em><br>"
                if user_msg.get("image_name") else ""
            )
            st.markdown(
                f'<div class="user-bubble">{img_label}{html.escape(user_msg["content"])}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""<div class="bz-answer">
                    <div class="head">
                        <span class="badge">🤖</span>
                        <span class="who">{BOT_NAME} says</span>
                        <span class="grounded">grounded in {CATALOG_LABEL}</span>
                    </div>
                    <div class="body">

{asst["content"]}
</div></div>""",
                unsafe_allow_html=True,
            )
            _render_picks(asst.get("retrieved"))
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    else:
        st.caption(f"Ask {BOT_NAME} a question above, or tap a suggestion to begin.")
