# product_assistant

# 🤖 Ask Bezel — Multimodal Product Chatbot

> *Your slightly-too-confident AI shopping expert.*
> Not affiliated with any actual billionaire. Sees pictures, reads minds (sort of).

**Ask Bezel** is a multimodal Retrieval-Augmented Generation (RAG) shopping assistant.
Ask in words, drop in a product photo, or both — Bezel searches a catalog of
**1,000+ Amazon products** and returns a grounded answer plus the best-matching
products with live match scores.

Built with **CLIP** (text + image embeddings), **FAISS** (vector search), and
**OpenAI `gpt-4.1-mini`** (grounded answers), deployed on **Streamlit Community Cloud**.

---

## ✨ Features

- **Multimodal search** — query by text, by an uploaded image, or both. Text and
  images live in one shared CLIP space, so a photo and a sentence search the same index.
- **Grounded answers** — every reply is generated *only* from retrieved product data
  (no hallucinated specs), with a link to the product.
- **Live match scores** — each retrieved product shows a relevance bar.
- **Instant startup** — the vector index is **prebuilt and shipped with the app**, so
  there's no dataset download, no image crunching, and no "build" step at runtime.
- **Zero setup for visitors** — no API-key box, no data-source picker. Just type and go.

---

## 🧠 How it works

```
                    ┌─────────────── OFFLINE (once) ───────────────┐
                    │  build_index.py                              │
   Amazon CSV  ───► │  load → CLIP text + image embeddings →       │ ──► artifacts/
   (Kaggle)         │  fuse into one vector → FAISS index          │     (committed)
                    └──────────────────────────────────────────────┘

                    ┌─────────────── ONLINE (per visit) ───────────┐
   user query  ───► │  app.py loads the prebuilt FAISS index,      │ ──► answer +
   (text/image)     │  encodes the query with CLIP, retrieves      │     ranked
                    │  top-K, then gpt-4.1-mini writes a grounded  │     products
                    │  answer from the retrieved products          │
                    └──────────────────────────────────────────────┘
```

The expensive work (downloading images, running CLIP over the whole catalog) happens
**once, offline**, in `build_index.py`. The deployed app only *loads* the finished
index and answers queries — which is what keeps it fast and within Streamlit's
free-tier memory limits.

---

## 📁 Project structure

```
.
├── app.py                  # Streamlit UI — loads the prebuilt index, runs the chat
├── chatbot.py              # Backend: CLIP embeddings, FAISS retrieval, RAG, eval
├── build_index.py          # One-time offline script that builds + saves the index
├── build_index.ipynb       # Notebook version of the build (with a sanity check)
├── requirements.txt        # Pinned dependencies
├── artifacts/              # Prebuilt index (committed so the app has data)
│   ├── bezel_index.faiss        # FAISS index (fused CLIP text+image vectors)
│   ├── bezel_products.parquet   # Product metadata for each indexed row
│   └── bezel_meta.json          # Build info (model, product count, dims)
├── .streamlit/
│   ├── config.toml         # Indigo theme
│   └── secrets.toml         # OPENAI_API_KEY  (GIT-IGNORED — never committed)
└── .gitignore
```

---

## 🚀 Run it locally

**1. Clone & install**

```bash
git clone <your-repo-url>
cd <repo>
pip install -r requirements.txt
```

**2. Add your OpenAI key** to `.streamlit/secrets.toml`:

```toml
OPENAI_API_KEY = "sk-..."
```

> This file is git-ignored. The app reads the key from `st.secrets`, falling back to
> the `OPENAI_API_KEY` environment variable.

**3. Run**

```bash
streamlit run app.py
```

The app loads the committed index in `artifacts/` and is ready immediately — no build step.

---

## 🔁 Rebuilding the index (optional)

The repo ships with a prebuilt index, so you only need this if you want to change the
dataset or the number of products.

```bash
# uses the cached Kaggle dataset, or set PRODUCT_CSV_PATH to a local CSV
export OPENAI_API_KEY=sk-...          # only to construct the pipeline; NOT billed
export BEZEL_SAMPLE_SIZE=1300          # rows to sample (default 500)
python build_index.py
```

This writes fresh artifacts to `artifacts/`. Commit them so the deployed app picks
them up. The build runs entirely on **local CLIP embeddings** — no OpenAI calls, so
this step is **not billed**. (See `build_index.ipynb` for a step-by-step version.)

---

## ☁️ Deploy to Streamlit Community Cloud

1. Push this repo (including `artifacts/`) to a **public GitHub repo**.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → pick the repo,
   branch, and `app.py`.
3. In **Advanced settings → Secrets**, paste:
   ```toml
   OPENAI_API_KEY = "sk-..."
   ```
4. Deploy. Visitors won't see a key box — answers are billed to the account behind
   that key, so set a spending limit in your OpenAI dashboard.

---

## 🛠️ Tech stack

| Layer            | Choice                                                |
|------------------|-------------------------------------------------------|
| Embeddings       | CLIP `openai/clip-vit-base-patch32` (text **and** image) |
| Vector search    | FAISS `IndexFlatIP` (cosine via L2-normalised vectors) |
| Answer model     | OpenAI `gpt-4.1-mini` (RAG, grounded)                 |
| UI               | Streamlit                                             |
| Data             | [Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020) (Kaggle) |

The backend (`chatbot.py`) also includes a **Recall@K** retrieval-evaluation routine
used during development.

---

## ⚠️ Notes & limitations

- Answers are limited to the indexed catalog; Bezel says so honestly when a query
  isn't covered.
- The free Streamlit tier has ~1 GB RAM — the prebuilt-index design is what keeps the
  app inside that budget. Rebuilding with a much larger sample may exceed it.
- Product images are loaded live from their source URLs; a few may occasionally fail to load.

---

## 📚 Acknowledgements

Built as the final project for the University of Chicago MS in Applied Data Science
Generative AI course. Dataset courtesy of PromptCloud via Kaggle.

## 📄 License

MIT
