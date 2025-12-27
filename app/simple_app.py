# streamlit_app.py
"""
CorpCompass — Modular Streamlit app with robust adapters for Groq, Ollama, and Google (Gemini/Bison).
Features:
- Chroma persistent vector store
- CSV batched ingestion with progress
- Ollama/Groq/Google adapters with improved error handling + model validation
- Conversational RAG, persistent history, admin tools
"""
import os
import uuid
import json
import time
from typing import List, Dict, Any, Optional, Iterator

import streamlit as st
import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer
import requests
from dotenv import load_dotenv
from pathlib import Path
import google.generativeai as genai
load_dotenv()

# -----------------------------
# Configuration & env
# -----------------------------
DATA_PARQUET = "data/canonical_companies.parquet"
COLLECTION_NAME = "companies"
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", ".chroma_simple")
HISTORY_FILE = os.path.join(PERSIST_DIR, "history.json")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama2")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")

PROMPT_SYSTEM = (
    "You are CorpCompass — an assistant that compares companies based on retrieved company records.\n"
    "Use the retrieved snippets to answer factually. When you mention a fact, cite the company name in brackets.\n"
)

os.makedirs(PERSIST_DIR, exist_ok=True)

# -----------------------------
# Chroma utilities & ingestion
# -----------------------------


def get_chroma_client() -> chromadb.Client:
    os.makedirs(PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=PERSIST_DIR)


def _upsert_batch(col, ids, docs, metadatas, embeddings):
    try:
        col.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)
    except Exception:
        # fallback if collection supports upsert
        col.upsert(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)


def ensure_collection(client: chromadb.Client, recreate_if_missing: bool = False):
    try:
        if recreate_if_missing:
            try:
                client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
        return client.get_collection(COLLECTION_NAME)
    except Exception:
        # create from parquet if exists, otherwise empty collection
        if not os.path.exists(DATA_PARQUET):
            return client.create_collection(COLLECTION_NAME)
        df = pd.read_parquet(DATA_PARQUET)
        texts = df["canonical_doc"].astype(str).tolist()
        ids = df["uid"].astype(str).tolist()
        metadatas: List[Dict[str, Any]] = (
            df[["company_name", "industry", "employee_count", "country", "website"]]
            .fillna("")
            .to_dict(orient="records")
        )
        model = get_embedding_model()
        embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        col = client.create_collection(COLLECTION_NAME)
        batch = 128
        for i in range(0, len(ids), batch):
            _upsert_batch(
                col,
                ids=ids[i : i + batch],
                docs=texts[i : i + batch],
                metadatas=metadatas[i : i + batch],
                embeddings=embeddings[i : i + batch].tolist(),
            )
        return col


@st.cache_resource
def get_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)


def ingest_csv_to_collection(
    col,
    df: pd.DataFrame,
    text_col: str = "canonical_doc",
    id_col: Optional[str] = None,
    metadata_cols: Optional[List[str]] = None,
    embedding_model_name: str = "all-MiniLM-L6-v2",
    progress_callback: Optional[callable] = None,
):
    if text_col not in df.columns:
        raise ValueError(f"text column '{text_col}' not found in uploaded CSV")
    if id_col and id_col not in df.columns:
        raise ValueError(f"id column '{id_col}' not found in uploaded CSV")

    texts = df[text_col].astype(str).tolist()
    if id_col:
        ids = df[id_col].astype(str).tolist()
    else:
        ids = [str(uuid.uuid4()) for _ in range(len(df))]

    if metadata_cols:
        metadatas = df[metadata_cols].fillna("").to_dict(orient="records")
    else:
        md_cols = [c for c in df.columns if c not in {text_col, id_col}]
        metadatas = df[md_cols].fillna("").to_dict(orient="records")

    model = get_embedding_model(embedding_model_name)
    batch = 128
    for i in range(0, len(ids), batch):
        batch_texts = texts[i : i + batch]
        batch_ids = ids[i : i + batch]
        batch_meta = metadatas[i : i + batch]
        embeddings = model.encode(batch_texts, show_progress_bar=False, convert_to_numpy=True)
        _upsert_batch(col, batch_ids, batch_texts, batch_meta, embeddings.tolist())
        if progress_callback:
            progress_callback(min(i + batch, len(ids)), len(ids))


def retrieve(col, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
    res = col.query(query_texts=[query], n_results=top_k)
    docs: List[Dict[str, Any]] = []
    documents = res.get("documents", [[]])[0]
    metadatas = res.get("metadatas", [[]])[0]
    distances = res.get("distances", [[]])[0]
    for doc, meta, score in zip(documents, metadatas, distances):
        docs.append({"doc": doc, "meta": meta, "score": score})
    return docs


def build_prompt(query: str, retrieved_docs: List[Dict[str, Any]], conversation_history: List[Dict[str, str]] = None) -> str:
    ctx_parts = []
    for r in retrieved_docs:
        m = r.get("meta") or {}
        title = m.get("company_name", "<unknown>")
        industry = m.get("industry", "")
        excerpt = r.get("doc") or ""
        ctx_parts.append(f"Company: {title}\nIndustry: {industry}\nExcerpt: {excerpt}\n---\n")
    ctx = "\n".join(ctx_parts)
    hist_text = ""
    if conversation_history:
        for turn in conversation_history[-6:]:
            hist_text += f"User: {turn.get('query')}\nAssistant: {turn.get('answer')}\n"
    prompt = (
        PROMPT_SYSTEM
        + "\nContext:\n"
        + ctx
        + ("\nConversation history:\n" + hist_text if hist_text else "")
        + "\nUser query:\n"
        + query
        + "\nAnswer concisely and list sources (company names).\n"
    )
    return prompt


# -----------------------------
# Groq adapter + helpers
# -----------------------------
def list_groq_models() -> List[str]:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not set.")
    url = "https://api.groq.com/openai/v1/models"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    r = requests.get(url, headers=headers, timeout=30)
    try:
        r.raise_for_status()
    except Exception as e:
        raise RuntimeError(f"Failed to list Groq models: {e}\nResponse body: {r.text}")
    data = r.json()
    model_ids = []
    if isinstance(data, dict) and "data" in data:
        for m in data["data"]:
            model_ids.append(m.get("id") or m.get("model") or json.dumps(m))
    elif isinstance(data, list):
        for m in data:
            model_ids.append(m.get("id") if isinstance(m, dict) else str(m))
    else:
        model_ids.append(str(data))
    return model_ids


def generate_groq(prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in environment.")

    # optional quick check
    try:
        available = list_groq_models()
        if GROQ_MODEL not in available:
            # warn but don't fail; return helpful message listing first models
            print("Warning: GROQ_MODEL not in available models. Examples:", available[:6])
    except Exception as e:
        # not fatal; continue and rely on the error from the generation call to show details
        print("Could not list Groq models:", e)

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": GROQ_MODEL,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": [
            {"role": "system", "content": PROMPT_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }

    r = requests.post(url, headers=headers, json=payload, timeout=120)
    if not r.ok:
        raise RuntimeError(f"Groq request failed: {r.status_code} {r.reason}\nResponse body:\n{r.text}")
    data = r.json()
    try:
        return data["choices"][0]["message"]["content"]
    except Exception:
        return json.dumps(data)


# -----------------------------
# Ollama adapter (robust)
# -----------------------------
import json as _json


def _extract_text_from_obj(obj):
    if not isinstance(obj, dict):
        return None
    for key in ("text", "content", "output", "response", "result", "message"):
        if key in obj and isinstance(obj[key], (str,)):
            return obj[key]
    if "choices" in obj and isinstance(obj["choices"], list) and obj["choices"]:
        c = obj["choices"][0]
        if isinstance(c, dict):
            if "message" in c and isinstance(c["message"], dict) and "content" in c["message"]:
                return c["message"]["content"]
            if "text" in c:
                return c["text"]
    if "candidates" in obj and isinstance(obj["candidates"], list) and obj["candidates"]:
        cand = obj["candidates"][0]
        for k in ("output", "content", "text"):
            if k in cand and isinstance(cand[k], str):
                return cand[k]
    return None


def generate_ollama(prompt: str, temperature: float = 0.2, max_tokens: int = 512, stream: bool = False) -> str:
    url = f"{OLLAMA_URL.rstrip('/')}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    try:
        # If stream=True you may want to use requests.post(stream=True) and iterate.
        r = requests.post(url, json=payload, timeout=120)
    except Exception as e:
        raise RuntimeError(f"Ollama request failed to connect: {e}")

    if not r.ok:
        raise RuntimeError(f"Ollama request failed: {r.status_code} {r.reason}\nResponse body:\n{r.text[:2000]}")

    # Try single JSON parse
    try:
        data = r.json()
        text = _extract_text_from_obj(data)
        if text:
            return text
        return json.dumps(data)
    except _json.JSONDecodeError:
        # handle NDJSON / SSE-like responses: parse per-line
        body = r.text
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        collected = []
        for ln in lines:
            if ln.startswith("data:"):
                ln = ln[len("data:"):].strip()
                if not ln:
                    continue
            try:
                obj = _json.loads(ln)
                t = _extract_text_from_obj(obj)
                if t:
                    collected.append(t)
                else:
                    collected.append(json.dumps(obj))
            except _json.JSONDecodeError:
                collected.append(ln)
        if collected:
            return "\n".join(collected)
        return body
    except Exception as e:
        raise RuntimeError(f"Ollama response parsing failed: {e}\nResponse snippet:\n{r.text[:2000]}")


# -----------------------------
# Google adapter (try library then REST)
# -----------------------------
def generate_google_rest(prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY not set.")
    model_name = GOOGLE_MODEL
    if not model_name.startswith("models/") and not model_name.startswith("projects/"):
        model_name_for_url = f"models/{model_name}"
    else:
        model_name_for_url = model_name
    url = f"https://generativelanguage.googleapis.com/v1beta2/{model_name_for_url}:generate"
    body = {"prompt": {"text": prompt}, "temperature": float(temperature), "maxOutputTokens": int(max_tokens)}
    params = {"key": GOOGLE_API_KEY}
    try:
        r = requests.post(url, params=params, json=body, timeout=120)
        r.raise_for_status()
        data = r.json()
    except requests.exceptions.HTTPError as he:
        # Avoid echoing the raw URL with API key; give actionable guidance instead
        status = getattr(he.response, 'status_code', 'unknown')
        msg = f"Google Generative API request failed with status {status}. "
        msg += "This usually means the selected model is not available to your API key, or the API is not enabled."
        raise RuntimeError(msg)
    except Exception as e:
        raise RuntimeError(f"Google REST request failed: {e}")
    if "candidates" in data and isinstance(data["candidates"], list) and data["candidates"]:
        cand = data["candidates"][0]
        return cand.get("content") or cand.get("output") or json.dumps(cand)
    if "output" in data and isinstance(data["output"], dict):
        return data["output"].get("content") or json.dumps(data["output"])
    return json.dumps(data)


def list_google_models() -> list:
    """List available Google generative models accessible to the provided API key.

    Returns a list of model ids or raises a RuntimeError with a friendly message.
    """
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY not set.")
    url = "https://generativelanguage.googleapis.com/v1beta2/models"
    params = {"key": GOOGLE_API_KEY}
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
    except requests.exceptions.HTTPError as he:
        status = getattr(he.response, 'status_code', 'unknown')
        msg = f"Listing Google models failed with status {status}. Ensure the Generative AI API is enabled and the API key has access."
        raise RuntimeError(msg)
    except Exception as e:
        raise RuntimeError(f"Failed to list Google models: {e}")

    models = []
    if isinstance(data, dict) and "models" in data:
        for m in data.get("models", []):
            if isinstance(m, dict):
                models.append(m.get("name") or m.get("model") or json.dumps(m))
            else:
                models.append(str(m))
    elif isinstance(data, list):
        for m in data:
            models.append(m.get("name") if isinstance(m, dict) else str(m))
    else:
        models.append(str(data))
    return models


def generate_google(prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
    try:
        import google.generativeai as genai

        if not GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY not set.")
        genai.configure(api_key=GOOGLE_API_KEY)
        model = GOOGLE_MODEL if GOOGLE_MODEL.startswith("models/") else f"models/{GOOGLE_MODEL}"
        resp = genai.generate_text(model=model, prompt=prompt, temperature=temperature, max_output_tokens=max_tokens)
        if hasattr(resp, "text"):
            return resp.text
        # try different attributes
        try:
            return resp.candidates[0].content
        except Exception:
            return str(resp)
    except Exception:
        # fallback to REST
        return generate_google_rest(prompt, temperature=temperature, max_tokens=max_tokens)


def generate_text(adapter: str, prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
    adapter = adapter.lower()
    if adapter == "ollama":
        return generate_ollama(prompt, temperature, max_tokens)
    elif adapter == "groq":
        return generate_groq(prompt, temperature, max_tokens)
    elif adapter == "google":
        return generate_google(prompt, temperature, max_tokens)
    else:
        raise ValueError(f"Unknown adapter: {adapter}")


# -----------------------------
# Simple streaming helper (local chunking)
# -----------------------------
def chunk_text_stream(text: str, chunk_size: int = 240) -> Iterator[str]:
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]


# -----------------------------
# History persistence
# -----------------------------
def load_history() -> List[Dict[str, Any]]:
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return []


def save_history(history: List[Dict[str, Any]]):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception:
        st.error("Failed to save history.")


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="CorpCompass — Modular", layout="wide")
if "history" not in st.session_state:
    st.session_state["history"] = load_history()
if "conversation_memory" not in st.session_state:
    st.session_state["conversation_memory"] = []

st.title("📊 CorpCompass — Modular (Groq / Ollama / Google)")

with st.sidebar:
    st.header("Settings & Adapters")
    adapter = st.selectbox("LLM Adapter", ["google", "groq", "ollama"], index=0)
    top_k = st.slider("Retrieval top_k", 1, 12, 6)
    embedding_model = st.selectbox("Embedding model", ["all-MiniLM-L6-v2", "all-mpnet-base-v2"], index=0)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2)
    max_tokens = st.slider("Max tokens", 64, 1024, 512, step=64)
    include_history_in_prompt = st.checkbox("Include previous Q/A in prompt (RAG)", value=True)
    memory_limit = st.slider("History turns to include", 0, 12, 4)

    st.markdown("---")
    st.subheader("Vector store status")
    try:
        client = get_chroma_client()
        col = ensure_collection(client)
        count = len(col.get()["ids"])
        st.success(f"Vector store ready — {count} records indexed")
    except Exception as e:
        col = None
        st.error(f"Vector store not ready: {e}")

    st.markdown("---")
    st.subheader("API keys (read-only)")
    st.text(f"GOOGLE_API_KEY set: {'yes' if GOOGLE_API_KEY else 'no'}")
    st.text(f"GROQ_API_KEY set: {'yes' if GROQ_API_KEY else 'no'}")
    st.text(f"OLLAMA_URL: {OLLAMA_URL if OLLAMA_URL else 'not set'}")

    st.markdown("---")
    st.subheader("Model validation")
    if st.button("List Groq models"):
        try:
            models = list_groq_models()
            st.success("Groq models fetched.")
            st.write(models[:50])
        except Exception as e:
            st.error(f"Could not list Groq models: {e}")

    if st.button("Test Ollama connection"):
        try:
            # quick hello test
            txt = generate_ollama("Hello from CorpCompass (test)", temperature=0.0, max_tokens=16)
            st.success("Ollama responded.")
            st.write(txt)
        except Exception as e:
            st.error(f"Ollama test failed: {e}")

    if st.button("Test Google (generate small)"):
        try:
            txt = generate_google("Hello from CorpCompass (test). Keep it to ~10 words.", temperature=0.0, max_tokens=32)
            st.success("Google responded.")
            st.write(txt)
        except Exception as e:
            st.error(f"Google test failed: {e}")

    if st.button("List Google models"):
        try:
            models = list_google_models()
            st.success("Google models fetched.")
            st.write(models[:50])
        except Exception as e:
            st.error(f"Could not list Google models: {e}")

    st.markdown("---")
    st.subheader("Admin")
    if st.button("Recreate collection from parquet (Delete and recreate)"):
        if col is None:
            st.error("Collection not ready.")
        else:
            try:
                col = ensure_collection(client, recreate_if_missing=True)
                st.success("Collection recreated.")
            except Exception as e:
                st.error(f"Failed: {e}")

    if st.button("Clear persisted history file"):
        try:
            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)
            st.session_state["history"] = []
            st.success("History file removed.")
        except Exception as e:
            st.error(f"Failed to remove history file: {e}")

st.markdown("Ask questions and compare companies. Upload CSVs to index more company docs.")

query = st.text_input("Ask a company comparison question", placeholder='e.g. "Compare ZS vs Indus Insights on analytics hiring"')

# CSV ingestion UI
st.markdown("### CSV ingestion")
uploaded = st.file_uploader("Upload CSV for ingestion (text column required)", type=["csv"])
if uploaded:
    try:
        df_upload = pd.read_csv(uploaded)
        st.write("Preview (first 5 rows):")
        st.dataframe(df_upload.head())
        text_col = st.text_input("Text column name (default 'canonical_doc')", "canonical_doc")
        id_col = st.text_input("Optional id column name (leave blank to generate uids)", "")
        meta_cols_raw = st.text_input("Optional metadata columns (comma-separated). Leave blank to auto-select other columns.", "")
        meta_cols = [c.strip() for c in meta_cols_raw.split(",")] if meta_cols_raw else None

        if st.button("Start batched ingestion"):
            if col is None:
                st.error("Vector store not ready.")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()

                def progress_cb(done, total):
                    progress_bar.progress(int(done / total * 100))
                    status_text.text(f"Ingested {done}/{total} rows...")

                try:
                    ingest_csv_to_collection(
                        col,
                        df_upload,
                        text_col=text_col,
                        id_col=id_col if id_col else None,
                        metadata_cols=meta_cols,
                        embedding_model_name=embedding_model,
                        progress_callback=progress_cb,
                    )
                    progress_bar.progress(100)
                    status_text.text("Ingestion complete.")
                    st.success("CSV ingested.")
                except Exception as e:
                    st.error(f"Ingestion error: {e}")
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")

# Ask / generate
ask_col, clear_col = st.columns([3, 1])
with ask_col:
    ask_clicked = st.button("Ask", type="primary", use_container_width=True)
with clear_col:
    clear_clicked = st.button("Clear history (session)")

if clear_clicked:
    st.session_state["history"] = []
    save_history(st.session_state["history"])
    st.success("History cleared.")

if ask_clicked and query:
    if col is None:
        st.error("Vector store is not ready.")
    else:
        with st.spinner("Retrieving and generating..."):
            try:
                retrieved_docs = retrieve(col, query, top_k=top_k)
                if not retrieved_docs:
                    answer_text = "I couldn't find relevant company data to answer that."
                    sources = []
                else:
                    conv_history = st.session_state["conversation_memory"] if include_history_in_prompt else []
                    prompt = build_prompt(query, retrieved_docs, conversation_history=conv_history[-memory_limit:])
                    try:
                        raw_answer = generate_text(adapter, prompt, temperature=temperature, max_tokens=max_tokens)
                    except Exception as e:
                        raw_answer = f"Generation error from adapter '{adapter}': {e}"
                    # simulated streaming (local chunking)
                    placeholder = st.empty()
                    with placeholder.container():
                        out_box = st.empty()
                        for chunk in chunk_text_stream(str(raw_answer), chunk_size=240):
                            out_box.write(chunk)
                            time.sleep(0.06)
                    answer_text = raw_answer
                    sources = retrieved_docs
            except Exception as e:
                answer_text = f"Error retrieving/generating: {e}"
                sources = []

        item = {"query": query, "answer": answer_text, "sources": sources}
        st.session_state["history"].append(item)
        st.session_state["conversation_memory"].append({"query": query, "answer": answer_text})
        if len(st.session_state["conversation_memory"]) > 200:
            st.session_state["conversation_memory"] = st.session_state["conversation_memory"][-200:]
        save_history(st.session_state["history"])
        st.success("Answer generated and saved to history.")

# show history
st.markdown("---")
st.subheader("Previous questions")
if not st.session_state["history"]:
    st.info("No questions yet.")
else:
    for item in reversed(st.session_state["history"]):
        with st.expander(item["query"], expanded=False):
            st.markdown("**Answer**")
            st.write(item["answer"])
            if item.get("sources"):
                st.markdown("**Sources (retrieved snippets)**")
                for src in item["sources"]:
                    meta = src.get("meta", {})
                    company = meta.get("company_name", "")
                    industry = meta.get("industry", "")
                    website = meta.get("website", "")
                    score = src.get("score")
                    cols = st.columns([3, 2, 2])
                    with cols[0]:
                        st.markdown(f"**{company}**")
                        if website:
                            st.caption(website)
                    with cols[1]:
                        st.caption(industry or "—")
                    with cols[2]:
                        st.caption(f"score: {score:.3f}" if score is not None else "—")
                    st.text(src.get("doc", "")[:400])
                    st.markdown("---")

# admin inspect
st.markdown("---")
st.subheader("Admin — Inspect / Delete Collection Items")
if col is None:
    st.info("Collection not ready.")
else:
    try:
        ids = col.get()["ids"]
        num = len(ids)
        st.write(f"Total records: {num}")
        preview_n = st.slider("Preview first N items", 1, min(100, max(1, num)), 10)
        if st.button("Refresh collection info"):
            col = ensure_collection(client)
        if st.button("Delete selected records"):
            sel_ids_raw = st.text_area("Enter IDs to delete (comma-separated)")
            if sel_ids_raw:
                sel_ids = [s.strip() for s in sel_ids_raw.split(",") if s.strip()]
                try:
                    col.delete(ids=sel_ids)
                    st.success(f"Deleted {len(sel_ids)} ids.")
                except Exception as e:
                    st.error(f"Delete failed: {e}")

        if num > 0:
            get_preview = col.get(ids=ids[:preview_n])
            docs = get_preview.get("documents", [])
            metas = get_preview.get("metadatas", [])
            for i, (d, m) in enumerate(zip(docs, metas)):
                st.markdown(f"**{i+1}. {m.get('company_name', '<unknown>')}** — id: {ids[i]}")
                st.caption(m.get("industry", "—"))
                st.text(d[:400])
                st.markdown("---")
    except Exception as e:
        st.error(f"Admin error: {e}")
