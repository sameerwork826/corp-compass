# CorpCompass — Local Build (Full)

This repo runs locally and supports three LLM backends: **Ollama** (local), **Groq** (cloud), and **Google Generative AI** (cloud).
It uses LangChain-style orchestration, ChromaDB for vector store, sentence-transformers for embeddings, and Streamlit for the UI.

## Quickstart (minimal, works offline)
1. Install Python 3.9+ and create a virtual env:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # or .\.venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

2. Prepare demo data (already included): `data/companies_sample.csv`.

3. Create canonical parquet:
   ```bash
   python data/prepare_data.py --input data/companies_sample.csv --out data/canonical_companies.parquet
   ```

4. Create embeddings & ingest into Chroma:
   ```bash
   python src/chroma_ingest.py --input data/canonical_companies.parquet
   ```

5. Start Streamlit app:
   ```bash
   streamlit run app/streamlit_app.py
   ```

## Notes
- Ollama: for local LLM inference, install Ollama and run a compatible model (see https://ollama.com). The code assumes an Ollama HTTP endpoint at http://localhost:11434 and environment variable `OLLAMA_MODEL` set to the model name.
- Groq & Google adapters require API keys; set them in environment variables `GROQ_API_KEY`, `GROQ_MODEL`, `GOOGLE_API_KEY`, `GOOGLE_MODEL`.
- The included demo uses a small sample dataset so you can run everything locally without big downloads.

If you want me to prepare an environment file (`.env`) or switch to a specific LLM adapter in the UI by default, tell me and I'll update the files.
