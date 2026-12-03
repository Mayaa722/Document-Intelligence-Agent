# Streamlit app image. Qwen runs in the separate ollama service.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU build of torch: the default Linux one adds several GB of GPU files we do not use.
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home app && mkdir chroma_db && chown app chroma_db
USER app

# Download MiniLM now (pinned in retrieval.py), so the app starts without internet.
COPY chunking.py diagram_evidence.py pdf_processing.py prepare_chunks.py retrieval.py ./
RUN python -c "from sentence_transformers import SentenceTransformer; from tokenizers import Tokenizer; import prepare_chunks, retrieval; SentenceTransformer(retrieval.EMBEDDING_MODEL, revision=retrieval.MODEL_REVISION, device='cpu'); Tokenizer.from_pretrained(prepare_chunks.TOKENIZER_MODEL)"
ENV HF_HUB_OFFLINE=1

COPY . .

EXPOSE 8501
HEALTHCHECK --start-period=60s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
