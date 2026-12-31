# Dockerfile for deploying NoteWise Study Assistant to Hugging Face Spaces (Docker SDK)
FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the local CPU embedding model during image build for fast cold starts.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application code and sample study PDFs.
COPY . .

# Ensure sample docs exist (regenerated only if missing).
RUN if [ ! -f sample_docs/Machine_Learning_Basics.pdf ]; then python generate_sample_docs.py; fi

# Hugging Face Spaces expects port 7860.
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
EXPOSE 7860

CMD ["python", "app.py"]
