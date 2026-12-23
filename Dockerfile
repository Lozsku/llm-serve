# llm-serve on a CPU. The model is not in the image: mount a folder with its three files at /model (deploy/up.sh does this).
FROM python:3.12-slim
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir fastapi==0.168.4 uvicorn==0.58.0 safetensors==0.8.0 huggingface-hub==2.8.0 tokenizers==0.23.3 numpy==2.5.5
WORKDIR /app
COPY model.py engine.py metrics.py server.py ./
ENV MODEL_DIR=/model HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER 1000
ENTRYPOINT ["python", "server.py", "--host", "0.0.0.0"]
