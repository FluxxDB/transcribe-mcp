# Whisper on AMD Radeon (gfx110X) under WSL2. Versions are the ones measured on the RX 7900 GRE.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# PyTorch for ROCm 7.13 from AMD's wheel index; the ROCm runtime comes along as pip packages.
RUN pip install --no-cache-dir --index-url https://repo.amd.com/rocm/whl/gfx110X-all/ torch==2.11.0

RUN pip install --no-cache-dir transformers==5.22.1 accelerate==1.15.0 numpy==2.5.4 \
    && pip install --no-cache-dir --no-deps silero-vad==6.2.3

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . \
    && pip install --no-cache-dir "mcp>=1.29,<2" "uvicorn>=0.30"

ENV PYTHONUNBUFFERED=1
EXPOSE 8765
CMD ["python", "-m", "transcribe_mcp"]
