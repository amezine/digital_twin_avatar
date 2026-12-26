FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN curl -fsSL https://antigravity.google/cli/install.sh | bash

RUN uv venv --python 3.11 /opt/venv
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:/root/.local/bin:${PATH}"

# Install PyTorch 2.6.0 (CUDA 12.4) required by VoxCPM2 and EchoMimicV3
RUN uv pip install --no-cache \
    --index-url https://download.pytorch.org/whl/cu124 \
    "torch==2.6.0" \
    "torchvision==0.21.0" \
    "torchaudio==2.6.0"

# Pin installed CUDA 12.4 PyTorch packages via constraints so downstream installs never replace them.
# Keep transformers<5, diffusers<0.37, torchcodec 0.2.x (ABI match for PyTorch 2.6), and numpy<2.3.
RUN python -c "import torch, torchvision, torchaudio; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\ntorchaudio=={torchaudio.__version__}')" > /tmp/cuda-constraints.txt \
    && uv pip install --no-cache -c /tmp/cuda-constraints.txt \
    voxcpm \
    huggingface-hub \
    "diffusers>=0.30.1,<0.37" \
    "transformers>=4.46.2,<5" \
    "torchcodec>=0.2,<0.3" \
    "numpy<2.3" \
    "accelerate>=0.25.0" \
    safetensors \
    einops \
    opencv-python-headless \
    soundfile \
    librosa \
    pyloudnorm \
    omegaconf \
    "moviepy==2.2.1" \
    "imageio[ffmpeg]" \
    "imageio[pyav]" \
    decord \
    timm \
    tomesd \
    torchdiffeq \
    torchsde \
    scikit-image \
    albumentations \
    ftfy \
    func_timeout \
    SentencePiece \
    beautifulsoup4 \
    Pillow \
    onnxruntime \
    pytest \
    ruff \
    && rm -f /tmp/cuda-constraints.txt \
    && python -c "import torch, voxcpm, gradio, cv2; assert (torch.version.cuda or '').startswith('12.4'), f'Unexpected CUDA build: {torch.version.cuda}'"
