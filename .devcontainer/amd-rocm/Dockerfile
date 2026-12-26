FROM rocm/pytorch:rocm6.4.3_ubuntu22.04_py3.10_pytorch_release_2.6.0

ENV DEBIAN_FRONTEND=noninteractive
# Override GFX version for RDNA3 (e.g. RX 7900 XTX)
ENV HSA_OVERRIDE_GFX_VERSION=11.0.0
ENV PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN curl -fsSL https://antigravity.google/cli/install.sh | bash
ENV PATH="/root/.local/bin:${PATH}"

# Ensure ROCm torchaudio is available without clobbering the base ROCm PyTorch 2.6.0
RUN python3 -c "import torchaudio" 2>/dev/null || \
    uv pip install --system --no-cache --no-deps \
    --index-url https://download.pytorch.org/whl/rocm6.4 \
    "torchaudio==2.6.0"

# Pin existing ROCm torch/torchvision/torchaudio via constraints so uv never replaces them with CUDA wheels.
# Keep transformers<5, diffusers<0.37, torchcodec 0.2.x (ABI match for PyTorch 2.6), and numpy<2.3.
RUN python3 -c "import torch, torchvision, torchaudio; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\ntorchaudio=={torchaudio.__version__}')" > /tmp/rocm-constraints.txt \
    && uv pip install --system --no-cache -c /tmp/rocm-constraints.txt \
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
    && rm -f /tmp/rocm-constraints.txt \
    && python3 -c "import torch, voxcpm, gradio, cv2; assert torch.version.hip is not None, 'ROCm PyTorch was overwritten!'"
