# NVIDIA TensorRT-LLM Deployment (High Optimization)

This folder contains a **Docker Compose setup** for serving LLMs with **NVIDIA TensorRT-LLM**, a highly optimized inference stack that compiles models with TensorRT for maximum throughput and latency on NVIDIA GPUs.

**Why TensorRT-LLM:**
- **Peak performance**: TensorRT compilation and kernel fusion tuned for NVIDIA GPUs (A100, H100, etc.).
- **FP8 / quantization**: First-class support for FP8 and other quantized checkpoints (e.g. [NVIDIA Model Optimizer](https://huggingface.co/collections/nvidia/inference-optimized-checkpoints-with-model-optimizer)).
- **OpenAI-compatible API**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, plus `/health` and `/metrics`.
- **Multi-GPU**: Tensor parallelism (`--tp_size`) and pipeline parallelism (`--pp_size`) for large models.

This stack is **NVIDIA GPU only**. For CPU-only or non-NVIDIA environments, use the `llama_cpp` deployment in this repo.

---

## 1. Files

- **`docker-compose.gpu.yml`**: Single-node TensorRT-LLM server using the official NGC image:
  - Image: `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc6`
  - Exposes OpenAI-compatible API on port `8000` by default.

---

## 2. Requirements & Setup

### Host requirements

- **OS**: Linux (recommended); NVIDIA container stack is primarily supported on Linux.
- **NVIDIA GPU**: Ampere or newer (e.g. A10, A100, L4, H100) for best support; see [NVIDIA TensorRT-LLM docs](https://nvidia.github.io/TensorRT-LLM/) for compatibility.
- **NVIDIA Driver**: Version compatible with the CUDA version inside the container (see [NGC container release notes](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release)).
- **Docker**: 19.03+ with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed so that `docker run --gpus all` works.
- **NVIDIA NGC account**: Required to pull `nvcr.io/nvidia/tensorrt-llm/release:*`. Sign up at [NGC](https://ngc.nvidia.com/) and run:
  ```bash
  docker login nvcr.io
  # Use your NGC API key as password.
  ```

### Optional: Hugging Face token

For gated or private models, set `HF_TOKEN` (and mount HF cache if needed):

```bash
export HF_TOKEN="hf_..."
export HF_CACHE_DIR="/opt/hf-cache"
mkdir -p "${HF_CACHE_DIR}"
```

---

## 3. Quickstart (single GPU)

From the repository root:

```bash
cd LLM_Deployments/tensorrt_llm

# Login to NGC (one-time)
docker login nvcr.io

# Default model: TinyLlama (small, fast to pull)
export TRTLLM_MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
export TRTLLM_PORT=8000
export TRTLLM_TP_SIZE=1

# Optional: HF cache and token for gated models
export HF_CACHE_DIR="/opt/hf-cache"
export HF_TOKEN="hf_..."

docker compose -f docker-compose.gpu.yml up -d
```

Then call the server (OpenAI-compatible):

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "messages": [{"role": "user", "content": "Where is New York? One sentence."}],
    "max_tokens": 32,
    "temperature": 0
  }'
```

Or with the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="tensorrt_llm")
r = client.chat.completions.create(
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    messages=[{"role": "user", "content": "Where is New York?"}],
    max_tokens=32,
)
print(r.choices[0].message.content)
```

---

## 4. Multi-GPU (tensor parallelism)

Use `--tp_size` to spread the model across multiple GPUs:

```bash
export TRTLLM_MODEL="nvidia/Qwen3-8B-FP8"
export TRTLLM_TP_SIZE=2
export TRTLLM_GPU_COUNT=2

docker compose -f docker-compose.gpu.yml up -d
```

- Ensure the model fits in aggregate GPU memory.
- For more options (e.g. `--pp_size` for pipeline parallelism), extend the `command` in `docker-compose.gpu.yml` or run `trtllm-serve --help` inside the container.

---

## 5. Pre-optimized / quantized models

For best performance, use NVIDIA’s [Model Optimizer](https://huggingface.co/collections/nvidia/inference-optimized-checkpoints-with-model-optimizer) checkpoints (e.g. FP8) when your GPU supports them:

```bash
export TRTLLM_MODEL="nvidia/Qwen3-8B-FP8"
docker compose -f docker-compose.gpu.yml up -d
```

---

## 6. Production notes

- **Versioning**: The compose file pins `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc6`. Check [NGC TensorRT-LLM tags](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags) for newer releases and update the image tag for production.
- **Metrics**: The server exposes `/metrics` for monitoring; integrate with Prometheus/Grafana as needed.
- **Security**: Put the service behind a reverse proxy (TLS, auth, rate limiting). Do not expose port 8000 directly to the internet.

---

## 7. CPU / no-GPU

TensorRT-LLM targets NVIDIA GPU inference only. For **CPU-only** or non-NVIDIA hardware, use the **llama_cpp** deployment in this repository.
