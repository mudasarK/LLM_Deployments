# LLM Deployment Guides

This directory contains **production-oriented deployment scripts and guides** for serving large language models (LLMs) using four major inference stacks. Each stack has its own folder with Docker Compose files and a detailed README.

---

## Overview: Which Stack to Use?

| Stack | Best for | GPU | Multi-GPU | CPU / No GPU | API | Image / Source |
|-------|-----------|-----|-----------|--------------|-----|-----------------|
| **vLLM** | High-throughput, OpenAI-compatible serving | ✅ NVIDIA (ROCm/XPU optional) | ✅ Tensor parallelism | ❌ Use llama.cpp | OpenAI (`/v1/chat/completions`, etc.) | `vllm/vllm-openai` |
| **SGLang** | Low-latency, RadixAttention, large-scale prod | ✅ NVIDIA (AMD, Intel, TPU supported) | ✅ TP/PP, OME/K8s | ⚠️ CPU docs available | OpenAI-style, custom | `lmsysorg/sglang` |
| **llama.cpp** | CPU-only, edge, minimal deps, optional GPU | Optional (CUDA/ROCm/Vulkan) | ✅ Tensor-split | ✅ Primary use case | llama-server HTTP | `ghcr.io/ggml-org/llama.cpp` |
| **TensorRT-LLM** | Maximum NVIDIA GPU optimization, FP8 | ✅ NVIDIA only | ✅ TP/PP | ❌ No | OpenAI-compatible | `nvcr.io/nvidia/tensorrt-llm/release` |

---

## 1. vLLM

**Folder:** [vllm/](vllm/)

**What it is:** High-throughput inference engine with continuous batching, paged attention, and first-class support for Llama, Qwen, and other open models. Exposes an OpenAI-compatible HTTP API.

### Requirements to install / setup

- **OS:** Linux (recommended), or any OS with Docker and NVIDIA Container Toolkit.
- **Hardware:** NVIDIA GPU (Ampere or newer recommended). For CPU-only, use the llama.cpp stack.
- **Software:**
  - Docker Engine 19.03+ with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
  - No local Python/vLLM install required when using the provided Docker image.
- **Secrets:** Hugging Face token (`HF_TOKEN`) for gated or private models.

### Quick setup

```bash
cd vllm
export HF_TOKEN="hf_..."
export VLLM_MODEL="meta-llama/Llama-3.1-8B-Instruct"
export VLLM_API_KEY="your-api-key"
export HF_CACHE_DIR="/opt/hf-cache"
docker compose -f docker-compose.gpu.yml up -d
# API: http://localhost:8000/v1
```

Multi-GPU: set `VLLM_GPU_COUNT` and `VLLM_TP_SIZE` (e.g. `4` for 4-way tensor parallelism).  
See [vllm/README.md](vllm/README.md) for full details.

---

## 2. SGLang

**Folder:** [sglang/](sglang/)

**What it is:** High-performance serving framework with RadixAttention and FlashInfer, used at scale in production. Supports OpenAI-style and custom HTTP APIs, multi-GPU, and Kubernetes (OME).

### Requirements to install / setup

- **OS:** Linux (typical for GPU servers).
- **Hardware:** NVIDIA GPU (AMD ROCm, Intel Xeon CPU, and other platforms have dedicated docs).
- **Software:**
  - Docker with NVIDIA Container Toolkit.
  - No local pip install required when using the provided Docker image (`lmsysorg/sglang:latest-runtime`).
- **Secrets:** Hugging Face token (`HF_TOKEN`) for model download.

### Quick setup

```bash
cd sglang
export HF_TOKEN="hf_..."
export SGLANG_MODEL="meta-llama/Llama-3.1-8B-Instruct"
export HF_CACHE_DIR="/opt/hf-cache"
docker compose -f docker-compose.gpu.yml up -d
# API: http://localhost:30000
```

Multi-GPU: set `SGLANG_GPU_COUNT` and optionally `CUDA_VISIBLE_DEVICES`.  
See [sglang/README.md](sglang/README.md) for full details.

---

## 3. llama.cpp

**Folder:** [llama_cpp/](llama_cpp/)

**What it is:** C/C++ inference with minimal dependencies. Ideal for **CPU-only** or edge deployments; supports optional GPU offload (NVIDIA CUDA, AMD ROCm, Vulkan, Intel SYCL) and GGUF quantized models.

### Requirements to install / setup

- **OS:** Any supported by Docker (Linux, macOS, Windows).
- **Hardware:**
  - **CPU-only:** Any x86_64/ARM CPU; more RAM for larger models.
  - **GPU:** NVIDIA (CUDA), AMD (ROCm), or other backends per [llama.cpp docs](https://github.com/ggml-org/llama.cpp).
- **Software:** Docker. No GPU driver needed for CPU-only; for GPU use NVIDIA Container Toolkit (or equivalent for other backends).
- **Models:** GGUF format (e.g. from Hugging Face or converted with llama.cpp tools). Place `.gguf` files in a directory and set `LLAMA_MODELS_DIR` and `LLAMA_MODEL_PATH`.

### Quick setup (CPU-only)

```bash
cd llama_cpp
export LLAMA_MODELS_DIR="/opt/llama-models"
export LLAMA_MODEL_PATH="/models/model-q4_0.gguf"
docker compose -f docker-compose.cpu.yml up -d
# API: http://localhost:8080
```

GPU: use `docker-compose.gpu.yml` and set `LLAMA_N_GPU_LAYERS`, `LLAMA_GPU_COUNT`.  
See [llama_cpp/README.md](llama_cpp/README.md) for full details.

---

## 4. NVIDIA TensorRT-LLM

**Folder:** [tensorrt_llm/](tensorrt_llm/)

**What it is:** NVIDIA’s highly optimized inference stack. Compiles models with TensorRT for maximum throughput and low latency on NVIDIA GPUs. Supports FP8 and other quantized checkpoints, tensor/pipeline parallelism, and an OpenAI-compatible server (`trtllm-serve`).

### Requirements to install / setup

- **OS:** Linux (recommended); NGC containers are primarily validated on Linux.
- **Hardware:** NVIDIA GPU (Ampere or newer recommended; see [TensorRT-LLM docs](https://nvidia.github.io/TensorRT-LLM/)).
- **Software:**
  - Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
  - [NVIDIA NGC account](https://ngc.nvidia.com/) and `docker login nvcr.io` (required to pull `nvcr.io/nvidia/tensorrt-llm/release:*`).
- **Secrets:** Optional `HF_TOKEN` for gated Hugging Face models.

### Quick setup

```bash
docker login nvcr.io   # use NGC API key as password

cd tensorrt_llm
export TRTLLM_MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
export TRTLLM_PORT=8000
export HF_CACHE_DIR="/opt/hf-cache"
docker compose -f docker-compose.gpu.yml up -d
# API: http://localhost:8000/v1
```

Multi-GPU: set `TRTLLM_TP_SIZE` and `TRTLLM_GPU_COUNT`. For best performance, use NVIDIA’s [Model Optimizer](https://huggingface.co/collections/nvidia/inference-optimized-checkpoints-with-model-optimizer) checkpoints (e.g. FP8).  
See [tensorrt_llm/README.md](tensorrt_llm/README.md) for full details.

---

## Common Requirements Summary

| Requirement | vLLM | SGLang | llama.cpp | TensorRT-LLM |
|-------------|------|--------|-----------|--------------|
| Docker | ✅ | ✅ | ✅ | ✅ |
| NVIDIA Container Toolkit | ✅ (GPU) | ✅ (GPU) | Optional (GPU) | ✅ |
| Hugging Face token | ✅ (gated models) | ✅ | Optional | Optional |
| NGC login | ❌ | ❌ | ❌ | ✅ |
| Model format | HF (auto-download) | HF (auto-download) | GGUF (prepared) | HF or Model Optimizer |
| Minimum GPU VRAM | Model-dependent | Model-dependent | Optional | Model-dependent |

---

## .env usage and running multiple stacks

- **.env file**:
  - A sample `.env.example` is provided in this folder. Copy it to `.env` and adjust values.
  - Docker Compose automatically picks up `.env` from the project directory, so you can avoid exporting variables manually.
- **Ports and collisions**:
  - Defaults: vLLM = `8000`, TensorRT-LLM = `8000`, SGLang = `30000`, llama.cpp = `8080`.
  - If you run multiple stacks at once, change the host ports in your `.env` (for example `VLLM_PORT=8001`, `TRTLLM_PORT=8002`).
- **Secrets**:
  - Never commit real `HF_TOKEN` or NGC credentials; keep them only in local `.env` or your secrets manager.

---

## Directory layout

```
LLM_Deployments/
├── README.md                 # This file: overview and requirements
├── vllm/
│   ├── README.md
│   └── docker-compose.gpu.yml
├── sglang/
│   ├── README.md
│   └── docker-compose.gpu.yml
├── llama_cpp/
│   ├── README.md
│   ├── docker-compose.cpu.yml
│   └── docker-compose.gpu.yml
└── tensorrt_llm/
    ├── README.md
    └── docker-compose.gpu.yml
```

For per-stack details, environment variables, multi-GPU options, and production notes, see each folder’s **README.md**.
