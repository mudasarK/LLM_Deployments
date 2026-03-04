## SGLang Deployment

This folder contains a **Docker Compose setup** for serving LLMs with **SGLang**, a high-performance inference engine deployed on hundreds of thousands of GPUs in production.

Key properties:
- Optimized attention kernels (RadixAttention, FlashInfer backend)
- OpenAI-style API surface for text generation
- Strong multi-GPU and multi-node scaling story (via OME / Kubernetes)

This setup uses the official **runtime image** `lmsysorg/sglang:latest-runtime`, which is smaller and more production-oriented than the full development image.

---

### 1. Files

- **`docker-compose.gpu.yml`**: Single-node SGLang server for NVIDIA GPUs.
  - Image: `lmsysorg/sglang:latest-runtime`
  - Exposes HTTP on port `30000` by default.

---

### 2. Quickstart (single GPU)

From the repository root:

```bash
cd LLM_Deployments/sglang

# Required env vars
export HF_TOKEN="hf_..."                               # Hugging Face token
export SGLANG_MODEL="meta-llama/Llama-3.1-8B-Instruct"

# Optional
export HF_CACHE_DIR="/opt/hf-cache"
export SGLANG_PORT=30000
export SGLANG_GPU_COUNT=1

mkdir -p "${HF_CACHE_DIR}"

docker compose -f docker-compose.gpu.yml up -d
```

The service listens on `http://localhost:${SGLANG_PORT:-30000}`.
SGLang exposes its own HTTP API; for OpenAI-compatible clients, see the latest SGLang docs, as the exact endpoints evolve across versions.

---

### 3. Multi‑GPU configuration

For a single node with multiple GPUs:

```bash
export HF_TOKEN="hf_..."
export SGLANG_MODEL="meta-llama/Llama-3.1-70B-Instruct"
export HF_CACHE_DIR="/opt/hf-cache"
export SGLANG_PORT=30000
export SGLANG_GPU_COUNT=4

# Optionally restrict visible GPUs, e.g. first 4
export CUDA_VISIBLE_DEVICES=0,1,2,3

docker compose -f docker-compose.gpu.yml up -d
```

Notes:
- SGLang provides additional CLI flags for tensor/pipeline parallelism and distributed serving (multi-node).
- For large models and high traffic, use their recommended **Kubernetes operator (OME)** and official k8s manifests instead of a single-node Compose file.

---

### 4. CPU / no‑GPU environments

SGLang has dedicated guidance for **Intel Xeon CPU servers** and other non‑GPU platforms (see their `platforms/cpu_server.html` docs), but most high-throughput deployments will still target GPUs.

In this repository:
- Use **SGLang** or **vLLM** for **GPU-based** serving.
- Use **`llama_cpp`** (see its folder in `LLM_Deployments`) for **CPU-first** or constrained environments, with optional GPU offload when available.

---

### 5. Production notes

- **Versioning**:
  - `lmsysorg/sglang:latest-runtime` tracks the latest stable runtime build.
  - For full reproducibility, pin to an explicit tag (e.g. `lmsysorg/sglang:0.5.8-runtime`) once finalized in your infra.
- **Scaling**:
  - For autoscaling and failure recovery on Kubernetes or cloud providers, consider SkyPilot + SGLang or the OME operator, as described in the official docs.
- **Security**:
  - Front this service with an API gateway or reverse proxy that terminates TLS and enforces authentication and rate-limiting.

