## vLLM Deployment (OpenAI-Compatible Server)

This folder contains a **production-oriented Docker Compose setup** for serving LLMs with **vLLM** using the official `vllm/vllm-openai` image.

vLLM is a high-throughput serving engine with:
- OpenAI-compatible APIs (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, etc.)
- Continuous batching, paged attention, tensor parallelism
- First-class support for recent open models (Llama 3.x, Qwen 3, etc.)

This setup assumes **NVIDIA GPUs**. For **CPU-only deployments**, see the `llama_cpp` deployment guide in this repository.

---

### 1. Files

- **`docker-compose.gpu.yml`**: Single-node GPU / multi-GPU vLLM server using the official Docker image:
  - Image: `vllm/vllm-openai:nightly-8fa68a8ce45641420a080920fccd9139aba80613` (recent nightly from Docker Hub)
  - Exposes an OpenAI-compatible API on port `8000` by default.

You can keep this file as-is for local experimentation and customize environment variables for production.

---

### 2. Quickstart (single GPU)

From the repository root:

```bash
cd LLM_Deployments/vllm

# Required env vars
export HF_TOKEN="hf_..."                       # Hugging Face token for model downloads
export VLLM_MODEL="meta-llama/Llama-3.1-8B-Instruct"
export VLLM_API_KEY="super-secret-api-key"    # Arbitrary token used by your clients

# Optional: where to cache HF models (must be an absolute path)
export HF_CACHE_DIR="/opt/hf-cache"
mkdir -p "${HF_CACHE_DIR}"

docker compose -f docker-compose.gpu.yml up -d
```

Then call the server with any OpenAI-compatible client, e.g. Python:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="super-secret-api-key",  # matches VLLM_API_KEY
)

resp = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=[{"role": "user", "content": "Hello from vLLM!"}],
)

print(resp.choices[0].message.content)
```

---

### 3. Multi‑GPU configuration

vLLM uses **tensor parallelism** to scale a single model across multiple GPUs.

In `docker-compose.gpu.yml`:
- `VLLM_GPU_COUNT` controls how many GPUs Docker should expose.
- `VLLM_TP_SIZE` is passed to `--tensor-parallel-size`.

For example, on a 4×GPU node:

```bash
export HF_TOKEN="hf_..."
export VLLM_MODEL="meta-llama/Llama-3.1-70B-Instruct"
export VLLM_API_KEY="super-secret-api-key"
export HF_CACHE_DIR="/opt/hf-cache"
export VLLM_GPU_COUNT=4
export VLLM_TP_SIZE=4

docker compose -f docker-compose.gpu.yml up -d
```

Notes:
- Ensure the model fits in the aggregate GPU memory (e.g. 70B on 4×80GB A100/H100 or equivalent).
- You can further tune performance with additional engine args after the image tag if needed (see vLLM docs: engine args).

---

### 4. Production notes

- **Pinning versions**: This compose file uses a recent nightly tag:
  - `vllm/vllm-openai:nightly-8fa68a8ce45641420a080920fccd9139aba80613`
  - Periodically update this to a newer nightly or a future stable tag once available.
- **Observability**:
  - vLLM exposes Prometheus metrics and tracing hooks; integrate with your existing stack (Prometheus, Grafana, OpenTelemetry) as needed.
- **Security & networking**:
  - Terminate TLS in a reverse proxy (e.g. NGINX, Envoy, API Gateway) and route to this service.
  - Protect the service with network policies and authentication (e.g. API gateway, service mesh).

---

### 5. CPU / no‑GPU environments

vLLM is designed around GPU / accelerator inference (NVIDIA, AMD ROCm, Intel XPU). For **pure CPU-only deployments**, prefer the `llama_cpp` setup in this repository, which is optimized for CPU inference and supports both single‑node and multi‑GPU (CUDA/ROCm/Vulkan) configurations.

