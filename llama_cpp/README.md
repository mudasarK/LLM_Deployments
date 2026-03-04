## llama.cpp Deployment (CPU‑first, optional GPU)

This folder contains **CPU‑first** deployment recipes for [llama.cpp](https://github.com/ggml-org/llama.cpp) using the official Docker images published at `ghcr.io/ggml-org/llama.cpp`.

llama.cpp is ideal for:
- **No‑GPU / CPU‑only** environments
- Edge or low‑resource servers
- Optional GPU offload and multi‑GPU when available (CUDA / ROCm / Vulkan / Intel / MUSA variants)

---

### 1. Files

- **`docker-compose.cpu.yml`**
  - Uses `ghcr.io/ggml-org/llama.cpp:server`
  - Pure CPU serving of a single `.gguf` model file.
- **`docker-compose.gpu.yml`**
  - Uses `ghcr.io/ggml-org/llama.cpp:server-cuda`
  - Enables GPU offload via `--n-gpu-layers` and optional multi‑GPU.

Both expose an HTTP server compatible with the standard `llama.cpp` server API on port `8080` by default.

---

### 2. Prepare models

Download or convert a model to **GGUF** format and place it in a directory on the host, e.g.:

```bash
mkdir -p /opt/llama-models
# Example: copy or download a *.gguf file here
cp /path/to/your/model-q4_0.gguf /opt/llama-models/
```

You will reference this directory via `LLAMA_MODELS_DIR` and the file path via `LLAMA_MODEL_PATH`.

---

### 3. CPU‑only deployment (no GPU)

From the repository root:

```bash
cd LLM_Deployments/llama_cpp

export LLAMA_MODELS_DIR="/opt/llama-models"
export LLAMA_MODEL_PATH="/models/model-q4_0.gguf"   # path inside the container
export LLAMA_PORT=8080
export LLAMA_MAX_TOKENS=512

docker compose -f docker-compose.cpu.yml up -d
```

This runs:
- Image: `ghcr.io/ggml-org/llama.cpp:server`
- Command (conceptually):

```bash
llama-server -m /models/model-q4_0.gguf --port 8080 --host 0.0.0.0 -n 512
```

You can then call the HTTP API, for example:

```bash
curl http://localhost:8080/completion \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello from llama.cpp!", "n_predict": 64}'
```

---

### 4. GPU / multi‑GPU deployment

To offload some or all transformer layers to GPU(s), use the CUDA image and `--n-gpu-layers`:

```bash
cd LLM_Deployments/llama_cpp

export LLAMA_MODELS_DIR="/opt/llama-models"
export LLAMA_MODEL_PATH="/models/model-q4_0.gguf"
export LLAMA_PORT=8080
export LLAMA_MAX_TOKENS=512

# Number of layers to offload. 999 ~ "as many as possible"
export LLAMA_N_GPU_LAYERS=999

# How many GPUs to reserve (Docker GPU scheduling)
export LLAMA_GPU_COUNT=1

docker compose -f docker-compose.gpu.yml up -d
```

For **multi‑GPU**:

```bash
export LLAMA_GPU_COUNT=4
export CUDA_VISIBLE_DEVICES=0,1,2,3
export LLAMA_N_GPU_LAYERS=999

docker compose -f docker-compose.gpu.yml up -d
```

Notes:
- `LLAMA_N_GPU_LAYERS` controls how many layers are placed on GPU; tune based on memory.
- For advanced sharding / tensor splitting across GPUs, consult the latest llama.cpp docs (flags like `--tensor-split`).

---

### 5. Choosing between stacks

In this repository:
- **vLLM**: best for high‑throughput OpenAI‑compatible GPU serving.
- **SGLang**: state‑of‑the‑art GPU serving with strong distributed support.
- **TensorRT-LLM**: maximum NVIDIA GPU optimization (FP8, TensorRT); requires NGC login.
- **llama.cpp** (this folder): best for **CPU‑only**, edge, or simple GPU offload deployments with minimal dependencies.

