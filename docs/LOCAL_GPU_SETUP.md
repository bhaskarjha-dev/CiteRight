# Local GPU and ONNX Evaluation Guide

CiteRight can be evaluated end-to-end without cloud API keys using local quantized ONNX retrieval models (`intfloat/multilingual-e5-base`, `onnx-community/bge-reranker-base-ONNX`) and any OpenAI-compatible local GPU server (such as `llama.cpp` `llama-server`, Ollama, or vLLM) serving `Qwen3-4B-Q4_K_M` or compatible structured JSON models.

## 1. Clone and Install Dependencies

```bash
git clone https://github.com/bhaskarjha-dev/CiteRight.git
cd CiteRight
uv sync --all-groups --extra ingest --extra eval
```

## 2. Check or Download Local Neural Weights

```bash
# Inspect detected NVIDIA GPU, ONNX models, GGUF weights, and snapshot status:
uv run python scripts/setup_local_models.py --check

# Download quantized ONNX embedder + reranker + Qwen3-4B-Q4_K_M.gguf (~3.1 GB total):
uv run python scripts/setup_local_models.py --download --with-gguf
```

Model directories resolve automatically from `%LOCALAPPDATA%/citeright/models` (Windows) or `~/.cache/citeright/models` (Linux/macOS), or via environment overrides:
- `CITERIGHT_EMBED_MODEL_DIR`
- `CITERIGHT_RERANK_MODEL_DIR`
- `CITERIGHT_LOCAL_LLM_URL` (defaults to `http://127.0.0.1:8089/v1` in `configs/models.yaml`)

## 3. Build Local Corpus Snapshot (`data/snapshots/corpus-YYYY-MM-DD`)

`data/` is intentionally git-ignored so large binaries and precomputed vectors never enter version control. Rebuild the local snapshot cleanly on a fresh clone:

```bash
uv run python -m citeright.cli data
```

This fetches non-CAPTCHA official RBI HTML Master Directions, non-CAPTCHA public PDFs parsed via Docling, live US eCFR XML, SEBI metadata links, bilingual Hindi circulars, and the 5 synthetic tenant firms, and updates `docs/table-audit.md`.

## 4. Start the Local GPU OpenAI-Compatible Server

Launch `llama-server` with CUDA offload (`-ngl 99`), FlashAttention (`-fa on`), bounded slot count (`-np 2 -c 8192`, tuned for 12 GB VRAM GPUs such as RTX 3500 Ada), and thinking suppressed for deterministic JSON schema generation:

### Windows PowerShell

```powershell
llama-server.exe `
  -m "$env:LOCALAPPDATA\citeright\models\llm\Qwen3-4B-Q4_K_M.gguf" `
  -ngl 99 --host 127.0.0.1 --port 8089 `
  -c 8192 -np 2 -fa on --reasoning off --reasoning-budget 0
```

### Linux / macOS

```bash
llama-server \
  -m "$HOME/.cache/citeright/models/llm/Qwen3-4B-Q4_K_M.gguf" \
  -ngl 99 --host 127.0.0.1 --port 8089 \
  -c 8192 -np 2 -fa on --reasoning off --reasoning-budget 0
```

Wait until `http://127.0.0.1:8089/health` returns `{"status":"ok"}`.

## 5. Run Full Neural & GPU Evaluation Suites

Set `CITERIGHT_LOCAL_LLM_CONCURRENCY=2` to match `-np 2` on 12 GB VRAM GPUs (or `4` when running `-np 4` on >=16 GB VRAM). Leave `OMP_NUM_THREADS` unset on high-core laptops so ONNX Runtime CPU embedding/reranking runs at full multi-core throughput (capping `OMP_NUM_THREADS=4` throttled `multilingual-e5-base-onnx` latency from `17.2 ms` to `311.7 ms` in benchmarking on a 32-thread Core i9-13950HX). First execution caches 768-dim ONNX embeddings under `data/cache/embeddings/`. On a fresh clone, `--mode local_gpu` also automatically fetches and caches `Rajveer-code/IndiaFinBench` (`n=324`).

```bash
uv run python -m citeright.cli eval --suite ablation --split test --mode local_gpu
uv run python -m citeright.cli eval --suite answer --split test --mode local_gpu
uv run python -m citeright.cli eval --suite indiafinbench --split test --mode local_gpu
uv run python -m citeright.cli eval --suite probes --mode local_gpu
uv run python -m citeright.cli cost
uv run python -m citeright.cli bench --mode local_gpu
uv run python -m citeright.cli evidence
uv run python -m citeright.cli gate
```

After verifying `gate` and `make check`, shut down `llama-server`, then commit updated `results/`, `evidence.json`, `docs/ablation-log.md`, `docs/tradeoffs.md`, and `README.md`.
