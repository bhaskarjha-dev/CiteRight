"""Portable setup and readiness verifier for local ONNX neural models and CUDA GPU inference."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

from citeright.config import REPO_ROOT
from citeright.llm import default_local_onnx_embedder_dir
from citeright.rerank import default_local_onnx_reranker_dir


def _models_base_dir() -> Path:
    if os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "citeright" / "models"
    return Path.home() / ".cache" / "citeright" / "models"


def _download_models(include_gguf: bool) -> int:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("[setup] Install extra deps first: uv sync --all-groups --extra ingest --extra eval")
        return 1

    base = _models_base_dir()
    embed_dir = base / "multilingual-e5-base-onnx"
    rerank_dir = base / "bge-reranker-base-onnx"
    for target, repo_id, files in (
        (
            embed_dir,
            "intfloat/multilingual-e5-base",
            ("onnx/model_qint8_avx512_vnni.onnx", "onnx/tokenizer.json", "onnx/config.json"),
        ),
        (
            rerank_dir,
            "onnx-community/bge-reranker-base-ONNX",
            ("onnx/model_int8.onnx", "tokenizer.json", "config.json"),
        ),
    ):
        target.mkdir(parents=True, exist_ok=True)
        for rel in files:
            dest = target / rel
            if dest.exists():
                print(f"[ok] Already cached: {dest}")
                continue
            print(f"[download] Fetching {repo_id} :: {rel} -> {dest}")
            hf_hub_download(repo_id=repo_id, filename=rel, local_dir=str(target))

    if include_gguf:
        gguf_dir = base / "llm"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        gguf_file = gguf_dir / "Qwen3-4B-Q4_K_M.gguf"
        if gguf_file.exists():
            print(f"[ok] Already cached: {gguf_file}")
        else:
            print(f"[download] Fetching Qwen/Qwen3-4B-GGUF :: Qwen3-4B-Q4_K_M.gguf -> {gguf_file}")
            hf_hub_download(
                repo_id="Qwen/Qwen3-4B-GGUF",
                filename="Qwen3-4B-Q4_K_M.gguf",
                local_dir=str(gguf_dir),
            )
    return 0


def _print_status() -> int:
    base = _models_base_dir()
    emb_dir = default_local_onnx_embedder_dir()
    rr_dir = default_local_onnx_reranker_dir()
    gguf_path = base / "llm" / "Qwen3-4B-Q4_K_M.gguf"
    llm_url = os.environ.get("CITERIGHT_LOCAL_LLM_URL", "http://127.0.0.1:8089/v1").rstrip("/")
    health_url = llm_url[:-3] + "/health" if llm_url.endswith("/v1") else llm_url + "/health"

    gpu_info = "not detected"
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        proc = subprocess.run(
            [nvsmi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpu_info = proc.stdout.strip().splitlines()[0]

    server_ok = False
    try:
        resp = httpx.get(health_url, timeout=1.5)
        server_ok = resp.status_code == 200
    except Exception:
        server_ok = False

    snaps = (
        sorted((REPO_ROOT / "data/snapshots").glob("corpus-*")) if (REPO_ROOT / "data/snapshots").exists() else []
    )
    ifb_ready = (REPO_ROOT / "data/cache/indiafinbench/test.jsonl").exists()

    print(f"GPU:                     {gpu_info}")
    print(f"Models base dir:         {base}")
    print(f"ONNX embedder (E5-base): {emb_dir or 'MISSING (run --download)'}")
    print(f"ONNX reranker (BGE):     {rr_dir or 'MISSING (run --download)'}")
    print(
        f"GGUF LLM (Qwen3-4B):     {gguf_path if gguf_path.exists() else 'MISSING (run --download --with-gguf)'}"
    )
    print(f"Local LLM server:        {'ONLINE' if server_ok else 'OFFLINE'} ({health_url})")
    print(
        f"Local corpus snapshots:  {snaps[-1].name if snaps else 'NONE (run `uv run python -m citeright.cli data`)'}"
    )
    print(f"IndiaFinBench test JSON: {'CACHED' if ifb_ready else 'NOT CACHED (auto-fetches on --mode local_gpu)'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or download CiteRight local ONNX & GGUF model weights.")
    parser.add_argument("--download", action="store_true", help="Download quantized ONNX embedder and reranker.")
    parser.add_argument("--with-gguf", action="store_true", help="Also download Qwen3-4B-Q4_K_M.gguf (~2.5 GB).")
    parser.add_argument(
        "--check", action="store_true", help="Print local GPU, model, and corpus readiness summary."
    )
    args = parser.parse_args(argv)
    if args.download:
        rc = _download_models(include_gguf=args.with_gguf)
        if rc != 0:
            return rc
    return _print_status()


if __name__ == "__main__":
    sys.exit(main())
