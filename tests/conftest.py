"""Match the trainer's deterministic cuBLAS workspace before CUDA initialization."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
