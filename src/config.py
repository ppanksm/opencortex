"""Central configuration for OpenCortex."""
from pathlib import Path
from dataclasses import dataclass, field

ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT_DIR / "bin"
MODELS_DIR = ROOT_DIR / "models"
MEMORY_DIR = ROOT_DIR / "memory"
PLAYBOOKS_DIR = MEMORY_DIR / "playbooks"
SNAPSHOTS_DIR = MEMORY_DIR / "snapshots"
RESULTS_DIR = ROOT_DIR / "results"
BENCHMARKS_DIR = ROOT_DIR / "benchmarks"

import os

LLAMA_SERVER_BIN = BIN_DIR / ("llama-server.exe" if os.name == "nt" else "llama-server")

# Open-weight Apache-2.0 GGUF models
MODEL_PATHS = {
    "sensory": MODELS_DIR / "granite-4.0-h-350m-Q4_K_M.gguf",
    "orchestrator": MODELS_DIR / "Qwen3-0.6B-Q4_K_M.gguf",
    "reasoner": MODELS_DIR / "Nanbeige4.3-3B-Q4_K_M.gguf",
    "interim_reasoner": MODELS_DIR / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "embedder": MODELS_DIR / "all-MiniLM-L6-v2-Q8_0.gguf",
}

PORTS = {
    "embedder": 18101,
    "sensory": 18102,
    "orchestrator": 18103,
    "reasoner": 18104,
}


@dataclass
class OpenCortexConfig:
    seed: int = 42
    threads: int = 4
    # Context sizes (kept tight for consumer 8 GB / ~5 GB resident budget)
    embed_ctx: int = 512
    sensory_ctx: int = 4096
    orchestrator_ctx: int = 2048
    reasoner_ctx: int = 4096
    kv_cache_type: str = "q8_0"  # quantized KV cache keeps resident RAM lean

    # Bounded budgets
    sensory_max_tokens: int = 160
    orchestrator_max_tokens: int = 96
    reasoner_max_tokens: int = 640
    reasoner_thinking_budget: int = 384  # bounded thinking budget
    reasoner_enable_thinking: bool = True

    # Memory thresholds
    episodic_top_k: int = 5
    episodic_min_score: float = 0.38
    semantic_min_confidence: float = 0.50

    # On-demand reasoner lifecycle
    reasoner_on_demand: bool = True
    reasoner_backend: str = "reasoner"  # "reasoner" (Nanbeige4.3-3B) or "interim_reasoner" (Qwen2.5-1.5B)

    # Ablation switches (all True in full system)
    use_sensory: bool = True
    use_deterministic_gate: bool = True
    use_orchestrator: bool = True
    use_reasoner: bool = True
    use_memory: bool = True
    use_verifier: bool = True
    use_playbooks: bool = True

    # Paths
    semantic_db_path: Path = field(default_factory=lambda: MEMORY_DIR / "semantic.db")
    episodic_index_path: Path = field(default_factory=lambda: MEMORY_DIR / "episodic.faiss")
    episodic_meta_path: Path = field(default_factory=lambda: MEMORY_DIR / "episodic_meta.jsonl")
    playbooks_dir: Path = field(default_factory=lambda: PLAYBOOKS_DIR)
    snapshots_dir: Path = field(default_factory=lambda: SNAPSHOTS_DIR)

    # Hinglish behavior flags (verified defaults: 62.5% -> 100.0% held-out, 87.5% unseen v2)
    hinglish_strict_prompt: bool = True
    hinglish_disable_thinking: bool = True
    hinglish_format_repair: bool = True
    hinglish_deterministic_extractor: bool = True
