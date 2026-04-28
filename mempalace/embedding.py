"""Embedding function factory with hardware acceleration.

Returns a ChromaDB-compatible embedding function bound to a user-selected
ONNX Runtime execution provider. The same ``all-MiniLM-L6-v2`` model and
384-dim vectors ChromaDB ships by default are reused, so switching device
does not invalidate existing palaces.

Supported devices (env ``MEMPALACE_EMBEDDING_DEVICE`` or ``embedding_device``
in ``~/.mempalace/config.json``):

* ``auto`` — prefer CUDA ▸ CoreML ▸ DirectML, fall back to CPU
* ``cpu`` — force CPU (the historical default)
* ``cuda`` — NVIDIA GPU via ``onnxruntime-gpu`` (``pip install mempalace[gpu]``)
* ``coreml`` — Apple Neural Engine (macOS)
* ``dml`` — DirectML (Windows / AMD / Intel GPUs)

Requesting an unavailable accelerator emits a warning and falls back to CPU
rather than hard-failing — mining must still work on a laptop without CUDA.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

_PROVIDER_MAP = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
}

_DEVICE_EXTRA = {
    "cuda": "mempalace[gpu]",
    "coreml": "mempalace[coreml]",
    "dml": "mempalace[dml]",
}

_AUTO_ORDER = [
    ("CUDAExecutionProvider", "cuda"),
    ("CoreMLExecutionProvider", "coreml"),
    ("DmlExecutionProvider", "dml"),
]

_EF_CACHE: dict = {}
_WARNED: set = set()


def _resolve_providers(device: str) -> tuple[list, str]:
    """Return ``(provider_list, effective_device)`` for ``device``.

    Falls back to CPU (with a one-shot warning) when the requested
    accelerator is not compiled into the installed ``onnxruntime``.
    """
    device = (device or "auto").strip().lower()

    try:
        import onnxruntime as ort

        available = set(ort.get_available_providers())
    except ImportError:
        return (["CPUExecutionProvider"], "cpu")

    if device == "auto":
        for provider, name in _AUTO_ORDER:
            if provider in available:
                return ([provider, "CPUExecutionProvider"], name)
        return (["CPUExecutionProvider"], "cpu")

    requested = _PROVIDER_MAP.get(device)
    if requested is None:
        if device not in _WARNED:
            logger.warning("Unknown embedding_device %r — falling back to cpu", device)
            _WARNED.add(device)
        return (["CPUExecutionProvider"], "cpu")

    preferred = requested[0]
    if preferred == "CPUExecutionProvider":
        return (requested, "cpu")

    if preferred not in available:
        if device not in _WARNED:
            extra = _DEVICE_EXTRA.get(device, "the matching mempalace extra for your device")
            logger.warning(
                "embedding_device=%r requested but %s is not installed — "
                "falling back to CPU. Install %s.",
                device,
                preferred,
                extra,
            )
            _WARNED.add(device)
        return (["CPUExecutionProvider"], "cpu")

    return (requested, device)


def _build_ef_class():
    """Subclass ``ONNXMiniLM_L6_V2`` with name ``"default"``.

    Why the rename: ChromaDB 1.5 persists the EF identity on the collection
    and rejects reads that pass a differently-named EF (``onnx_mini_lm_l6_v2``
    vs ``default``). The vectors and model are identical — only the
    ``name()`` tag differs — so spoofing the name lets one EF class serve
    palaces created with ``DefaultEmbeddingFunction`` *and* palaces we
    create ourselves, with the same GPU-capable ``preferred_providers``.
    """
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    class _MempalaceONNX(ONNXMiniLM_L6_V2):
        @staticmethod
        def name() -> str:
            return "default"

    return _MempalaceONNX


def get_embedding_function(device: Optional[str] = None):
    """Return a cached embedding function bound to the requested device.

    ``device=None`` reads from :class:`MempalaceConfig.embedding_device`.
    The returned function is shared across calls with the same resolved
    provider list so we only pay model-load cost once per process.
    """
    if device is None:
        from .config import MempalaceConfig

        device = MempalaceConfig().embedding_device

    providers, effective = _resolve_providers(device)
    cache_key = tuple(providers)
    cached = _EF_CACHE.get(cache_key)
    if cached is not None:
        return cached

    ef_cls = _build_ef_class()
    ef = ef_cls(preferred_providers=providers)
    _EF_CACHE[cache_key] = ef
    logger.info("Embedding function initialized (device=%s providers=%s)", effective, providers)
    return ef


def describe_device(device: Optional[str] = None) -> str:
    """Return a short human-readable label for the resolved device.

    Used by the miner CLI header so users can see at a glance whether GPU
    acceleration actually engaged.
    """
    if device is None:
        from .config import MempalaceConfig

        device = MempalaceConfig().embedding_device
    _, effective = _resolve_providers(device)
    return effective


# ---- Gemini embedding override ----
# Replaces the default ONNX MiniLM (384-dim, English) with Google Gemini Embedding.
# Same `get_embedding_function` symbol → all callers (chroma backend, mcp_server,
# miner, searcher) pick up the override transparently via Python late binding.
#
# Env knobs (all optional except GEMINI_API_KEY):
#   GEMINI_API_KEY         — required. Get one at https://aistudio.google.com/apikey
#   MEMPALACE_GEMINI_MODEL — default "gemini-embedding-2" (GA, multimodal).
#                            Use "gemini-embedding-001" for native batch (faster mining).
#   MEMPALACE_GEMINI_DIM   — default "3072" (model native). Range 128–3072 (MRL).
#
# v2 vs 001 batch semantics (per Gemini API docs, both GA):
#   - 001: list of N strings -> N independent embeddings (chromadb EF works as-is)
#   - v2:  list of N strings -> 1 aggregated embedding (intended for "summarize the set")
# We want per-doc embeddings, so for v2 we wrap with sequential single-input calls.

import os as _os
import numpy as _np

_GEMINI_EF_CACHE = None


class _GeminiV2SequentialEF:
    """ChromaDB-compatible EF that calls Gemini once per document.

    Required because gemini-embedding-2 returns ONE aggregated embedding for a
    list input (per Google docs), which doesn't fit per-drawer indexing.
    Subclass-style composition: delegate config/persistence to the underlying
    GoogleGeminiEmbeddingFunction; only override __call__.
    """

    def __init__(self, inner):
        self._inner = inner
        # Mirror commonly accessed attrs so external code reading ef.model_name etc works.
        self.model_name = inner.model_name
        self.task_type = inner.task_type
        self.dimension = inner.dimension
        self.api_key_env_var = inner.api_key_env_var
        self.client = inner.client

    def __call__(self, input):
        if not input:
            raise ValueError("Input documents cannot be empty")
        if not isinstance(input, (list, tuple)):
            raise ValueError("Input must be a list or tuple of documents")
        if not all(isinstance(doc, str) for doc in input):
            raise ValueError("All input documents must be strings")

        from google.genai.types import EmbedContentConfig

        config = EmbedContentConfig(
            task_type=self.task_type,
            output_dimensionality=self.dimension,
        )

        out = []
        for text in input:
            try:
                response = self.client.models.embed_content(
                    model=self.model_name,
                    contents=text,  # single string -> single embedding (per docs)
                    config=config,
                )
            except Exception as e:
                raise ValueError(f"Gemini embed_content failed: {e}") from e
            if not getattr(response, "embeddings", None):
                raise ValueError("No embeddings returned from Gemini API")
            out.append(_np.array(response.embeddings[0].values, dtype=_np.float32))
        return out

    def embed_query(self, input):
        # ChromaDB EmbeddingFunction protocol provides this with default
        # `return self.__call__(input)` — we don't subclass the Protocol, so add explicitly.
        # Some callers (mempalace searcher) pass a single string, others pass a list.
        if isinstance(input, str):
            return self.__call__([input])
        return self.__call__(input)

    # ChromaDB collection metadata uses these — keep parent identity so persisted
    # collections round-trip without registry tricks.
    @staticmethod
    def name():
        return "google_gemini"

    def default_space(self):
        return self._inner.default_space()

    def supported_spaces(self):
        return self._inner.supported_spaces()

    def get_config(self):
        return self._inner.get_config()

    def validate_config_update(self, old_config, new_config):
        return self._inner.validate_config_update(old_config, new_config)

    @staticmethod
    def validate_config(config):
        from chromadb.utils.embedding_functions import GoogleGeminiEmbeddingFunction
        return GoogleGeminiEmbeddingFunction.validate_config(config)


def get_embedding_function(device=None):  # type: ignore[no-redef]
    """Override: return a Gemini EF cached per process. ``device`` ignored (cloud)."""
    global _GEMINI_EF_CACHE
    if _GEMINI_EF_CACHE is not None:
        return _GEMINI_EF_CACHE

    if not _os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY not set. Get a key at "
            "https://aistudio.google.com/apikey then write it into "
            "~/.mempalace/.env (KEY=VALUE format) — hook scripts source that file."
        )

    from chromadb.utils.embedding_functions import GoogleGeminiEmbeddingFunction

    dim_env = _os.environ.get("MEMPALACE_GEMINI_DIM", "3072").strip()
    dimension = int(dim_env) if dim_env and dim_env != "0" else None
    model_name = _os.environ.get("MEMPALACE_GEMINI_MODEL", "gemini-embedding-2")

    inner = GoogleGeminiEmbeddingFunction(
        model_name=model_name,
        task_type=None,        # symmetric write/query — single EF instance per collection
        dimension=dimension,
    )

    # v2 needs sequential wrapper; 001 has correct list semantics natively.
    if model_name.startswith("gemini-embedding-2"):
        _GEMINI_EF_CACHE = _GeminiV2SequentialEF(inner)
        mode = "sequential (v2 per-doc)"
    else:
        _GEMINI_EF_CACHE = inner
        mode = "native batch"

    logger.info(
        "Gemini embedding function initialized (model=%s dim=%s mode=%s)",
        model_name, dimension, mode,
    )
    return _GEMINI_EF_CACHE
