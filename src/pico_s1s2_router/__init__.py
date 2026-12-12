from .cartridge import load_s1s2_cartridge, save_s1s2_cartridge
from .configuration_pico_intent import PicoIntentConfig
from .dreaming import (
    FeedbackRecord,
    S1S2DreamingCompiler,
    S1S2DreamingConfig,
    auto_calibrate_tau_abs,
    compress_s2_boundary_bank,
    contrastive_s1s2_finetune,
)
from .embedder import PicoIntentEmbedder, ResidualBottleneckAdapter
from .eval_utils import assert_zero_leakage, evaluate_s1s2_router, load_jsonl
from .fingerprint import (
    FINGERPRINT_VERSION,
    compute_model_fingerprint,
    compute_model_fingerprint_from_files,
)
from .guards import (
    CodeOrMathGuard,
    ContextPredicateGuard,
    DefaultPiiSanitizer,
    GuardContext,
    GuardResult,
    GuardRule,
    MaxCharLengthGuard,
    RegexGuard,
)
from .lexical import char_ngrams, kata_to_hira
from .modeling_pico_intent import (
    PicoIntentForMaskedLM,
    PicoIntentForSequenceClassification,
    PicoIntentModel,
)
try:
    from .onnx_embedder import OnnxPicoIntentEmbedder, export_pico_intent_onnx_fp32
except ImportError:
    OnnxPicoIntentEmbedder = None  # type: ignore
    export_pico_intent_onnx_fp32 = None  # type: ignore
from .protocols import TextEmbedder
from .router import RouteDecision, RouteTarget, System1System2Router

__all__ = [
    "PicoIntentConfig",
    "PicoIntentModel",
    "PicoIntentForMaskedLM",
    "PicoIntentForSequenceClassification",
    "PicoIntentEmbedder",
    "OnnxPicoIntentEmbedder",
    "export_pico_intent_onnx_fp32",
    "ResidualBottleneckAdapter",
    "TextEmbedder",
    "FINGERPRINT_VERSION",
    "compute_model_fingerprint",
    "compute_model_fingerprint_from_files",
    "GuardContext",
    "GuardResult",
    "GuardRule",
    "MaxCharLengthGuard",
    "RegexGuard",
    "CodeOrMathGuard",
    "ContextPredicateGuard",
    "DefaultPiiSanitizer",
    "RouteDecision",
    "RouteTarget",
    "System1System2Router",
    "FeedbackRecord",
    "S1S2DreamingConfig",
    "S1S2DreamingCompiler",
    "compress_s2_boundary_bank",
    "auto_calibrate_tau_abs",
    "contrastive_s1s2_finetune",
    "save_s1s2_cartridge",
    "load_s1s2_cartridge",
    "load_jsonl",
    "assert_zero_leakage",
    "evaluate_s1s2_router",
    "kata_to_hira",
    "char_ngrams",
]
