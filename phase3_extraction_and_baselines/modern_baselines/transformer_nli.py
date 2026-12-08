"""
transformer_nli.py - Modern Transformer NLI Baseline (Proposal Table I & Section V).

Reuses TransformerNLIJudge from direct_llm_judge.py as the single canonical
HuggingFace / fallback NLI implementation to avoid duplication across modules.
"""

import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from .direct_llm_judge import TransformerNLIJudge


class TransformerNLIBaseline(TransformerNLIJudge):
    """
    Backwards-compatible alias/wrapper around TransformerNLIJudge exposing
    `allow_offline_fallback` and `using_real_transformer`.
    """

    def __init__(
        self,
        model_name: str = "roberta-large-mnli",
        device: Optional[str] = None,
        allow_offline_fallback: bool = True,
    ):
        super().__init__(
            model_name=model_name,
            device=device,
            use_heuristic_fallback=allow_offline_fallback,
        )
        self.allow_offline_fallback = allow_offline_fallback

    @property
    def using_real_transformer(self) -> bool:
        return self.classifier is not None
