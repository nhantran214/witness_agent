"""Public exports for the frozen decoupled downstream AnswerGenerator (U7)."""

from witness_rag.generator.reader import (
    AnswerGenerator,
    AnswerOutput,
    ContextVariant,
    FullTraceContext,
    ReaderContextError,
    head_tail_truncate_to_token_budget,
)

__all__ = [
    "AnswerGenerator",
    "AnswerOutput",
    "ContextVariant",
    "FullTraceContext",
    "ReaderContextError",
    "head_tail_truncate_to_token_budget",
]
