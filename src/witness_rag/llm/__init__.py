"""Public exports for Unit 6 LLM prompts, parser, and dual-tier adapter."""

from witness_rag.llm.adapter import (
    CachedListwiseRerankerBackend,
    DeterministicMockLLMAdapter,
    LLMAdapter,
    LLMResponse,
    MockTurnItem,
    ModelProfile,
    ModelsConfig,
    OpenAICompatibleLLMAdapter,
    TokenAccounting,
    build_llm_cache_key,
    load_models_config,
    make_tool_call_response,
)
from witness_rag.llm.parser import (
    ClauseHardness,
    ParsedToolCall,
    PlanRevision,
    PlanRevisionViolationError,
    ToolCallParseError,
    ToolCallParser,
)
from witness_rag.llm.prompts import (
    UNTRUSTED_DATA_SECURITY_INSTRUCTION,
    build_clause_decomposition_prompt,
    build_static_system_prompt,
    build_user_query_prompt,
    compute_prompt_prefix_hash,
)

__all__ = [
    "UNTRUSTED_DATA_SECURITY_INSTRUCTION",
    "CachedListwiseRerankerBackend",
    "ClauseHardness",
    "DeterministicMockLLMAdapter",
    "LLMAdapter",
    "LLMResponse",
    "MockTurnItem",
    "ModelProfile",
    "ModelsConfig",
    "OpenAICompatibleLLMAdapter",
    "ParsedToolCall",
    "PlanRevision",
    "PlanRevisionViolationError",
    "TokenAccounting",
    "ToolCallParseError",
    "ToolCallParser",
    "build_clause_decomposition_prompt",
    "build_llm_cache_key",
    "build_static_system_prompt",
    "build_user_query_prompt",
    "compute_prompt_prefix_hash",
    "load_models_config",
    "make_tool_call_response",
]
