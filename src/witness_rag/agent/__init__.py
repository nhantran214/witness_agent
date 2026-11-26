"""Public exports for Unit 6 Verifier-Gated Agent Orchestrator and FallbackWitnessSelector."""

from witness_rag.agent.fallback import (
    FallbackCloseResult,
    FallbackWitnessSelector,
    build_phase1_regime_a_payload_from_workspace,
    build_phase1_regime_b_payload,
    compute_unverified_hard_clauses,
)
from witness_rag.agent.orchestrator import (
    AgentBudgetConfig,
    OrchestratorRunResult,
    WitnessAgentOrchestrator,
)

__all__ = [
    "AgentBudgetConfig",
    "FallbackCloseResult",
    "FallbackWitnessSelector",
    "OrchestratorRunResult",
    "WitnessAgentOrchestrator",
    "build_phase1_regime_a_payload_from_workspace",
    "build_phase1_regime_b_payload",
    "compute_unverified_hard_clauses",
]
