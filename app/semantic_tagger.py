"""
Semantic Context Tagger

Inspired by llm-d PE-III (The Semantic KV-Cache):
  "Just as code has types, Agentic State has types:
   SystemPrompt, ToolDefinition, ReasoningBranch, ExecutionCheckpoint."

Each context type gets a different eviction policy and compression level:

  STATIC      → system prompts, tool definitions, shared prefixes
                Policy: pin, never evict, store at INT8 minimum
                TTL: infinite

  CHECKPOINT  → intermediate results, reasoning steps worth keeping
                Policy: high priority, evict last, store at INT8
                TTL: long (300s)

  REASONING   → chain-of-thought, scratchpad, branch exploration
                Policy: normal priority, store at INT4
                TTL: medium (60s)

  EPHEMERAL   → one-shot queries, throwaway context
                Policy: evict first, store at INT4
                TTL: short (15s)
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional
import re


class ContextType(str, Enum):
    STATIC      = "static"       # system prompts, tool defs — durable
    CHECKPOINT  = "checkpoint"   # important intermediate state
    REASONING   = "reasoning"    # chain-of-thought, scratch
    EPHEMERAL   = "ephemeral"    # one-shot, disposable


@dataclass
class ContextPolicy:
    context_type: ContextType
    ttl_seconds: Optional[float]    # None = never expire
    eviction_priority: int          # 0 = evict first, 100 = never evict
    max_precision: str              # fp16 / int8 / int4
    min_precision: str              # floor — don't compress below this
    description: str


CONTEXT_POLICIES: dict[ContextType, ContextPolicy] = {
    ContextType.STATIC: ContextPolicy(
        context_type=ContextType.STATIC,
        ttl_seconds=None,
        eviction_priority=100,
        max_precision="fp16",
        min_precision="int8",
        description="System prompts and tool definitions. Pin indefinitely.",
    ),
    ContextType.CHECKPOINT: ContextPolicy(
        context_type=ContextType.CHECKPOINT,
        ttl_seconds=300.0,
        eviction_priority=75,
        max_precision="int8",
        min_precision="int8",
        description="Important intermediate state. Keep until explicitly freed.",
    ),
    ContextType.REASONING: ContextPolicy(
        context_type=ContextType.REASONING,
        ttl_seconds=60.0,
        eviction_priority=40,
        max_precision="int4",
        min_precision="int4",
        description="Chain-of-thought scratchpad. Evict under pressure.",
    ),
    ContextType.EPHEMERAL: ContextPolicy(
        context_type=ContextType.EPHEMERAL,
        ttl_seconds=15.0,
        eviction_priority=0,
        max_precision="int4",
        min_precision="int4",
        description="Single-use context. Evict first.",
    ),
}


# Keyword patterns for rule-based classification
_STATIC_PATTERNS = [
    r"\bsystem\b", r"\binstruction\b", r"\byou are\b", r"\byour role\b",
    r"\btool[s]?\b", r"\bfunction\b", r"\bapi\b", r"\bdefinition\b",
    r"\bshared context\b", r"\bbase prompt\b",
]

_CHECKPOINT_PATTERNS = [
    r"\bresult\b", r"\bfound\b", r"\bconclude\b", r"\bfinal answer\b",
    r"\bsummary\b", r"\bcheckpoint\b", r"\boutput\b", r"\banswer is\b",
]

_REASONING_PATTERNS = [
    r"\blet me think\b", r"\bstep \d\b", r"\bfirst\b.*\bthen\b",
    r"\bbecause\b", r"\btherefore\b", r"\bhowever\b", r"\bconsider\b",
    r"\breasoning\b", r"\bchain of thought\b", r"\bthink\b",
]


def tag_context(
    text: str,
    explicit_type: Optional[str] = None,
    seq_len: Optional[int] = None,
) -> ContextPolicy:
    """
    Classify a text into a ContextType and return its policy.

    Args:
        text: the prompt/context string
        explicit_type: caller can override (e.g. from request header)
        seq_len: longer sequences are more likely to be static context

    Returns:
        ContextPolicy for this entry
    """
    # Explicit override from caller (like llm-d's "taint" API)
    if explicit_type is not None:
        try:
            ct = ContextType(explicit_type.lower())
            return CONTEXT_POLICIES[ct]
        except (ValueError, KeyError):
            pass

    text_lower = text.lower()

    # Rule-based classification
    static_score = sum(1 for p in _STATIC_PATTERNS if re.search(p, text_lower))
    checkpoint_score = sum(1 for p in _CHECKPOINT_PATTERNS if re.search(p, text_lower))
    reasoning_score = sum(1 for p in _REASONING_PATTERNS if re.search(p, text_lower))

    # Long texts with shared prefixes lean static
    if seq_len and seq_len > 100:
        static_score += 2

    scores = {
        ContextType.STATIC: static_score,
        ContextType.CHECKPOINT: checkpoint_score,
        ContextType.REASONING: reasoning_score,
        ContextType.EPHEMERAL: 0,
    }

    best = max(scores, key=lambda k: scores[k])

    # Default to ephemeral if nothing matched strongly
    if scores[best] == 0:
        best = ContextType.EPHEMERAL

    return CONTEXT_POLICIES[best]
