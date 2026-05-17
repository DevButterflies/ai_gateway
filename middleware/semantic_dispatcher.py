from __future__ import annotations
 
import math
import re
from dataclasses import dataclass
 
 
@dataclass
class ComplexitySignals:
    token_count: int
    question_depth: int        # nested clauses / sub-questions
    reasoning_keywords: int    # "analyze", "compare", "synthesize"...
    code_blocks: int
    tool_count: int
    score: float               # 0.0 (trivial) → 1.0 (maximum complexity)
 
 
_REASONING_PATTERNS = re.compile(
    r"\b(analyz|compar|synthesiz|evaluat|reason|deduc|infer|explain why"
    r"|prove|refut|critique|design|architect|plan|strateg|optim|debug"
    r"|implement|refactor|trade.off|pros and cons|step.by.step)\b",
    re.I,
)
_CODE_BLOCK = re.compile(r"```|<code>|def |class |function |SELECT |INSERT ")
_CLAUSE_SPLIT = re.compile(r"[;,]|\band\b|\bor\b|\bbut\b|\bbecause\b|\btherefore\b", re.I)
 
 
def score_complexity(messages: list[dict], tools: list | None = None) -> ComplexitySignals:
    """
    Produces a 0-1 complexity score from the raw message list.
    Weights are heuristic and tunable.
    """
    full_text = " ".join(
        m.get("content", "") for m in messages if isinstance(m.get("content"), str)
    )
    tokens = len(full_text.split())                          # rough token proxy
    reasoning_hits = len(_REASONING_PATTERNS.findall(full_text))
    code_hits = len(_CODE_BLOCK.findall(full_text))
    clauses = len(_CLAUSE_SPLIT.split(full_text))
    tool_count = len(tools) if tools else 0
 
    # Logistic-inspired score — saturates at extremes
    raw = (
        min(tokens / 800, 1.0) * 0.25
        + min(reasoning_hits / 5, 1.0) * 0.30
        + min(code_hits / 3, 1.0) * 0.20
        + min(clauses / 10, 1.0) * 0.15
        + min(tool_count / 6, 1.0) * 0.10
    )
    score = 1 / (1 + math.exp(-10 * (raw - 0.5)))           # sigmoid sharpening
 
    return ComplexitySignals(
        token_count=tokens,
        question_depth=clauses,
        reasoning_keywords=reasoning_hits,
        code_blocks=code_hits,
        tool_count=tool_count,
        score=round(score, 4),
    )
 
 
def dispatch_model(
    signals: ComplexitySignals,
    model_hint: str | None = None,
    simple_threshold: float = 0.35,
    complex_threshold: float = 0.70,
) -> str:
    """
    Returns the LiteLLM virtual group name to route to based on config.yaml tiers.
    
    Tiers:
    - fast-model: score < 0.35
    - balanced-model: score 0.35 - 0.70
    - powerful-model: score > 0.70
    - reasoning-model: explicit hint only
    """
    # Validate and trust explicit caller hints if they match our configured groups
    valid_groups = {"fast-model", "balanced-model", "powerful-model", "reasoning-model"}
    if model_hint and model_hint in valid_groups:
        return model_hint
    # Complexity-based routing
    if signals.score < simple_threshold:
        return "fast-model"
    elif signals.score < complex_threshold:
        return "balanced-model"
    else:
        return "powerful-model"