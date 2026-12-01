from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


FeatureDict = dict[str, Any]


@dataclass(frozen=True)
class StreamExample:
    """Observation visible to classifiers and selectors (no context metadata)."""

    features: FeatureDict
    label: Any


@dataclass(frozen=True)
class EvaluatorExample:
    """Observation enriched with ground-truth context for evaluator use only."""

    example: StreamExample
    context_id: str
    block_index: int
    index_in_block: int


@dataclass(frozen=True)
class BlockSpec:
    """Definition of a single stationary concept block in a stream."""

    block_index: int
    context_id: str
    size: int


class IncrementalClassifier(Protocol):
    """Protocol for incremental classifiers supporting frozen snapshots."""

    def predict_one(self, x: FeatureDict) -> Any:
        ...

    def learn_one(self, x: FeatureDict, y: Any) -> None:
        ...

    def frozen_copy(self) -> IncrementalClassifier:
        ...


@dataclass
class ClassifierSnapshot:
    """Saved classifier state and historical sample from the end of a block.

    `context_id` and `block_index` are retained solely for evaluator scoring
    and must never be exposed to selectors.
    """

    snapshot_id: str
    block_index: int
    context_id: str
    classifier: IncrementalClassifier
    history_samples: list[StreamExample]


@dataclass(frozen=True)
class CandidateView:
    """Context-blind candidate representation passed to selectors."""

    neutral_id: str
    history_samples: list[StreamExample]
    window_predictions: list[Any]


@dataclass(frozen=True)
class SelectionRequest:
    """Input payload for a classifier selection decision after a drift."""

    window_examples: list[StreamExample]
    candidates: list[CandidateView]
    feature_names: list[str]
    class_values: list[Any]
    categorical_features: tuple[str, ...] = ()


@dataclass(frozen=True)
class PythonExecutionTrace:
    """Trace of a single LLM-generated Python execution in the sandbox."""

    iteration: int
    code: str
    stdout: str
    stderr: str
    timed_out: bool
    success: bool
    duration_ms: float


@dataclass(frozen=True)
class SelectionDecision:
    """Output returned by any selector (baseline or LLM)."""

    action: Literal["REUSE", "NEW"]
    chosen_neutral_id: str | None
    raw_response: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    used_python: bool = False
    python_traces: list[PythonExecutionTrace] = field(default_factory=list)
    fallback_used: bool = False
    error: str | None = None
    model_version: str = ""
