from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from autopilot_vqa.perception.types import RunnerInput, RunnerOutput


class PerceptionRunnerBase(ABC):
    name: str = "base"

    def is_available(self) -> bool:
        return True

    @abstractmethod
    def run(
        self,
        runner_input: RunnerInput,
        frame_loader: Callable[[int], Optional[Any]],
        config: dict[str, Any],
        stage1_context: Optional[dict[str, Any]] = None,
    ) -> RunnerOutput:
        raise NotImplementedError
