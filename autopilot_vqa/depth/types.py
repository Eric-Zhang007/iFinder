from dataclasses import dataclass
from typing import Optional


@dataclass
class DepthRunnerStatus:
    backend: str
    available: bool
    reason: Optional[str]
