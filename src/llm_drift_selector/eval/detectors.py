from __future__ import annotations

import math
from collections import deque
from typing import Protocol

from river import drift
from scipy.stats import norm


class DriftDetector(Protocol):
    """Protocol for streaming error-rate drift detectors."""

    def update(self, error: int) -> bool:
        """Feed `error` (0 or 1) and return True if drift is detected at this step."""
        ...

    def reset(self) -> None:
        ...


class ADWINErrorDetector:
    """Wrapper around River's ADWIN comparing error rates across consecutive windows."""

    def __init__(
        self,
        delta: float = 0.05,
        clock: int = 16,
        grace_period: int = 30,
    ) -> None:
        self.delta = delta
        self.clock = clock
        self.grace_period = grace_period
        self._steps = 0
        self._adwin = drift.ADWIN(delta=delta, clock=clock)

    def update(self, error: int) -> bool:
        self._steps += 1
        self._adwin.update(error)
        if self._steps < self.grace_period:
            return False
        return bool(self._adwin.drift_detected)

    def reset(self) -> None:
        self._steps = 0
        self._adwin = drift.ADWIN(delta=self.delta, clock=self.clock)


class TwoWindowZTestDetector:
    """Statistical two-proportion Z-test comparing error rates in consecutive periods."""

    def __init__(
        self,
        window_size: int = 100,
        alpha: float = 0.01,
        step: int = 10,
    ) -> None:
        if window_size <= 0 or step <= 0:
            raise ValueError("window_size and step must be positive")
        self.window_size = window_size
        self.alpha = alpha
        self.step = step
        self._z_crit = float(norm.ppf(1.0 - alpha))
        self._buffer: deque[int] = deque(maxlen=2 * window_size)
        self._steps_since_reset = 0

    def update(self, error: int) -> bool:
        self._buffer.append(int(error))
        self._steps_since_reset += 1
        if len(self._buffer) < 2 * self.window_size:
            return False
        if self._steps_since_reset % self.step != 0:
            return False

        vals = list(self._buffer)
        prev = vals[: self.window_size]
        curr = vals[self.window_size :]
        p_prev = sum(prev) / self.window_size
        p_curr = sum(curr) / self.window_size
        if p_curr <= p_prev:
            return False

        p_pool = (sum(prev) + sum(curr)) / (2 * self.window_size)
        se = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (2.0 / self.window_size)))
        z_stat = (p_curr - p_prev) / se
        return z_stat > self._z_crit

    def reset(self) -> None:
        self._buffer.clear()
        self._steps_since_reset = 0
