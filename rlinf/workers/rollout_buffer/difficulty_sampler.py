# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Online hierarchical difficulty-aware prompt sampler for heterogeneous multi-env RL.

Designed to be toggled on/off via ``rollout_buffer.difficulty_sampler.enabled``:
- When enabled: tracks EMA success rate per ``task_name`` (4-bucket frontier
  weighting: Frontier/Unvisited > Stretch > Mastered > Cold-Zero) plus per-sample
  (``sample_idx`` / ``query_id``) exponential backoff cooldown on consecutive
  all-0 or all-1 equal-reward drops.
- When disabled: ``RolloutBuffer`` falls back to standard uniform random sampling
  over each active Stage environment's dataset.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class DifficultySamplerConfig:
    enabled: bool = False
    ema_alpha: float = 0.3
    frontier_low: float = 0.10
    frontier_high: float = 0.85
    frontier_weight: float = 1.0
    stretch_weight: float = 0.45
    mastered_weight: float = 0.15
    cold_zero_weight: float = 0.10
    cold_zero_threshold: int = 3
    max_cooldown_steps: int = 16

    @classmethod
    def from_cfg(cls, raw: Any) -> "DifficultySamplerConfig":
        if not raw:
            return cls()
        return cls(
            enabled=bool(raw.get("enabled", False)),
            ema_alpha=float(raw.get("ema_alpha", 0.3)),
            frontier_low=float(raw.get("frontier_low", 0.10)),
            frontier_high=float(raw.get("frontier_high", 0.85)),
            frontier_weight=float(raw.get("frontier_weight", 1.0)),
            stretch_weight=float(raw.get("stretch_weight", 0.45)),
            mastered_weight=float(raw.get("mastered_weight", 0.15)),
            cold_zero_weight=float(raw.get("cold_zero_weight", 0.10)),
            cold_zero_threshold=max(1, int(raw.get("cold_zero_threshold", 3))),
            max_cooldown_steps=max(1, int(raw.get("max_cooldown_steps", 16))),
        )


def _extract_subtask_name(row: Any, fallback_idx: int) -> str:
    """Extract canonical subtask key (task_name or suite:task) from a dict or DatasetItem."""
    if isinstance(row, dict):
        answer = row.get("answer")
        qid = row.get("query_id")
        meta = row.get("meta")
    else:
        answer = getattr(row, "answer", None)
        qid = getattr(row, "query_id", None)
        meta = getattr(row, "meta", None)

    if isinstance(answer, list) and answer:
        answer = answer[0]
    if isinstance(answer, str):
        try:
            parsed = json.loads(answer)
            if isinstance(parsed, dict):
                if parsed.get("task_name"):
                    return str(parsed["task_name"])
                if parsed.get("suite") is not None and parsed.get("task") is not None:
                    return f"{parsed['suite']}:t{parsed['task']}"
        except Exception:
            pass
    elif isinstance(answer, dict):
        if answer.get("task_name"):
            return str(answer["task_name"])
        if answer.get("suite") is not None and answer.get("task") is not None:
            return f"{answer['suite']}:t{answer['task']}"

    if not qid and isinstance(meta, dict):
        qid = meta.get("query_id")
    if isinstance(qid, str) and qid:
        return qid.rsplit("-", 1)[0]
    return f"sample_{fallback_idx}"


class HierarchicalDifficultySampler:
    """Per-environment hierarchical frontier sampler with checkpoint serialization."""

    def __init__(
        self,
        sub_dataset: Any,
        config: DifficultySamplerConfig,
        *,
        seed: int = 1,
    ) -> None:
        self.config = config
        self.dataset = sub_dataset
        self._rng = random.Random(int(seed))
        self.num_samples = len(sub_dataset)
        if self.num_samples <= 0:
            raise ValueError("HierarchicalDifficultySampler requires a nonempty dataset")

        # Map dataset index -> subtask bucket and subtask -> list of dataset indices.
        self._idx_to_subtask: list[str] = []
        self._subtask_to_indices: dict[str, list[int]] = {}
        raw_items = getattr(sub_dataset, "data", None)
        for i in range(self.num_samples):
            row = raw_items[i] if isinstance(raw_items, Sequence) else sub_dataset[i]
            st = _extract_subtask_name(row, i)
            self._idx_to_subtask.append(st)
            self._subtask_to_indices.setdefault(st, []).append(i)
        self._subtasks: list[str] = sorted(self._subtask_to_indices.keys())

        # Per-subtask online EMA statistics.
        self._task_ema: dict[str, float] = {}
        self._task_visits: dict[str, int] = {}
        self._task_zero_streak: dict[str, int] = {}

        # Per-sample (query_id / dataset index) consecutive equal-reward cooldown.
        self._sample_equal_streak: dict[int, int] = {}
        self._sample_cooldown_until: dict[int, int] = {}
        self._total_sampled = 0

    def _task_weight(self, subtask: str) -> float:
        cfg = self.config
        visits = self._task_visits.get(subtask, 0)
        if visits == 0:
            return cfg.frontier_weight
        p = self._task_ema[subtask]
        zero_streak = self._task_zero_streak.get(subtask, 0)
        if p <= 0.0 and zero_streak >= cfg.cold_zero_threshold:
            return cfg.cold_zero_weight
        if cfg.frontier_low <= p <= cfg.frontier_high:
            return cfg.frontier_weight
        if p < cfg.frontier_low:
            return cfg.stretch_weight
        return cfg.mastered_weight

    def sample_index(self, current_step: int) -> int:
        """Draw one dataset index prioritizing the learning frontier and skipping cooled seeds."""
        eligible_tasks: list[str] = []
        eligible_weights: list[float] = []
        eligible_pools: list[list[int]] = []

        for st in self._subtasks:
            indices = self._subtask_to_indices[st]
            ready = [
                idx
                for idx in indices
                if self._sample_cooldown_until.get(idx, 0) <= current_step
            ]
            if ready:
                eligible_tasks.append(st)
                eligible_weights.append(self._task_weight(st))
                eligible_pools.append(ready)

        if not eligible_tasks:
            # All samples currently in cooldown: relax cooldown and sample by task weight.
            eligible_tasks = self._subtasks
            eligible_weights = [self._task_weight(st) for st in eligible_tasks]
            eligible_pools = [self._subtask_to_indices[st] for st in eligible_tasks]

        chosen_pos = self._rng.choices(
            range(len(eligible_tasks)), weights=eligible_weights, k=1
        )[0]
        pool = eligible_pools[chosen_pos]
        self._total_sampled += 1
        return self._rng.choice(pool)

    def record_outcome(
        self,
        sample_idx: int,
        rewards: Sequence[float] | None,
        current_step: int,
    ) -> None:
        """Update task EMA and sample cooldown from a completed group's rewards."""
        if not (0 <= sample_idx < self.num_samples) or not rewards:
            return
        vals = [float(r) for r in rewards]
        mean_r = sum(vals) / len(vals)
        all_equal = min(vals) == max(vals)
        subtask = self._idx_to_subtask[sample_idx]

        # Update task-level EMA.
        alpha = self.config.ema_alpha
        if subtask not in self._task_ema:
            self._task_ema[subtask] = mean_r
        else:
            self._task_ema[subtask] = (1.0 - alpha) * self._task_ema[subtask] + alpha * mean_r
        self._task_visits[subtask] = self._task_visits.get(subtask, 0) + 1
        if all_equal and mean_r <= 0.0:
            self._task_zero_streak[subtask] = self._task_zero_streak.get(subtask, 0) + 1
        else:
            self._task_zero_streak[subtask] = 0

        # Update sample-level exponential backoff cooldown on consecutive equal-reward drops.
        if all_equal:
            streak = self._sample_equal_streak.get(sample_idx, 0) + 1
            self._sample_equal_streak[sample_idx] = streak
            if streak >= self.config.cold_zero_threshold:
                backoff = min(
                    2 ** (streak - self.config.cold_zero_threshold),
                    self.config.max_cooldown_steps,
                )
                self._sample_cooldown_until[sample_idx] = current_step + backoff
        else:
            self._sample_equal_streak.pop(sample_idx, None)
            self._sample_cooldown_until.pop(sample_idx, None)

    def metrics(self, current_step: int) -> dict[str, float]:
        cooling = sum(
            1 for until in self._sample_cooldown_until.values() if until > current_step
        )
        frontier = sum(
            1
            for st in self._subtasks
            if st in self._task_ema
            and self.config.frontier_low <= self._task_ema[st] <= self.config.frontier_high
        )
        return {
            "cooling_samples": float(cooling),
            "frontier_subtasks": float(frontier),
            "visited_subtasks": float(len(self._task_visits)),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng_state": self._rng.getstate(),
            "task_ema": dict(self._task_ema),
            "task_visits": dict(self._task_visits),
            "task_zero_streak": dict(self._task_zero_streak),
            "sample_equal_streak": dict(self._sample_equal_streak),
            "sample_cooldown_until": dict(self._sample_cooldown_until),
            "total_sampled": self._total_sampled,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "rng_state" in state:
            self._rng.setstate(state["rng_state"])
        self._task_ema = {str(k): float(v) for k, v in state.get("task_ema", {}).items()}
        self._task_visits = {
            str(k): int(v) for k, v in state.get("task_visits", {}).items()
        }
        self._task_zero_streak = {
            str(k): int(v) for k, v in state.get("task_zero_streak", {}).items()
        }
        self._sample_equal_streak = {
            int(k): int(v) for k, v in state.get("sample_equal_streak", {}).items()
        }
        self._sample_cooldown_until = {
            int(k): int(v) for k, v in state.get("sample_cooldown_until", {}).items()
        }
        self._total_sampled = int(state.get("total_sampled", 0))
