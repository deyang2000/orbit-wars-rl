"""Game phase detection for official replay analysis.

Uses step ratio: progress = step / total_steps_in_episode.
  - early:  progress < 0.25
  - mid:    0.25 <= progress < 0.70
  - late:   progress >= 0.70

If total_steps is unknown, uses absolute step thresholds as fallback:
  - early:  step < 150
  - mid:    150 <= step < 350
  - late:   step >= 350
"""

from __future__ import annotations

from typing import Optional


def detect_phase(
    step: int,
    total_steps: Optional[int] = None,
    *,
    observation: Optional[dict] = None,
    configuration: Optional[dict] = None,
) -> dict:
    """Detect game phase and return phase + metadata.

    Returns dict with:
      - phase: 'early' | 'mid' | 'late'
      - method: 'step_ratio' | 'absolute_fallback'
      - progress: float (only if method='step_ratio')
      - step: int
      - total_steps: int | None
    """
    if total_steps is not None and total_steps > 0:
        progress = step / total_steps
        if progress < 0.25:
            phase = "early"
        elif progress < 0.70:
            phase = "mid"
        else:
            phase = "late"
        return {
            "phase": phase,
            "method": "step_ratio",
            "progress": round(progress, 4),
            "step": step,
            "total_steps": total_steps,
        }
    else:
        # Absolute fallback
        if step < 150:
            phase = "early"
        elif step < 350:
            phase = "mid"
        else:
            phase = "late"
        return {
            "phase": phase,
            "method": "absolute_fallback",
            "step": step,
            "total_steps": None,
        }


def detect_phase_simple(step: int, total_steps: Optional[int] = None) -> str:
    """Return just the phase string."""
    return detect_phase(step, total_steps)["phase"]
