"""Deterministic lifecycle phase tracking for agent trajectories."""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import Phase

LIFECYCLE_VERSION = "1.1.0"
VERIFICATION_EVENTS = {"verification", "test_run", "test_failure"}


@dataclass
class LifecycleEngine:
    phase: Phase = "PLANNING"
    phase_entry_step: int = 0

    def enter(self, phase: Phase, step: int) -> Phase:
        """Force a transition (e.g. into RECOVERY when an intervention is issued)."""
        if phase != self.phase:
            self.phase, self.phase_entry_step = phase, step
        return self.phase

    def observe(self, step: int, event_type: str, success: bool | None) -> Phase:
        phase = self.phase
        if phase == "PLANNING" and (event_type == "tool_call" or step >= 1):
            return self.enter("EXECUTION", step)
        if phase == "EXECUTION" and event_type in VERIFICATION_EVENTS:
            return self.enter("VERIFICATION", step)
        if phase == "VERIFICATION" and success is False:
            return self.enter("RECOVERY", step)
        if (
            phase == "RECOVERY"
            and success is True
            and event_type in {"tool_call", "test_run", "verification"}
        ):
            return self.enter("VERIFICATION", step)
        if phase == "VERIFICATION" and success is True and event_type == "verification":
            return self.enter("COMPLETION", step)
        return phase
