from __future__ import annotations

from dataclasses import dataclass

from .schemas import Phase


@dataclass
class LifecycleEngine:
    phase: Phase = "PLANNING"
    phase_entry_step: int = 0

    def observe(self, step: int, event_type: str, success: bool | None) -> Phase:
        if self.phase == "PLANNING" and (event_type == "tool_call" or step >= 1):
            self.phase = "EXECUTION"
            self.phase_entry_step = step
        elif self.phase == "EXECUTION" and event_type in {"verification", "test_run"}:
            self.phase = "VERIFICATION"
            self.phase_entry_step = step
        elif self.phase == "VERIFICATION" and success is False:
            self.phase = "RECOVERY"
            self.phase_entry_step = step
        elif (
            self.phase == "RECOVERY"
            and success is True
            and event_type in {"tool_call", "test_run", "verification"}
        ):
            self.phase = "VERIFICATION"
            self.phase_entry_step = step
        elif self.phase == "VERIFICATION" and success is True and event_type == "verification":
            self.phase = "COMPLETION"
            self.phase_entry_step = step
        return self.phase
