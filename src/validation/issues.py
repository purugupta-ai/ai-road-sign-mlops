"""Shared issue model used by every validation check."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

CRITICAL = "CRITICAL"   # the data cannot be trusted: the pipeline must stop
WARNING = "WARNING"     # reported and handled by a documented rule
INFO = "INFO"           # a fact worth recording


@dataclass(frozen=True)
class Issue:
    check: str        # short name of the check, e.g. "checksum_mismatch"
    severity: str
    image_id: str     # empty for dataset-level issues
    detail: str


class IssueLog:
    """Collects the issues found by all checks."""

    def __init__(self) -> None:
        self.items: list[Issue] = []

    def add(self, check: str, severity: str, image_id: str = "", detail: str = "") -> None:
        self.items.append(Issue(check, severity, image_id, detail))

    def count(self, severity: str | None = None, check: str | None = None) -> int:
        return sum(
            1 for i in self.items
            if (severity is None or i.severity == severity)
            and (check is None or i.check == check)
        )

    @property
    def has_critical(self) -> bool:
        return any(i.severity == CRITICAL for i in self.items)

    def checks(self) -> set[str]:
        return {i.check for i in self.items}

    def summary(self) -> dict[str, dict[str, int]]:
        """{check: {CRITICAL: n, WARNING: n, INFO: n}} sorted by check name."""
        out: dict[str, dict[str, int]] = defaultdict(lambda: {CRITICAL: 0, WARNING: 0, INFO: 0})
        for issue in self.items:
            out[issue.check][issue.severity] += 1
        return dict(sorted(out.items()))