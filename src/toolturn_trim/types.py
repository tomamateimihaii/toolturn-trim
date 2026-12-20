"""Public results and structural validation errors."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    format: str
    field: str
    starts: tuple[int, ...]
    calls: tuple[int, ...]
    pinned: tuple[int, ...]


class HistoryError(ValueError):
    """No prompt content or call IDs are included in the error."""

    def __init__(self, code: str, index: int | None = None):
        self.code = code
        self.index = index
        suffix = "" if index is None else f" at item {index}"
        super().__init__(code + suffix)


class BudgetError(ValueError):
    """No permissible cut fits. The report describes the shortest candidate."""

    def __init__(self, report: dict):
        self.report = report
        super().__init__("The required instructions and latest turn exceed the budget")


@dataclass(frozen=True)
class Result:
    request: dict
    report: dict
