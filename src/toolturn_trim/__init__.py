"""Keep a complete suffix of user turns and every instruction."""

from .core import trim
from .types import BudgetError, HistoryError, Result

__all__ = ["BudgetError", "HistoryError", "Result", "trim"]
