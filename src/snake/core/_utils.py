"""Utils module for internal use."""

import logging
from types import TracebackType


class DuplicateFilter:
    """Filter away duplicate log messages.

    Modified version of: https://stackoverflow.com/a/31953563/965332.
    """

    def __init__(self, logger: logging.Logger):
        self.msgs: set[str] = set()
        self.logger = logger

    def filter(self, record: logging.LogRecord) -> bool:
        """Keep a record only the first time its message is seen."""
        msg = str(record.msg)
        is_duplicate = msg in self.msgs
        if not is_duplicate:
            self.msgs.add(msg)
        return not is_duplicate

    def __enter__(self) -> None:
        """Install the filter on the logger."""
        self.logger.addFilter(self)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Remove the filter from the logger."""
        self.logger.removeFilter(self)
