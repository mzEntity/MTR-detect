"""Application event logging shared by the command-line entry points."""

import logging
from contextlib import contextmanager, ExitStack
from pathlib import Path


@contextmanager
def event_logger(name, log_file, enabled):
    logger = logging.Logger(name, level=logging.INFO)
    logger.disabled = not enabled
    with ExitStack() as stack:
        if enabled:
            path = Path(log_file).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
            for handler in (logging.FileHandler(path, mode="a", encoding="utf-8"),
                            logging.StreamHandler()):
                handler.setFormatter(formatter)
                logger.addHandler(handler)
                stack.callback(handler.close)
                stack.callback(logger.removeHandler, handler)
        yield logger
