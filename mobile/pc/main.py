"""Built-in mobile communication service for WifeBody."""
from __future__ import annotations

import asyncio
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    (ROOT / "data").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        handlers=[RotatingFileHandler(ROOT / "data" / "mobile.log", maxBytes=2_000_000,
                                                      backupCount=1, encoding="utf-8")])
    from mobile.control import serve

    asyncio.run(serve(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
