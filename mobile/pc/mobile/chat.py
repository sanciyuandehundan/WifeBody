"""What she says to his phone stays here until the phone says it has it, and what came from his phone is answered once
(protocol.md delivery): one folder per phone in pc/data/chat, one file per item of hers."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .crypto import b64
from .store import _write

_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["chat"]

KEEP = 200                  # her items kept for a phone that doesn't come back; the oldest go first
SEEN = 500                  # ids of his items remembered, so one sent again is not answered twice


def item_id() -> str:
    return b64(os.urandom(8))


def now_ms() -> int:
    return int(time.time() * 1000)


class Outbox:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self._seen_file = folder / "seen.json"
        try:
            self._seen = json.loads(self._seen_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            self._seen = []

    def put(self, item: dict) -> None:
        """Her item, or the same id again with her voice added."""
        name = item.get("id")
        if "her" not in item or not isinstance(name, str) or not name or not name.replace("-", "").replace("_", "").isalnum():
            raise ValueError(_MSG["invalid_message_id"])
        path = self.folder / f"{name}.json"
        if "rev" not in item and path.exists():
            try:
                prev = json.loads(path.read_text(encoding="utf-8"))
                item["rev"] = int(prev.get("rev", 1)) + 1
            except Exception:
                item["rev"] = 2 if item.get("opus") else 1
        _write(path, json.dumps(item, ensure_ascii=False))
        waiting = sorted(self.folder.glob("*.json"), key=os.path.getmtime)
        for old in [f for f in waiting if f != self._seen_file][:-KEEP]:
            old.unlink()

    def got(self, ids) -> None:
        for entry in ids:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("id") or "")
            acked_rev = entry.get("rev")
            if acked_rev is None or not name or not name.replace("-", "").replace("_", "").isalnum():
                continue
            path = self.folder / f"{name}.json"
            if not path.exists():
                continue
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
                if int(stored.get("rev", 1)) > int(acked_rev):
                    continue
            except (ValueError, TypeError, AttributeError):
                continue
            path.unlink(missing_ok=True)

    def waiting(self) -> list[dict]:
        items = []
        for path in self.folder.glob("*.json"):
            if path == self._seen_file:
                continue
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(obj, dict) or not obj.get("id") or not isinstance(obj.get("t"), (float, int)) or "her" not in obj:
                    raise ValueError
                items.append(obj)
            except ValueError:
                path.replace(path.with_suffix(".invalid"))
        return sorted(items, key=lambda item: item["t"])

    def enqueue(self, item: dict) -> bool:
        inbox = self.folder / "incoming"
        inbox.mkdir(exist_ok=True)
        name = item["id"]
        if not name.replace("-", "").replace("_", "").isalnum():
            raise ValueError(_MSG["invalid_message_id"])
        path = inbox / f"{name}.json"
        # Keep the initially acknowledged message and recipient role on reconnect; do not overwrite pending requests.
        if path.exists():
            return False
        _write(path, json.dumps(item, ensure_ascii=False))
        return True

    def incoming(self) -> list[dict]:
        items = [json.loads(p.read_text(encoding="utf-8"))
                 for p in (self.folder / "incoming").glob("*.json")]
        return sorted(items, key=lambda it: it.get("t", 0))

    def seen(self, name: str) -> bool:
        return name in self._seen

    def remember(self, name: str) -> None:
        """His item `name` reached her: sent again, it is only confirmed."""
        self._seen = self._seen[-(SEEN - 1):] + [name]
        _write(self._seen_file, json.dumps(self._seen))
        (self.folder / "incoming" / f"{name}.json").unlink(missing_ok=True)
