"""Append encrypted address beacons to the user's own mailbox via IMAP (no SMTP)."""
from __future__ import annotations

import ctypes
import imaplib
import json
import os
import ssl
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from pathlib import Path

from cryptography.exceptions import InvalidTag

from .crypto import b64, now_ms, open_sealed, seal, unb64

_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["mail_beacon"]

PRESETS = {
    "Gmail": "imap.gmail.com",
    "iCloud Mail": "imap.mail.me.com",
    "Outlook": "outlook.office365.com",
    "Yahoo Mail": "imap.mail.yahoo.com",
    "Fastmail": "imap.fastmail.com",
    "Zoho Mail": "imap.zoho.com",
    "Custom IMAP": "",
}

DOMAIN_IMAP_HOSTS = {
    "gmail.com": ("imap.gmail.com", 993),
    "googlemail.com": ("imap.gmail.com", 993),
    "icloud.com": ("imap.mail.me.com", 993),
    "me.com": ("imap.mail.me.com", 993),
    "mac.com": ("imap.mail.me.com", 993),
    "outlook.com": ("outlook.office365.com", 993),
    "hotmail.com": ("outlook.office365.com", 993),
    "live.com": ("outlook.office365.com", 993),
    "msn.com": ("outlook.office365.com", 993),
    "yahoo.com": ("imap.mail.yahoo.com", 993),
    "yahoo.co.jp": ("imap.mail.yahoo.com", 993),
    "ymail.com": ("imap.mail.yahoo.com", 993),
    "fastmail.com": ("imap.fastmail.com", 993),
    "fastmail.fm": ("imap.fastmail.com", 993),
    "zoho.com": ("imap.zoho.com", 993),
    "zohomail.com": ("imap.zoho.com", 993),
    "gmx.com": ("imap.gmx.com", 993),
    "gmx.net": ("imap.gmx.com", 993),
    "gmx.de": ("imap.gmx.com", 993),
    "aol.com": ("imap.aol.com", 993),
    "mail.com": ("imap.mail.com", 993),
}

_NON_PUBLIC_SUFFIXES = (".internal", ".local", ".localhost", ".invalid", ".example", ".test")
_NON_PUBLIC_EXACT = frozenset(("example.com", "example.org", "example.net"))


def _is_public_domain(domain: str) -> bool:
    low = domain.strip().lower()
    if not low or "." not in low or low in _NON_PUBLIC_EXACT:
        return False
    return not any(low.endswith(sfx) for sfx in _NON_PUBLIC_SUFFIXES)


def discover_imap_srv(domain: str) -> tuple[str, int] | None:
    """Discover IMAPS host and port via RFC 6186 DNS SRV (`_imaps._tcp.<domain>`) on Windows."""
    if os.name != "nt" or not _is_public_domain(domain):
        return None
    try:
        class _DnsSrvDataW(ctypes.Structure):
            _fields_ = [
                ("pNameTarget", ctypes.c_wchar_p),
                ("wPriority", ctypes.c_uint16),
                ("wWeight", ctypes.c_uint16),
                ("wPort", ctypes.c_uint16),
                ("Pad", ctypes.c_uint16),
            ]

        class _DnsRecordW(ctypes.Structure):
            pass

        _DnsRecordW._fields_ = [
            ("pNext", ctypes.POINTER(_DnsRecordW)),
            ("pName", ctypes.c_wchar_p),
            ("wType", ctypes.c_uint16),
            ("wDataLength", ctypes.c_uint16),
            ("Flags", ctypes.c_uint32),
            ("dwTtl", ctypes.c_uint32),
            ("dwReserved", ctypes.c_uint32),
            ("Srv", _DnsSrvDataW),
        ]

        dnsapi = ctypes.windll.dnsapi
        dnsapi.DnsQuery_W.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint16,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(_DnsRecordW)),
            ctypes.c_void_p,
        ]
        dnsapi.DnsQuery_W.restype = ctypes.c_int32
        dnsapi.DnsRecordListFree.argtypes = [ctypes.POINTER(_DnsRecordW), ctypes.c_int32]

        result = ctypes.POINTER(_DnsRecordW)()
        status = dnsapi.DnsQuery_W(f"_imaps._tcp.{domain.strip()}", 0x0021, 0, None, ctypes.byref(result), None)
        if status != 0 or not result:
            return None
        best: tuple[int, str, int] | None = None
        try:
            cur = result
            while cur:
                rec = cur.contents
                if rec.wType == 0x0021 and rec.Srv.pNameTarget and rec.Srv.wPort > 0:
                    target = rec.Srv.pNameTarget.rstrip(".")
                    if target and target != ".":
                        cand = (rec.Srv.wPriority, target, int(rec.Srv.wPort))
                        if best is None or cand[0] < best[0]:
                            best = cand
                cur = rec.pNext
        finally:
            dnsapi.DnsRecordListFree(result, 1)
        return (best[1], best[2]) if best else None
    except (OSError, AttributeError):
        return None


def infer_imap_host(email: str, *, allow_srv: bool = True) -> tuple[str, int] | None:
    """Infer IMAP host and TLS port from standard providers or RFC 6186 `_imaps._tcp.<domain>` SRV."""
    if not isinstance(email, str):
        return None
    parts = email.strip().lower().split("@")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    known = DOMAIN_IMAP_HOSTS.get(parts[1])
    if known is not None:
        return known
    if allow_srv:
        return discover_imap_srv(parts[1])
    return None


def _payload(key, dev, here, context):
    body = {k: here[k] for k in ("name", "find", "lan", "away")}
    body["t"] = here.get("t", now_ms())
    return b64(seal(key, body, context + dev))


def _decode(key, dev, text, prefix, context):
    text = text.strip()
    if not text.startswith(prefix):
        raise ValueError(_MSG["wrong_phone"])
    payload = text[len(prefix):]
    data = unb64(payload)
    if len(data) < 28 or b64(data) != payload:
        raise ValueError(_MSG["bad_format"])
    return open_sealed(key, data, context + dev)


def encode_mail_beacon(key, dev, here):
    return f"WME1:{b64(dev)}:" + _payload(key, dev, here, b"wife-mail/1")


def decode_mail_beacon(key, dev, text):
    return _decode(key, dev, text, f"WME1:{b64(dev)}:", b"wife-mail/1")


def encode_here_uri(key, dev, here):
    return f"wife://here?v=1&d={b64(dev)}&p=" + _payload(key, dev, here, b"wife-here/1")


def decode_here_uri(key, dev, uri):
    return _decode(key, dev, uri, f"wife://here?v=1&d={b64(dev)}&p=", b"wife-here/1")


def _quoted(value):
    if any(c in value for c in "\r\n\0"):
        raise ValueError(_MSG["param_newline"])
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _parse_imap_list_row(row: bytes) -> tuple[bytes, bytes] | None:
    if not row.startswith(b"("):
        return None
    end_flags = row.find(b") ")
    if end_flags < 0:
        return None
    flags = row[1:end_flags]
    rest = row[end_flags + 2:]
    if rest.startswith(b"NIL "):
        name = rest[4:]
    elif rest.startswith(b'"'):
        i = 1
        while i < len(rest):
            if rest[i] == 0x5C and i + 1 < len(rest):
                i += 2
                continue
            if rest[i] == 0x22:
                break
            i += 1
        if i >= len(rest) or rest[i + 1:i + 2] != b" ":
            return None
        name = rest[i + 2:]
    else:
        return None
    return (flags, name) if name else None


def drafts(rows):
    named_drafts = None
    for row in rows:
        if isinstance(row, tuple):
            header, literal = row
            row = header.rsplit(b" ", 1)[0] + b" " + _quoted(literal.decode("ascii")).encode()
        if not isinstance(row, bytes):
            continue
        parsed = _parse_imap_list_row(row)
        if parsed is None:
            continue
        flags, raw_name = parsed
        flag_words = flags.lower().split()
        if b"\\noselect" in flag_words:
            continue
        name = raw_name.decode("ascii").strip('"').replace('\\"', '"').replace("\\\\", "\\")
        if b"\\drafts" in flag_words:
            return name
        if name.lower() in ("drafts", "[gmail]/drafts"):
            named_drafts = name
    if named_drafts is None:
        raise imaplib.IMAP4.error(_MSG["no_drafts_mailbox"])
    return named_drafts


def _ok(result):
    status, data = result
    if status != "OK":
        raise imaplib.IMAP4.error(_MSG["imap_failed"])
    return data


class MailBeaconClient:
    def __init__(self, host, user, password, port=993):
        self.host, self.port = host, port
        self.user, self.password = user, password

    def publish(self, devices, here):
        """Update each phone in a single IMAP login; clean only old beacons matching subject and decrypting cleanly."""
        with imaplib.IMAP4_SSL(self.host, self.port, ssl_context=ssl.create_default_context(), timeout=12) as box:
            _quoted(self.password)
            _ok(box.login(_quoted(self.user), self.password))
            folder = drafts(_ok(box.list()))
            mailbox = _quoted(folder)
            _ok(box.select(mailbox))
            for device in devices:
                subject = "[WifeLink] " + b64(device.dev)
                ids = _ok(box.uid("SEARCH", None, "UNDELETED", "SUBJECT", _quoted(subject)))[0].split()
                msg = EmailMessage(policy=policy.SMTP.clone(max_line_length=998))
                msg["Subject"] = subject
                msg.set_content(encode_mail_beacon(device.key, device.dev, here), charset="us-ascii", cte="7bit")
                _ok(box.append(mailbox, r"(\Draft \Seen)", None, msg.as_bytes()))
                for uid in ids:
                    rows = _ok(box.uid("FETCH", uid, "(BODY.PEEK[]<0.8192>)"))
                    raw = next((r[1] for r in rows if isinstance(r, tuple)), None)
                    if not raw:
                        continue
                    old = BytesParser(policy=policy.default).parsebytes(raw)
                    if old["Subject"] != subject or old.get_content_type() != "text/plain":
                        continue
                    try:
                        decode_mail_beacon(device.key, device.dev, old.get_content())
                    except (ValueError, InvalidTag, LookupError):
                        continue
                    _ok(box.uid("STORE", uid, "+FLAGS.SILENT", r"(\Deleted)"))
                    # Without UIDPLUS, leave deletion to server cleanup since plain EXPUNGE removes unrelated mail.
                    if b"UIDPLUS" in box.capabilities:
                        _ok(box.uid("EXPUNGE", uid))
            return folder
