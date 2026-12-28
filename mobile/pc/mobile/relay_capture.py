"""System audio mirroring via WASAPI (Win11 prefers Process Loopback excluding Wife.exe tree to avoid duplicating her voice)."""
from __future__ import annotations

import asyncio
import ctypes
from ctypes import wintypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["relay_capture"]

RATE, FRAME, BYTES = 48000, 480, 1920
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
COMMAND = (sys.executable, "-X", "utf8", "-u", __file__)
WIFE_PROCESS_NAMES = frozenset({"wife.exe", "wife-re.exe"})


def endpoints():
    try:
        result = subprocess.run(COMMAND, capture_output=True, check=True, timeout=5, creationflags=NO_WINDOW)
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def find_wife_pid() -> int | None:
    """Lookup running Wife desktop host PID so Process Loopback excludes its audio subtree."""
    try:
        import psutil
    except ImportError:
        return None
    me = os.getpid()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid = proc.info.get("pid")
            name = str(proc.info.get("name") or "").strip().lower()
            if pid and pid != me and name in WIFE_PROCESS_NAMES:
                return int(pid)
        except (psutil.Error, OSError, ValueError):
            continue
    return None


def _process_loopback_exclude_pid(pid: int, output) -> None:
    """Capture 48 kHz stereo PCM via Windows 11 WASAPI Process Loopback excluding ``pid`` tree."""
    if sys.platform != "win32" or pid <= 0:
        raise OSError("WASAPI process loopback unavailable")

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

        @classmethod
        def from_parts(cls, d1: int, d2: int, d3: int, tail: tuple[int, ...]):
            return cls(d1, d2, d3, (ctypes.c_ubyte * 8)(*tail))

    def guid_bytes(ptr: int) -> bytes:
        return ctypes.string_at(ptr, 16)

    IID_IUNKNOWN = GUID.from_parts(0x00000000, 0x0000, 0x0000, (0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46))
    IID_IAUDIO_CLIENT = GUID.from_parts(0x1CB9AD4C, 0xDBFA, 0x4C32, (0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2))
    IID_IAUDIO_CAPTURE_CLIENT = GUID.from_parts(0xC8ADBD64, 0xE71E, 0x48A0, (0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17))
    IID_HANDLER = GUID.from_parts(0x41D949AB, 0x9862, 0x444A, (0x80, 0xF6, 0xC2, 0x61, 0x33, 0x4D, 0xA5, 0xEB))
    IID_AGILE = GUID.from_parts(0x94EA2B94, 0xE9CC, 0x49E0, (0xC0, 0xFF, 0xEE, 0x64, 0xCA, 0x8F, 0x5B, 0x90))

    VALID_IIDS = {
        bytes(IID_IUNKNOWN),
        bytes(IID_HANDLER),
        bytes(IID_AGILE),
    }

    class ActivationParams(ctypes.Structure):
        _fields_ = [
            ("activation_type", ctypes.c_uint32),
            ("target_process_id", ctypes.c_uint32),
            ("process_loopback_mode", ctypes.c_uint32),
        ]

    class PropVariantBlob(ctypes.Structure):
        _fields_ = [
            ("vt", ctypes.c_uint16),
            ("r1", ctypes.c_uint16),
            ("r2", ctypes.c_uint16),
            ("r3", ctypes.c_uint16),
            ("cbSize", ctypes.c_uint32),
            ("pad", ctypes.c_uint32),
            ("pBlobData", ctypes.c_void_p),
        ]

    class WAVEFORMATEX(ctypes.Structure):
        _pack_ = 2
        _fields_ = [
            ("wFormatTag", ctypes.c_uint16),
            ("nChannels", ctypes.c_uint16),
            ("nSamplesPerSec", ctypes.c_uint32),
            ("nAvgBytesPerSec", ctypes.c_uint32),
            ("nBlockAlign", ctypes.c_uint16),
            ("wBitsPerSample", ctypes.c_uint16),
            ("cbSize", ctypes.c_uint16),
        ]

    ole32 = ctypes.WinDLL("ole32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    mmdevapi = ctypes.WinDLL("Mmdevapi", use_last_error=True)

    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    ole32.CoInitializeEx.restype = ctypes.c_int32
    ole32.CoUninitialize.argtypes = []

    kernel32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, ctypes.c_wchar_p]
    kernel32.CreateEventW.restype = ctypes.c_void_p
    kernel32.SetEvent.argtypes = [ctypes.c_void_p]
    kernel32.SetEvent.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wintypes.BOOL

    mmdevapi.ActivateAudioInterfaceAsync.argtypes = [
        ctypes.c_wchar_p, ctypes.POINTER(GUID), ctypes.POINTER(PropVariantBlob),
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
    ]
    mmdevapi.ActivateAudioInterfaceAsync.restype = ctypes.c_int32

    def vt_slot(obj_ptr: int, index: int, proto):
        vtbl = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.c_void_p))[0]
        fn_ptr = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[index]
        return proto(fn_ptr)

    QI_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    ADDREF_FN = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)
    RELEASE_FN = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)
    COMPLETED_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
    GET_RESULT_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_void_p))

    def com_release(ptr: int | None) -> None:
        if ptr:
            vt_slot(ptr, 2, RELEASE_FN)(ptr)

    hr_com = ole32.CoInitializeEx(None, 0)
    com_inited = hr_com in (0, 1)
    event = kernel32.CreateEventW(None, False, False, None)
    if not event:
        if com_inited:
            ole32.CoUninitialize()
        raise OSError("CreateEventW failed")

    state = {"hr": -1, "client": 0, "refs": 1}

    def on_qi(this, iid_ptr, out_ptr):
        if not out_ptr:
            return -2147467261  # E_POINTER
        out_ptr[0] = None
        if iid_ptr and guid_bytes(iid_ptr) in VALID_IIDS:
            out_ptr[0] = this
            state["refs"] += 1
            return 0
        return -2147467262  # E_NOINTERFACE

    def on_addref(_this):
        state["refs"] += 1
        return state["refs"]

    def on_release(_this):
        state["refs"] = max(0, state["refs"] - 1)
        return state["refs"]

    def on_completed(_this, op_ptr):
        if op_ptr:
            act_hr = ctypes.c_int32(-1)
            activated = ctypes.c_void_p(0)
            hr = vt_slot(op_ptr, 3, GET_RESULT_FN)(op_ptr, ctypes.byref(act_hr), ctypes.byref(activated))
            eff_hr = hr if hr < 0 else act_hr.value
            if eff_hr >= 0 and activated.value:
                cli = ctypes.c_void_p(0)
                eff_hr = vt_slot(activated.value, 0, QI_FN)(
                    activated.value, ctypes.byref(IID_IAUDIO_CLIENT), ctypes.byref(cli)
                )
                com_release(activated.value)
                if eff_hr >= 0 and cli.value:
                    state["client"] = cli.value
            state["hr"] = eff_hr
        kernel32.SetEvent(event)
        return 0

    qi_cb = QI_FN(on_qi)
    addref_cb = ADDREF_FN(on_addref)
    release_cb = RELEASE_FN(on_release)
    completed_cb = COMPLETED_FN(on_completed)

    class HandlerVtable(ctypes.Structure):
        _fields_ = [
            ("QueryInterface", QI_FN),
            ("AddRef", ADDREF_FN),
            ("Release", RELEASE_FN),
            ("ActivateCompleted", COMPLETED_FN),
        ]

    class HandlerObj(ctypes.Structure):
        _fields_ = [("lpVtbl", ctypes.POINTER(HandlerVtable))]

    vtbl = HandlerVtable(qi_cb, addref_cb, release_cb, completed_cb)
    handler = HandlerObj(ctypes.pointer(vtbl))

    params = ActivationParams(1, pid, 1)  # PROCESS_LOOPBACK, EXCLUDE_TARGET_PROCESS_TREE
    prop = PropVariantBlob(65, 0, 0, 0, ctypes.sizeof(ActivationParams), 0, ctypes.addressof(params))
    op = ctypes.c_void_p(0)
    ac = 0
    cc = 0
    cap_event = 0
    try:
        hr = mmdevapi.ActivateAudioInterfaceAsync(
            "VAD\\Process_Loopback",
            ctypes.byref(IID_IAUDIO_CLIENT),
            ctypes.byref(prop),
            ctypes.byref(handler),
            ctypes.byref(op),
        )
        if hr < 0:
            raise OSError(f"ActivateAudioInterfaceAsync failed: 0x{hr & 0xFFFFFFFF:08x}")
        wait = kernel32.WaitForSingleObject(event, 5000)
        if op.value:
            com_release(op.value)
        if wait != 0 or state["hr"] < 0 or not state["client"]:
            raise OSError(f"Process loopback init failed: wait={wait} hr=0x{state['hr'] & 0xFFFFFFFF:08x}")

        ac = state["client"]
        wfx = WAVEFORMATEX(1, 2, RATE, RATE * 4, 4, 16, 0)
        INIT_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(WAVEFORMATEX), ctypes.c_void_p)
        SETEVENT_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
        GETSVC_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))
        START_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
        STOP_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
        NEXTPKT_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
        GETBUF_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64))
        RELBUF_FN = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32)

        flags = 0x00020000 | 0x00040000 | 0x80000000 | 0x08000000  # LOOPBACK | EVENTCALLBACK | AUTOCONVERTPCM | SRC_DEFAULT_QUALITY
        hr = vt_slot(ac, 3, INIT_FN)(ac, 0, flags, 0, 0, ctypes.byref(wfx), None)
        if hr < 0:
            raise OSError(f"IAudioClient::Initialize failed: 0x{hr & 0xFFFFFFFF:08x}")

        cap_event = kernel32.CreateEventW(None, False, False, None)
        if not cap_event:
            raise OSError("CreateEventW failed for capture")
        hr = vt_slot(ac, 13, SETEVENT_FN)(ac, cap_event)
        if hr < 0:
            raise OSError(f"IAudioClient::SetEventHandle failed: 0x{hr & 0xFFFFFFFF:08x}")

        cc_ptr = ctypes.c_void_p(0)
        hr = vt_slot(ac, 14, GETSVC_FN)(ac, ctypes.byref(IID_IAUDIO_CAPTURE_CLIENT), ctypes.byref(cc_ptr))
        if hr < 0 or not cc_ptr.value:
            raise OSError(f"GetService(IAudioCaptureClient) failed: 0x{hr & 0xFFFFFFFF:08x}")
        cc = cc_ptr.value

        hr = vt_slot(ac, 10, START_FN)(ac)
        if hr < 0:
            raise OSError(f"IAudioClient::Start failed: 0x{hr & 0xFFFFFFFF:08x}")

        next_pkt = vt_slot(cc, 5, NEXTPKT_FN)
        get_buf = vt_slot(cc, 3, GETBUF_FN)
        rel_buf = vt_slot(cc, 4, RELBUF_FN)
        output.write(b"OK")
        output.flush()

        buf = bytearray()
        pkt_frames = ctypes.c_uint32(0)
        data_ptr = ctypes.c_void_p(0)
        read_frames = ctypes.c_uint32(0)
        buf_flags = ctypes.c_uint32(0)
        dev_pos = ctypes.c_uint64(0)
        qpc_pos = ctypes.c_uint64(0)
        last_emit = time.monotonic()

        while True:
            kernel32.WaitForSingleObject(cap_event, 20)
            got_audio = False
            while next_pkt(cc, ctypes.byref(pkt_frames)) >= 0 and pkt_frames.value > 0:
                got_audio = True
                read_frames.value = pkt_frames.value
                hr_b = get_buf(
                    cc, ctypes.byref(data_ptr), ctypes.byref(read_frames),
                    ctypes.byref(buf_flags), ctypes.byref(dev_pos), ctypes.byref(qpc_pos),
                )
                if hr_b < 0:
                    raise OSError(f"GetBuffer failed: 0x{hr_b & 0xFFFFFFFF:08x}")
                nbytes = int(read_frames.value) * 4
                if nbytes > 0:
                    if (buf_flags.value & 0x2) or not data_ptr.value:
                        buf.extend(b"\x00" * nbytes)
                    else:
                        buf.extend(ctypes.string_at(data_ptr.value, nbytes))
                rel_buf(cc, read_frames.value)
            while len(buf) >= BYTES:
                output.write(bytes(buf[:BYTES]))
                output.flush()
                del buf[:BYTES]
                last_emit = time.monotonic()
            now_t = time.monotonic()
            if not got_audio and (now_t - last_emit) >= 0.015:
                # Keep 10ms media clock alive even while desktop audio outside Wife is silent
                output.write(b"\x00" * BYTES)
                output.flush()
                last_emit = now_t
    finally:
        if ac:
            try:
                vt_slot(ac, 11, ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p))(ac)
            except Exception:
                pass
        if cc:
            com_release(cc)
        if ac:
            com_release(ac)
        if cap_event:
            kernel32.CloseHandle(cap_event)
        kernel32.CloseHandle(event)
        if com_inited:
            ole32.CoUninitialize()


def _mirror(devices, endpoint, output):
    device = next((d for d in devices if d.isloopback and d.id == endpoint), None)
    if device is None:
        raise OSError(_MSG["endpoint_not_found"])
    with device.recorder(samplerate=RATE, channels=2, blocksize=FRAME) as reader:
        output.write(b"OK")
        output.flush()
        while True:
            block = reader.record(numframes=FRAME)
            output.write(np.clip(block * 32768, -32768, 32767).astype("<i2").tobytes())


async def capture(endpoint, exclude_pid: int | None = None):
    args = [*COMMAND, endpoint]
    if exclude_pid is not None and exclude_pid > 0:
        args.extend(["--exclude-pid", str(exclude_pid)])
    process = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE,
        stderr=subprocess.DEVNULL, limit=BYTES * 3, creationflags=NO_WINDOW,
    )
    try:
        if await asyncio.wait_for(process.stdout.readexactly(2), 5) != b"OK":
            raise OSError(_MSG["endpoint_no_response"])
    except (OSError, EOFError, asyncio.TimeoutError, asyncio.CancelledError) as exc:
        await stop(process)
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise OSError(_MSG["capture_failed"]) from exc
    return process


async def stop(process):
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    # Drain the bounded pipe so Windows can deliver process exit even on a blocked reader.
    await process.communicate()


if __name__ == "__main__":
    import soundcard

    if len(sys.argv) == 1:
        print(json.dumps([(d.id, d.name) for d in soundcard.all_speakers()]))
    else:
        endpoint_id = sys.argv[1]
        pid_arg = None
        if "--exclude-pid" in sys.argv[2:]:
            idx = sys.argv.index("--exclude-pid")
            if idx + 1 < len(sys.argv):
                try:
                    pid_arg = int(sys.argv[idx + 1])
                except ValueError:
                    pid_arg = None
        target_pid = pid_arg if pid_arg and pid_arg > 0 else find_wife_pid()
        if target_pid:
            try:
                _process_loopback_exclude_pid(target_pid, sys.stdout.buffer)
                sys.exit(0)
            except OSError:
                pass
        _mirror(soundcard.all_microphones(include_loopback=True), endpoint_id, sys.stdout.buffer)
