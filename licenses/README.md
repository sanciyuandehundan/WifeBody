# Retained Third-Party Licenses

This directory retains upstream license texts for active and historical components referenced by `WifeBody`. Original paths in the table below identify historical provenance. See [ACKNOWLEDGEMENTS.md](../ACKNOWLEDGEMENTS.md) for the active runtime distribution and model catalog notices.

| File | Applies To |
|---|---|
| [Apache-2.0.txt](Apache-2.0.txt) | Active Apache-2.0 model components (`Qwen3-ASR-0.6B`, `FireRedVAD`, `TurnSense v1.1`, `LiveKit Turn Detector`, `WeSpeaker CAM++`, `CED-Mini`, `PP-OCRv6 Small`, `SigLIP2`, `Zonos3-Mini`) and historical self-trained LoRAs (`models/brain-lora/`, `models/decision/laya-wife/`) |
| [jieba_fast-MIT.txt](jieba_fast-MIT.txt) | Historical wheel `resources/wheels/jieba_fast-0.53-cp310-cp310-win_amd64.whl` |
| [OpenJTalk-BSD.txt](OpenJTalk-BSD.txt) | Open JTalk statically linked in historical wheel `resources/wheels/pyopenjtalk-0.4.1-cp310-cp310-win_amd64.whl` |
| [hts_engine_API-BSD.txt](hts_engine_API-BSD.txt) | `hts_engine` API statically linked in the same historical wheel |
| [AP-BWE-MIT.txt](AP-BWE-MIT.txt) | `scripts/ap_bwe.py` (generator ported from AP-BWE) |

`pyopenjtalk`'s MIT license and the `mei` voice CC BY 3.0 notice are distributed inside that upstream wheel. Microsoft Visual C++ Redistributable (`vc_redist.x64.exe`), when installed separately, is governed by the Microsoft Software License Terms bundled with its installer.
