#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Batch-transcribe 1 to 8 audio clips using PNPU."""

import argparse
from pathlib import Path

from pandora_cohere_transcribe import ASRModel

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
DEFAULT_AUDIOS = [ASSETS_DIR / "sample_en.wav", ASSETS_DIR / "sample_zh.wav"]
DEFAULT_MODEL = Path("models/targets/pnpu/cohere-transcribe-2.0-Q8_0.pnpu")
DEFAULT_MMPROJ = Path("models/targets/pnpu/mmproj-cohere-transcribe-2.0-Q8_0.pnpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audios",
        nargs="*",
        type=Path,
        help="1 to 8 audio files (each <=35s, default: sample_en.wav and sample_zh.wav)",
    )
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL, help="Path to encrypted .pnpu model file")
    parser.add_argument("--mmproj-file", type=Path, default=DEFAULT_MMPROJ, help="Path to encrypted .pnpu audio encoder file")
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language name or ISO-639-1 code; omit for auto-detect. Supported (14): Arabic (ar), Chinese (zh), Dutch (nl), English (en), French (fr), German (de), Greek (el), Italian (it), Japanese (ja), Korean (ko), Polish (pl), Portuguese (pt), Spanish (es), Vietnamese (vi)",
    )
    parser.add_argument("--style", choices=["verbatim", "clean"], default="verbatim")
    args = parser.parse_args()

    audios = args.audios if args.audios else DEFAULT_AUDIOS
    with ASRModel.from_pretrained(args.model_file, mmproj_file=args.mmproj_file) as model:
        results = model.transcribe_batch(audios, language=args.language, style=args.style)
        for path, res in zip(audios, results):
            print(f"--- {path.name} ({res.duration_s:.2f}s) ---")
            print(res.text)


if __name__ == "__main__":
    main()
