#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Transcribe a single audio file (up to 35s) using PNPU."""

import argparse
from pathlib import Path

from pandora_cohere_transcribe import ASRModel

DEFAULT_AUDIO = Path(__file__).resolve().parents[1] / "assets" / "sample_en.wav"
DEFAULT_MODEL = Path("models/targets/pnpu/cohere-transcribe-2.0-Q8_0.pnpu")
DEFAULT_MMPROJ = Path("models/targets/pnpu/mmproj-cohere-transcribe-2.0-Q8_0.pnpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=DEFAULT_AUDIO,
        help="Path to audio file (<=35s, default: examples/assets/sample_en.wav)",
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

    with ASRModel.from_pretrained(args.model_file, mmproj_file=args.mmproj_file) as model:
        res = model.transcribe(args.audio, language=args.language, style=args.style)
        print(f"Duration:   {res.duration_s:.2f}s (encoder={res.encoder_ms:.1f}ms, decoder={res.decoder_ms:.1f}ms)")
        print(f"Language:   {res.language or 'auto'}")
        print(f"Finish:     {res.finish_reason}")
        print(f"Text:       {res.text}")


if __name__ == "__main__":
    main()
