# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/transcribe_file.py](python/transcribe_file.py) | Transcribe a single audio file (up to 35s) |
| [python/transcribe_stream.py](python/transcribe_stream.py) | Stream decoded tokens incrementally |
| [python/transcribe_batch.py](python/transcribe_batch.py) | Batch-transcribe 1 to 8 audio clips |
| [python/transcribe_long_file.py](python/transcribe_long_file.py) | Transcribe long audio (>35s) with pause-aware chunking |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### transcribe_file.py

Transcribe a single audio clip (default: `examples/assets/sample_en.wav`).

```bash
python examples/python/transcribe_file.py
```

| Option | Default | Effect |
| --- | --- | --- |
| `--model-file` | `models/targets/pnpu/cohere-transcribe-2.0-Q8_0.pnpu` | Encrypted decoder `.pnpu` path |
| `--mmproj-file` | `models/targets/pnpu/mmproj-cohere-transcribe-2.0-Q8_0.pnpu` | Encrypted audio encoder `.pnpu` path |
| `--language` | omitted (auto-detect) | Force one of the 14 supported languages (see Reference below) |
| `--style` | `verbatim` | Output style (`verbatim` or `clean`) |

Output:

```text
Language:   auto
Finish:     stop
Text:       This seems sensible, because the Earth doesn't feel as if it's moving, does it?
```

### transcribe_stream.py

Stream decoded text chunks incrementally as tokens are generated.

```bash
python examples/python/transcribe_stream.py
```

Output:

```text
This seems sensible, because the Earth doesn't feel as if it's moving, does it?
```

### transcribe_batch.py

Transcribe 1 to 8 audio clips sequentially in one batch call (default: `sample_en.wav` and `sample_zh.wav`).

```bash
python examples/python/transcribe_batch.py
```

Output:

```text
--- sample_en.wav ---
This seems sensible, because the Earth doesn't feel as if it's moving, does it?
--- sample_zh.wav ---
场景在金字塔上展示,不同的金字塔被点亮。
```

### transcribe_long_file.py

Split long audio (>35s) at low-energy pauses and transcribe each chunk in order.

```bash
python examples/python/transcribe_long_file.py
```

Output:

```text
[  0.00s -   4.38s] (chunk 1/1): This seems sensible, because the Earth doesn't feel as if it's moving, does it?
```

## Reference

### Supported languages (`--language`)

Omit `--language` (or pass `language=None` in Python) for automatic language detection across all 14 verified languages. Passing `"auto"`, `""`, or an unsupported language raises an error.

| Language | ISO-639-1 code |
| --- | --- |
| `Arabic` | `ar` |
| `Chinese` | `zh` |
| `Dutch` | `nl` |
| `English` | `en` |
| `French` | `fr` |
| `German` | `de` |
| `Greek` | `el` |
| `Italian` | `it` |
| `Japanese` | `ja` |
| `Korean` | `ko` |
| `Polish` | `pl` |
| `Portuguese` | `pt` |
| `Spanish` | `es` |
| `Vietnamese` | `vi` |
