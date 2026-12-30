# Python API

`pandora_cohere_transcribe` · Multilingual speech recognition SDK (14 languages) accelerated on PNPU.

## Quick start

```python
from pandora_cohere_transcribe import ASRModel

with ASRModel.from_pretrained(
    "models/targets/pnpu/cohere-transcribe-2.0-Q8_0.pnpu",
    mmproj_file="models/targets/pnpu/mmproj-cohere-transcribe-2.0-Q8_0.pnpu",
) as model:
    result = model.transcribe("examples/assets/sample_en.wav")
    print(result.text, result.finish_reason)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `ASRModel.from_pretrained` | `(model_file, *, mmproj_file=None, async_init=True, load_threads=3, runtime=None)` | `ASRModel` | Load encrypted `.pnpu` model and audio encoder files |
| `ASRModel.transcribe` | `(audio, *, sample_rate=None, language=None, style="verbatim", timestamps=False, channel=None, max_new_tokens=None, prompt=None, hotwords=None)` | `TranscriptionResult` | Transcribe one audio clip |
| `ASRModel.transcribe_batch` | `(audios, *, sample_rates=None, language=None, style="verbatim", timestamps=False, channel=None, max_new_tokens=None, prompt=None, hotwords=None)` | `list[TranscriptionResult]` | Sequentially transcribe 1 to 8 clips reusing loaded weights |
| `ASRModel.transcribe_stream` | `(audio, *, sample_rate=None, language=None, style="verbatim", timestamps=False, channel=None, max_new_tokens=None, prompt=None, hotwords=None)` | `TranscriptionStream` | Stream incremental text chunks while decoding |
| `ASRModel.close` | `()` | `None` | Release the model; safe to call twice |
| `ASRModel.capabilities` | property | `dict[str, Any]` | Read-only backend capability snapshot (`backend`, `model_format`, `async_init`, `load_threads`, `max_audio_seconds`, `timestamps`) |

Hardware configuration (`Runtime`, `CpuOptions`, `PnpuOptions`) is documented in [Runtime](RUNTIME_API.md).

## Parameters

### `ASRModel.from_pretrained`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `model_file` | `str \| PathLike` | required | `.pnpu` file path | Path to the encrypted decoder `.pnpu` package |
| `mmproj_file` | `str \| PathLike` | required | `.pnpu` file path | Path to the encrypted audio encoder `.pnpu` package |
| `async_init` | `bool` | `True` | `True` / `False` | Enable parallel initialization across `load_threads` |
| `load_threads` | `int` | `3` | `1..16` | Number of threads used during parallel initialization |
| `runtime` | `Runtime \| None` | `None` | `Runtime` | Optional hardware settings; `None` applies SDK defaults |

### `ASRModel.transcribe` / `transcribe_stream` / `transcribe_batch`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `audio` | `str \| PathLike \| bytes \| ndarray` | required | file, WAV bytes, or float PCM | Audio file path, WAV bytes, or floating-point NumPy array `(frames,)` or `(frames, channels)` (integer arrays are rejected) |
| `sample_rate` | `int \| None` | `None` | positive Hz | Required for NumPy PCM arrays; decoded automatically for files and WAV bytes |
| `language` | `str \| None` | `None` | See table below | `None` enables automatic language detection; `"auto"` and `""` raise `InvalidInputError` |
| `style` | `str` | `"verbatim"` | `"verbatim"` or `"clean"` | Output formatting style |
| `timestamps` | `bool` | `False` | `True` / `False` | Reserved compatibility flag (`words` is empty on PNPU) |
| `channel` | `int \| None` | `None` | `0..channels-1` | `None` downmixes stereo `(L+R)/2`; required when audio has more than 2 channels |
| `max_new_tokens` | `int \| None` | `None` | `>= 1` (capped at 500) | `None` uses the default limit of 448 tokens |
| `prompt` | `str \| None` | `None` | unsupported | Passing a non-`None` value raises `UnsupportedFeatureError` |
| `hotwords` | `Sequence[str] \| None` | `None` | unsupported | Passing a non-`None` value raises `UnsupportedFeatureError` |

### Supported languages (`language=`)

Passing `language=None` (or omitting `--language` in CLI examples) runs automatic language detection across all 14 verified languages. Passing an explicit name or ISO-639-1 code forces that language; passing `"auto"`, `""`, or an unsupported language raises `InvalidInputError`.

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

## Results and cleanup

### `TranscriptionResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Transcribed text |
| `language` | `str \| None` | Forced or detected language name, or `None` if unknown |
| `duration_s` | `float` | Input audio duration in seconds (`num_frames / sample_rate`) |
| `finish_reason` | `str` | `"stop"` on normal completion, `"length"` when capped by `max_new_tokens` |
| `is_complete` | `bool` | Read-only property (`finish_reason == "stop"`) |
| `encoder_ms` | `float` | Audio encoder execution time in milliseconds |
| `decoder_ms` | `float` | Decoder execution time in milliseconds |
| `decoder_steps` | `int` | Number of decoder steps executed |
| `words` | `list[WordTimestamp]` | Empty list on PNPU |

### Errors

| Exception | When |
| --- | --- |
| `InvalidInputError` | Invalid arguments, integer PCM, bad channel index, or unsupported language/style |
| `UnsupportedFeatureError` | Unsupported options (`prompt`, `hotwords`, unsupported runtime options or unavailable NPU device) |
| `AudioTooLongError` | Audio exceeds single-window duration limit |
| `ModelLoadError` | Missing file, unencrypted/tampered package, architecture mismatch, or LMS authorization failure |
| `BackendError` | NPU execution error |
| `CancelledError` | Streaming transcription cancelled via `stream.cancel()` or early close |

### Lifecycle

Use `ASRModel` and `TranscriptionStream` as context managers (`with`) or call `close()` explicitly. `close()` cancels active streams, waits for in-flight inference to finish, and releases native resources; calling `close()` twice is safe, and calling `transcribe()` after `close()` raises `PandoraASRError`.

## Advanced

- For streaming output, batch processing, and long-audio chunking, see the [examples](../examples/README.md).
- For CPU affinity, PNPU performance modes, and multi-NPU device selection, see [Runtime](RUNTIME_API.md).
