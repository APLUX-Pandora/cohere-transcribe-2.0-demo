# C ABI

`sdk/include/pandora_cohere_transcribe.h` · `sdk/lib/libpandora_cohere_transcribe.so` · Multilingual ASR C ABI powered by PNPU.

## Build and link

First install the shared Runtime wheel in your activated environment (`python -m pip install sdk/wheels/pandora_runtime-*.whl`). From the Demo root, compile against the shipped header and single statically-merged library (`sdk/lib/libpandora_cohere_transcribe.so`, with DSP runtime libraries in `sdk/lib/pnpu/`):

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lpandora_cohere_transcribe -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
pct_create_with_options → pct_transcribe / pct_transcribe_batch / pct_transcribe_stream … → pct_result_free → pct_destroy
```

If creation fails, `out_model` remains `NULL`, `out_err` receives an error message (release with `pct_error_free`), and the caller may retry. If transcription fails or is cancelled, free `out_err` with `pct_error_free` and `out_result` with `pct_result_free`; the model handle remains valid.

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `pct_version` | Return SDK version string (`"2.0.0"`) | `const char*` |
| `pct_default_options` | Return default `pct_options_t` struct | `pct_options_t` |
| `pct_create` | Load a `.pnpu` model file (auto-discovers sibling `mmproj-cohere-transcribe-2.0-Q8_0.pnpu`) | `pct_status_t` |
| `pct_create_with_options` | Load `.pnpu` model and audio encoder with JSON options (`model_file`, `mmproj_file`, `async_init`, `load_threads`) | `pct_status_t` |
| `pct_model_capabilities_json` | Return read-only JSON capability string for a loaded model | `const char*` |
| `pct_destroy` | Destroy a model handle (safe on `NULL`) | `void` |
| `pct_transcribe` | Transcribe one float32 PCM clip | `pct_status_t` |
| `pct_transcribe_batch` | Sequentially transcribe 1–8 PCM clips | `pct_status_t` |
| `pct_transcribe_stream` | Stream decoded UTF-8 deltas via callback | `pct_status_t` |
| `pct_supported_languages` | Return array of 14 supported language names | `const char* const*` |
| `pct_result_free` | Free heap fields inside `pct_result_t` | `void` |
| `pct_error_free` | Free `message` inside `pct_error_t` | `void` |

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `PCT_OK` | Success | Read `out_result` and free with `pct_result_free` |
| `PCT_ERR_INVALID_ARG` | Invalid argument, audio format, or language | Fix inputs; free `out_err` |
| `PCT_ERR_UNSUPPORTED` | Unsupported backend, power mode, or NPU device | Adjust options or runtime; free `out_err` |
| `PCT_ERR_AUDIO_TOO_LONG` | Audio exceeds single-window limit | Split audio before calling; free `out_err` |
| `PCT_ERR_MODEL_LOAD` | Missing/invalid `.pnpu` file or LMS authorization failure | Check files and `sudo lms check`; free `out_err` |
| `PCT_ERR_BACKEND` | NPU execution error | Inspect `out_err->message`; free `out_err` |
| `PCT_ERR_CANCELLED` | Stream callback returned non-zero | Free partial `out_result` and `out_err` |
| `PCT_ERR_INTERNAL` | Internal allocation or unexpected error | Inspect `out_err->message`; free `out_err` |

## Threads and ownership

- `pct_model_t*` serializes inference internally; concurrent calls on the same handle execute safely in order. Do not call `pct_destroy` while another thread is using the handle.
- Strings returned by `pct_version`, `pct_supported_languages`, and `pct_model_capabilities_json` are library-owned (do not free); `pct_model_capabilities_json` remains valid until `pct_destroy`.
- All heap fields in `pct_result_t` and `pct_error_t` are owned by the caller and must be freed with `pct_result_free` / `pct_error_free`.

## Example

A complete program is in [examples/c/transcribe_file.c](../examples/c/transcribe_file.c).
