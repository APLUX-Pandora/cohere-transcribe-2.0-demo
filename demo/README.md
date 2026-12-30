# Web Demo

Interactive 3-page web application for Cohere-Transcribe-2.0 on PNPU:
- **Live & File**: microphone recording, file upload (WAV/FLAC/OGG), and streaming transcription
- **Multilingual Gallery**: 14 built-in speech samples with one-click transcription
- **Batch Queue**: upload up to 8 audio clips in one batch

## Start

From the Demo root in the activated environment:

```bash
bash demo/run.sh \
  --model-file models/targets/pnpu/cohere-transcribe-2.0-Q8_0.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-cohere-transcribe-2.0-Q8_0.pnpu \
  --port 8080
```

Open `http://<device-ip>:8080/` in your browser.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `--host` | `0.0.0.0` | Listen address |
| `--port` | `8080` | HTTP port |
| `--model-file` | `models/targets/pnpu/cohere-transcribe-2.0-Q8_0.pnpu` | Encrypted `.pnpu` decoder file |
| `--mmproj-file` | `models/targets/pnpu/mmproj-cohere-transcribe-2.0-Q8_0.pnpu` | Encrypted `.pnpu` audio encoder file |
| `--load-threads` | `3` | Parallel initialization threads (`1..16`) |
| `--no-async-init` | off | Disable parallel initialization |
| `--device-id` | `0` | NPU device ID (e.g. `0`, `1`, or `0,1` on dual-NPU devices) |

## Stop

Press `Ctrl+C` in the terminal running the server.
