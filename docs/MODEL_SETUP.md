# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its PNPU runtime libraries (`sdk/lib/libpandora_cohere_transcribe.so` and DSP libraries under `sdk/lib/pnpu/`). No separate runtime installation is required.
- System packages: `libsndfile1` and `python3-venv`.

## Targets

A single encrypted PNPU package in `targets/pnpu/` runs across all supported SoCs:

| SoC | Target folder |
| --- | --- |
| QCS8550 | `targets/pnpu` |
| QCS9075 | `targets/pnpu` |
| QCS8625 | `targets/pnpu` |
| QCS8275 | `targets/pnpu` |

## Download

From the Demo root, in the activated environment, download the encrypted `.pnpu` files:

```bash
hf download APLUX-Pandora/Cohere-Transcribe-2.0 --local-dir models --include "targets/pnpu/*"
```

Run `hf auth login` first if the repository is private. `hf download` verifies each file's checksum automatically.

## Folder layout

After the download, `models/` looks like this:

```text
models/
└── targets/
    └── pnpu/
        ├── cohere-transcribe-2.0-Q8_0.pnpu
        └── mmproj-cohere-transcribe-2.0-Q8_0.pnpu
```

## PNPU backend

The SDK loads encrypted `.pnpu` packages directly via explicit paths (`model_file` and `mmproj_file`) and verifies Aidlux LMS authorization at load time:

| File | Role | Quantization |
| --- | --- | --- |
| `models/targets/pnpu/cohere-transcribe-2.0-Q8_0.pnpu` | Multilingual ASR decoder | `Q8_0` |
| `models/targets/pnpu/mmproj-cohere-transcribe-2.0-Q8_0.pnpu` | Audio encoder | `Q8_0` |

Plaintext, tampered, or unencrypted model files are rejected at load time.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `PNPU model authorization rejected` | Run `sudo lms check` and confirm it returns `true`. |
| `Model file not found` or `Audio encoder file not found` | Re-run the `hf download` command above from the Demo root and check `models/targets/pnpu/`. |
| `PNPU backend requires encrypted .pnpu packages` | Use the official `.pnpu` files from `APLUX-Pandora/Cohere-Transcribe-2.0`. |
| `Address already in use` when starting the Web Demo | Stop the existing process or pass `--port 8081`. |
