# SPDX-License-Identifier: Apache-2.0
"""Pandora Cohere-Transcribe-2.0 Python SDK (PNPU)."""

from ._runtime import CpuOptions, PnpuOptions, Runtime, RuntimeNativeError
from .errors import (
    AudioTooLongError,
    BackendError,
    CancelledError,
    InvalidInputError,
    ModelLoadError,
    PandoraASRError,
    UnsupportedFeatureError,
)
from .model import (
    SUPPORTED_LANGUAGES,
    SUPPORTED_STYLES,
    ASRModel,
    TranscriptionChunk,
    TranscriptionResult,
    TranscriptionStream,
    WordTimestamp,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "ASRModel",
    "Runtime",
    "CpuOptions",
    "PnpuOptions",
    "RuntimeNativeError",
    "TranscriptionChunk",
    "TranscriptionResult",
    "TranscriptionStream",
    "WordTimestamp",
    "SUPPORTED_LANGUAGES",
    "SUPPORTED_STYLES",
    "PandoraASRError",
    "InvalidInputError",
    "UnsupportedFeatureError",
    "AudioTooLongError",
    "ModelLoadError",
    "BackendError",
    "CancelledError",
]
