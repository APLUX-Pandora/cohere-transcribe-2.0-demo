# SPDX-License-Identifier: Apache-2.0
"""Exception hierarchy for the Pandora Cohere-Transcribe-2.0 SDK."""


class PandoraASRError(RuntimeError):
    """Base exception for Pandora ASR SDK errors."""


class InvalidInputError(PandoraASRError, ValueError):
    """Raised when input arguments, audio format, or language are invalid."""


class UnsupportedFeatureError(PandoraASRError, NotImplementedError):
    """Raised when a caller requests an unsupported feature or backend option."""


class AudioTooLongError(PandoraASRError, ValueError):
    """Raised when input audio exceeds the model's 35.0-second single-window limit."""


class ModelLoadError(PandoraASRError):
    """Raised when loading encrypted model packages or backend plugins fails."""


class BackendError(PandoraASRError):
    """Raised when the underlying NPU backend returns an execution error."""


class CancelledError(PandoraASRError):
    """Raised when a streaming transcription is cancelled before completion."""
