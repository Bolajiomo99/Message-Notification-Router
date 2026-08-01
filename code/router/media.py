"""
Media understanding for image posters/screenshots and voice notes.

Images: OCR via pytesseract (deterministic, no API key needed).
Voice notes: pluggable ASR. If a local speech-to-text engine is
installed (openai-whisper or faster-whisper), it is used. Otherwise we
fall back to a clearly-labeled "unavailable" placeholder and the rules
engine relies on metadata (sender/group/business context) alone with a
reduced confidence -- this is honest behavior rather than silently
guessing at audio content.
"""
from __future__ import annotations
import os
import functools

_whisper_model = None


def _get_whisper():
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model
    try:
        import whisper  # openai-whisper, optional dependency
        _whisper_model = whisper.load_model("base")
    except Exception:
        _whisper_model = False
    return _whisper_model


@functools.lru_cache(maxsize=512)
def ocr_image(path: str) -> str:
    """Extract visible text from an image poster/screenshot."""
    if not path or not os.path.exists(path):
        return ""
    try:
        import pytesseract
        from PIL import Image
        try:
            import pillow_avif  # noqa: F401  -- registers AVIF decoder with PIL;
            # some source files are AVIF despite a .jpg extension.
        except Exception:
            pass
        text = pytesseract.image_to_string(Image.open(path))
        return " ".join(text.split())
    except Exception as e:
        return f"[OCR_UNAVAILABLE: {e}]"


@functools.lru_cache(maxsize=512)
def transcribe_voice(path: str) -> str:
    """Transcribe a voice note to text if a local ASR engine is available."""
    if not path or not os.path.exists(path):
        return ""
    model = _get_whisper()
    if model:
        try:
            result = model.transcribe(path)
            return " ".join(result.get("text", "").split())
        except Exception as e:
            return f"[ASR_ERROR: {e}]"
    return "[ASR_UNAVAILABLE: install openai-whisper for transcription]"
