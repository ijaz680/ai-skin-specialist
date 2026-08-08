import logging
import os
import platform
import subprocess
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DOCTOR_AUDIO = BASE_DIR / "doctor_response.mp3"

GTTS_LANG_MAP = {"en": "en", "ur": "ur"}


def convert_text_to_doctor_audio(text, output_filepath=DEFAULT_DOCTOR_AUDIO, language="en"):
    """Convert doctor response text to speech."""
    logger.info("=== TTS STARTED ===")
    logger.info("Language: %s, Text length: %d", language, len(text) if text else 0)

    if not text or not text.strip():
        raise ValueError("No text provided for audio generation.")

    output_filepath = Path(output_filepath)

    if language == "ur":
        logger.info("Using gTTS for Urdu")
        return _generate_gtts(text, output_filepath, language)

    return _generate_deepgram(text, output_filepath)


def _generate_deepgram(text, output_filepath):
    """Generate audio using Deepgram TTS."""
    from deepgram import DeepgramClient

    deepgram_api_key = os.environ.get("DEEPGRAM_API_KEY")
    if not deepgram_api_key:
        logger.warning("Missing DEEPGRAM_API_KEY, falling back to gTTS")
        return _generate_gtts(text, output_filepath, "en")

    try:
        logger.info("Calling Deepgram TTS...")
        deepgram = DeepgramClient(api_key=deepgram_api_key)
        audio = deepgram.speak.v1.audio.generate(
            text=text,
            model=os.environ.get("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en"),
            encoding="mp3",
        )

        with output_filepath.open("wb") as file:
            for chunk in audio:
                file.write(chunk)

        logger.info("Deepgram TTS completed: %s (%d bytes)",
                     output_filepath, output_filepath.stat().st_size)
        logger.info("=== TTS DONE ===")
        return output_filepath

    except Exception as e:
        logger.warning("Deepgram TTS failed (%s), falling back to gTTS", e)
        return _generate_gtts(text, output_filepath, "en")


def _generate_gtts(text, output_filepath, language="en"):
    """Generate audio using gTTS."""
    from gtts import gTTS

    lang_code = GTTS_LANG_MAP.get(language, "en")
    logger.info("Generating gTTS audio (lang=%s)...", lang_code)

    tts = gTTS(text=text, lang=lang_code, slow=False)
    tts.save(str(output_filepath))

    logger.info("gTTS audio saved: %s (%d bytes)",
                output_filepath, output_filepath.stat().st_size)
    logger.info("=== TTS DONE ===")
    return output_filepath


def play_audio(audio_filepath):
    """Play audio file using system default player."""
    audio_filepath = str(audio_filepath)
    os_name = platform.system()

    try:
        if os_name == "Darwin":
            subprocess.run(["afplay", audio_filepath], check=False)
        elif os_name == "Windows":
            os.startfile(audio_filepath)
        else:
            subprocess.run(["xdg-open", audio_filepath], check=False)
    except Exception as e:
        logger.error("Failed to play audio: %s", e)
