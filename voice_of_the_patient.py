import hashlib
import logging
import os
import shutil
import struct
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from groq import APIError as GroqAPIError

load_dotenv()

logger = logging.getLogger(__name__)

MIN_AUDIO_SIZE_BYTES = 500
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4"}
MAX_AUDIO_SIZE_MB = 25
REQUEST_TIMEOUT = 30

MIME_TYPE_MAP = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
}

WAV_RIFF_HEADER = b"RIFF"
WAV_WAVE_HEADER = b"WAVE"


def _compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _read_first_bytes(filepath: Path, n: int = 64) -> bytes:
    """Read the first N bytes of a file."""
    with open(filepath, "rb") as f:
        return f.read(n)


def _detect_mime_type(filepath: Path) -> str:
    """Detect MIME type from extension with fallback to magic bytes."""
    ext = filepath.suffix.lower()
    mime = MIME_TYPE_MAP.get(ext)
    if mime:
        return mime

    first_bytes = _read_first_bytes(filepath, 12)
    if first_bytes[:4] == WAV_RIFF_HEADER and first_bytes[8:12] == WAV_WAVE_HEADER:
        return "audio/wav"

    return "application/octet-stream"


def _verify_wav_header(filepath: Path) -> bool:
    """Verify the file has a valid WAV (RIFF/WAVE) header."""
    try:
        with open(filepath, "rb") as f:
            riff = f.read(4)
            if riff != WAV_RIFF_HEADER:
                logger.warning("[Validation] Not RIFF header: %r", riff)
                return False

            f.read(4)  # file size (skip)

            wave = f.read(4)
            if wave != WAV_WAVE_HEADER:
                logger.warning("[Validation] Not WAVE marker: %r", wave)
                return False

            fmt_chunk = f.read(4)
            if fmt_chunk != b"fmt ":
                logger.warning("[Validation] Expected 'fmt ' chunk, got: %r", fmt_chunk)
                return False

            chunk_size_bytes = f.read(4)
            if len(chunk_size_bytes) < 4:
                logger.warning("[Validation] Cannot read fmt chunk size")
                return False
            chunk_size = struct.unpack("<I", chunk_size_bytes)[0]
            if chunk_size < 16:
                logger.warning("[Validation] fmt chunk too small: %d", chunk_size)
                return False

            fmt_data = f.read(chunk_size)
            if len(fmt_data) < chunk_size:
                logger.warning("[Validation] fmt chunk data truncated: got %d, expected %d",
                               len(fmt_data), chunk_size)
                return False

            audio_format = struct.unpack("<H", fmt_data[0:2])[0]
            if audio_format not in (1, 3, 6, 7):
                logger.warning("[Validation] Unexpected WAV audio format: %d", audio_format)

            channels = struct.unpack("<H", fmt_data[2:4])[0]
            sample_rate = struct.unpack("<I", fmt_data[4:8])[0]
            byte_rate = struct.unpack("<I", fmt_data[8:12])[0]
            bits_per_sample = struct.unpack("<H", fmt_data[14:16])[0]

            logger.info("[Validation] WAV header OK: format=%d, channels=%d, rate=%d, bits=%d",
                        audio_format, channels, sample_rate, bits_per_sample)
            return True

    except Exception as e:
        logger.warning("[Validation] WAV header check failed: %s", e)
        return False


def _safe_copy_audio(audio_filepath: Path) -> Path:
    """Copy audio to an isolated temp file to avoid race conditions with Gradio cleanup.

    Returns the path to the copy. Caller is responsible for cleanup.
    """
    ext = audio_filepath.suffix.lower() or ".wav"
    tmp = tempfile.NamedTemporaryFile(
        suffix=ext,
        prefix="groq_audio_",
        delete=False,
    )
    tmp_path = Path(tmp.name)
    tmp.close()

    shutil.copy2(str(audio_filepath), str(tmp_path))

    copy_size = tmp_path.stat().st_size
    original_size = audio_filepath.stat().st_size
    logger.info("[Safety] Copied %s -> %s (original=%d, copy=%d)",
                audio_filepath.name, tmp_path.name, original_size, copy_size)

    if copy_size != original_size:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"File copy mismatch: original={original_size}, copy={copy_size}. "
            "The file may have been modified during copy."
        )

    return tmp_path


def validate_audio_file(audio_filepath):
    """Validate audio file exists, has content, and is valid format.

    Performs:
      - Existence check
      - Extension check
      - Size check (min/max)
      - MIME type detection
      - WAV header verification (for .wav files)
      - SHA-256 hash computation
      - First bytes logging
      - File open/read verification
    """
    logger.info("=" * 50)
    logger.info("[Validation] === AUDIO FILE VALIDATION START ===")
    logger.info("[Validation] Audio path: %s", audio_filepath)

    if audio_filepath is None:
        raise ValueError("No audio received. Please record or upload a voice message.")

    path = Path(audio_filepath)

    if not path.exists():
        logger.error("[Validation] File does NOT exist: %s", audio_filepath)
        raise FileNotFoundError(f"Audio file not found: {audio_filepath}")

    ext = path.suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}"
        )

    size = path.stat().st_size
    size_mb = size / (1024 * 1024)
    logger.info("[Validation] File size: %d bytes (%.2f MB)", size, size_mb)
    logger.info("[Validation] Extension: %s", ext)

    if size_mb > MAX_AUDIO_SIZE_MB:
        raise ValueError(f"Audio file is too large ({size_mb:.1f} MB). Maximum: {MAX_AUDIO_SIZE_MB} MB.")

    if size < MIN_AUDIO_SIZE_BYTES:
        raise ValueError(
            f"Audio file is too small ({size} bytes). "
            "Please record a longer voice message."
        )

    mime_type = _detect_mime_type(path)
    logger.info("[Validation] MIME type: %s", mime_type)

    sha256_hash = _compute_sha256(path)
    logger.info("[Validation] SHA-256: %s", sha256_hash)

    first_bytes = _read_first_bytes(path, 64)
    logger.info("[Validation] First 64 bytes (hex): %s", first_bytes.hex())
    logger.info("[Validation] First 64 bytes (repr): %r", first_bytes)

    if ext == ".wav":
        if not _verify_wav_header(path):
            logger.warning("[Validation] WAV header invalid — file may be corrupted")
    else:
        logger.info("[Validation] Skipping WAV header check (format: %s)", ext)

    try:
        with open(path, "rb") as f:
            test_read = f.read(1024)
            logger.info("[Validation] File open/read OK: read %d bytes", len(test_read))
            if len(test_read) == 0:
                raise ValueError("Audio file is empty (0 bytes readable).")
    except (OSError, IOError) as e:
        logger.error("[Validation] Cannot open/read file: %s", e)
        raise ValueError(f"Audio file cannot be read (possibly locked): {e}") from e

    logger.info("[Validation] === AUDIO FILE VALIDATION PASSED ===")
    logger.info("=" * 50)
    return path


def _validate_api_keys():
    """Validate Groq API key exists."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY. Please set it in your .env file.")
    return api_key


def transcribe_patient_voice(audio_filepath, language=None):
    """Transcribe audio and detect language in a single Groq API call.

    Optimized: performs transcription only. Language is detected from the
    transcript text to avoid a redundant second API call.

    Returns:
        Tuple of (transcript_text, detected_language).
    """
    logger.info("=== TRANSCRIPTION STARTED ===")
    logger.info("[Transcribe] Audio: %s", audio_filepath)

    # --- Phase 2: Validation ---
    validate_audio_file(audio_filepath)
    api_key = _validate_api_keys()

    model_name = os.environ.get("WHISPER_MODEL", "whisper-large-v3")
    logger.info("[Transcribe] Model: %s", model_name)

    # --- Phase 3: Safe copy to avoid Gradio temp file race condition ---
    audio_path = Path(audio_filepath)
    safe_copy_path = None

    try:
        safe_copy_path = _safe_copy_audio(audio_path)
        mime_type = _detect_mime_type(safe_copy_path)
        logger.info("[Transcribe] Safe copy MIME: %s", mime_type)
        logger.info("[Transcribe] Safe copy SHA-256: %s", _compute_sha256(safe_copy_path))

        # --- Phase 7: Safety - single API call ---
        try:
            client = Groq(api_key=api_key, timeout=REQUEST_TIMEOUT)

            with open(safe_copy_path, "rb") as audio_file:
                file_tuple = (safe_copy_path.name, audio_file, mime_type)
                logger.info("[Transcribe] Sending to Groq: filename=%s, mime=%s",
                            safe_copy_path.name, mime_type)
                transcription = client.audio.transcriptions.create(
                    file=file_tuple,
                    model=model_name,
                    language=language,
                )

        except GroqAPIError as e:
            logger.error("[Transcribe] Groq API error (code=%s): %s", e.status_code, str(e))
            if e.status_code == 429:
                raise ValueError("Groq API rate limit exceeded. Please try again in a few moments.") from e
            if e.status_code == 401:
                raise ValueError("Invalid Groq API key. Please check your GROQ_API_KEY.") from e
            raise ValueError(f"Speech transcription failed: {e.message}") from e
        except FileNotFoundError:
            raise
        except Exception as e:
            logger.error("[Transcribe] Unexpected error: %s", str(e))
            raise ValueError(f"Speech transcription failed: {e}") from e

    finally:
        if safe_copy_path and safe_copy_path.exists():
            try:
                safe_copy_path.unlink()
                logger.info("[Transcribe] Cleaned up safe copy: %s", safe_copy_path)
            except OSError as e:
                logger.warning("[Transcribe] Could not delete safe copy %s: %s",
                               safe_copy_path, e)

    text = transcription.text.strip()
    if not text:
        raise ValueError(
            "No speech detected in the audio. "
            "Please speak clearly and try again."
        )

    # --- Detect language from transcript content ---
    detected_lang = _detect_language_from_text(text)
    logger.info("[Transcribe] Detected language: %s", detected_lang)
    logger.info("[Transcribe] Text: '%s'", text[:100])
    logger.info("=== TRANSCRIPTION DONE ===")

    return text, detected_lang


def _detect_language_from_text(text: str) -> str:
    """Detect language from transcript text content (no extra API call).

    Supports: English, Urdu (Nastaliq script), and Roman Urdu.
    """
    # Urdu Nastaliq keywords
    urdu_nastaliq = {
        "کیا", "ہے", "ہیں", "کا", "کی", "کے", "یہ", "وہ", "اور",
        "میں", "کو", "سے", "پر", "نہیں", "ھے", "تھا", "تھی",
    }
    text_lower = text.lower()
    for keyword in urdu_nastaliq:
        if keyword in text_lower:
            return "ur"

    # Roman Urdu keywords (common words spoken in Urdu transliterated to Latin script)
    roman_urdu_keywords = {
        "kya", "hai", "hain", "ka", "ki", "ke", "ye", "wo", "aur",
        "main", "mujhe", "ko", "se", "par", "nahi", "nhi", "thak",
        "ho", "raha", "rahi", "hona", "karna", "bol", "batao",
        "doctor", "dawai", "ilaaj", "takleef", "dard", "khujli",
        "daana", "daane", "chhai", "chhae", "lal", "surkh",
        "skin", "chehra", "haath", "pair", "pet",
    }
    words = set(text_lower.split())
    roman_hits = words & roman_urdu_keywords
    if len(roman_hits) >= 2:
        return "ur"

    return "en"


def record_audio(file_path, timeout=20, phrase_time_limit=None):
    """Record audio from microphone and save as WAV."""
    import speech_recognition as sr

    logger.info("[Record] Recording started...")
    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)
        logger.info("[Record] Start speaking now...")
        audio_data = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
        logger.info("[Record] Recording finished.")

        wav_data = audio_data.get_wav_data()
        audio_path = Path(file_path)
        audio_path.write_bytes(wav_data)
        logger.info("[Record] Saved: %s (%d bytes)", file_path, len(wav_data))
