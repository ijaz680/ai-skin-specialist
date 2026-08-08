import base64
import hashlib
import logging
import os
import re
import time
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from groq import APIError as GroqAPIError
from PIL import Image

load_dotenv()

logger = logging.getLogger(__name__)

LANGUAGE_NAMES = {"en": "English", "ur": "Urdu"}

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_IMAGE_SIZE_MB = 20
MAX_VIDEO_SIZE_MB = 100
MAX_IMAGE_DIMENSION = 1024
JPEG_QUALITY = 75
REQUEST_TIMEOUT = 60

_image_cache: dict[str, str] = {}


def _strip_thinking(text: str) -> str:
    """Strip thinking/reasoning blocks from model output.

    The Qwen model often dumps reasoning before the actual answer.
    This function finds and returns only the final doctor response.
    """
    if not text or not text.strip():
        return text

    cleaned = text.strip()

    # Step 1: Remove closed <think>...</think> blocks
    cleaned = re.sub(r"<thinking>.*?</thinking>\s*", "", cleaned, flags=re.DOTALL).strip()

    # Step 2: Handle unclosed <think> — take everything after the last <think> block
    if "<think>" in cleaned:
        parts = cleaned.split("<think>")
        last_part = parts[-1]
        nl = last_part.find("\n")
        if nl != -1:
            cleaned = last_part[nl:].strip()
        else:
            cleaned = last_part.strip()

    # Step 3: Aggressively extract the actual doctor response
    # The model puts the real answer at the very end after all reasoning
    reasoning_patterns = [
        "thinking process", "analyze the request", "analyze user",
        "role:", "roleplaying", "constraint", "scenario:", "plan:",
        "step ", "let me", "first,", "i need to", "i should", "i must",
        "drafting", "refining", "checking", "verifying", "here's a thinking",
        "user wants me", "my role", "the input is", "self-correction",
        "strategy:", "decision:", "alternative", "specific instructions:",
        "confidence score", "mental sandbox", "constraint checklist",
        "attempt 1", "attempt 2", "attempt 3", "revised draft:",
        "final polish", "final check", "draft:", "revised draft",
        "refined strategy", "safe approach", "actually,",
        "one detail:", "review against", "looks good",
        "wait,", "correction", "alternative interpretation",
        "based on the", "looking at the", "looking closely",
        "the image", "the prompt", "the patient", "the user",
        "if i say", "should i", "will i", "fits all criteria",
        "this looks", "does it", "is it", "has the", "can the",
    ]

    paragraphs = [p.strip() for p in cleaned.split("\n") if p.strip()]

    for i in range(len(paragraphs) - 1, -1, -1):
        para_lower = paragraphs[i].lower().strip()
        if re.match(r"^[\d\.\)\-*•]\s", para_lower):
            continue
        is_reasoning = any(m in para_lower for m in reasoning_patterns)
        if is_reasoning:
            continue
        if len(paragraphs[i]) < 15:
            continue
        answer_lines = [paragraphs[i]]
        for j in range(i - 1, max(-1, i - 4), -1):
            prev_lower = paragraphs[j].lower().strip()
            if re.match(r"^[\d\.\)\-*•]\s", prev_lower):
                break
            if any(m in prev_lower for m in reasoning_patterns):
                break
            if len(paragraphs[j]) < 10:
                break
            answer_lines.insert(0, paragraphs[j])
        result = "\n".join(answer_lines).strip()
        if len(result) > 15:
            return result

    if paragraphs:
        return paragraphs[-1].strip()

    return cleaned


def _compute_file_hash(filepath: str) -> str:
    """Compute SHA-256 hash of a file for caching."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _validate_file(filepath: str, allowed_extensions: set, max_size_mb: int, label: str) -> Path:
    """Validate file exists, has allowed extension, and is within size limits."""
    logger.info("[Validation] Validating %s: %s", label, filepath)

    if not filepath:
        raise ValueError(f"Please upload a {label}.")

    path = Path(filepath)

    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {filepath}")

    ext = path.suffix.lower()
    if ext not in allowed_extensions:
        raise ValueError(
            f"Unsupported {label} format '{ext}'. "
            f"Allowed formats: {', '.join(sorted(allowed_extensions))}"
        )

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > max_size_mb:
        raise ValueError(
            f"{label} is too large ({size_mb:.1f} MB). Maximum allowed: {max_size_mb} MB."
        )

    if path.stat().st_size == 0:
        raise ValueError(f"{label} file is empty.")

    logger.info("[Validation] %s OK: %s (%.1f MB)", label, path.name, size_mb)
    return path


def _validate_image(filepath: str) -> Path:
    """Validate image file and check if it can be opened."""
    path = _validate_file(filepath, ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_SIZE_MB, "image")

    try:
        img = Image.open(str(path))
        img.verify()
        logger.info("[Validation] Image verified OK: %s", path.name)
    except Exception as e:
        raise ValueError(f"Image file is corrupted or cannot be opened: {path.name}") from e

    return path


def _validate_video(filepath: str) -> Path:
    """Validate video file."""
    return _validate_file(filepath, ALLOWED_VIDEO_EXTENSIONS, MAX_VIDEO_SIZE_MB, "video")


def _validate_audio(filepath: str) -> Path:
    """Validate audio file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {filepath}")
    if path.stat().st_size < 500:
        raise ValueError("Audio file is too short. Please record a longer voice message.")
    return path


def _validate_inputs(patient_text: str, image_filepath: str, video_filepath: str) -> None:
    """Validate all inputs before any API call."""
    logger.info("[Validation] Validating all inputs...")

    has_image = bool(image_filepath)
    has_video = bool(video_filepath)

    if not has_image and not has_video:
        raise ValueError("Please upload a skin image for analysis.")

    if not patient_text or not patient_text.strip():
        raise ValueError("Please describe your skin concern.")

    logger.info("[Validation] All inputs OK")


def _validate_api_keys() -> str:
    """Validate required API keys exist."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY. Please set it in your .env file.")
    return api_key


def encode_image_for_groq(filepath: str) -> str:
    """Encode image to base64 with compression and caching."""
    file_hash = _compute_file_hash(filepath)

    if file_hash in _image_cache:
        logger.info("[Cache] Image hit for hash: %s", file_hash[:12])
        return _image_cache[file_hash]

    logger.info("[Image] Encoding and compressing: %s", filepath)
    start = time.time()

    img = Image.open(filepath)
    img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION))

    buffer = BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

    elapsed = time.time() - start
    logger.info("[Image] Encoded in %.2fs, size: %.1f KB", elapsed, len(encoded) / 1024)

    _image_cache[file_hash] = encoded
    return encoded


def choose_visual_input(image_path=None, video_path=None):
    """Determine which visual input to use. Image takes priority."""
    if image_path:
        return "image", Path(image_path)
    if video_path:
        return "video", Path(video_path)
    return None, None


def extract_key_frames(video_path, max_frames=3):
    """Extract key frames from video for analysis."""
    import cv2

    logger.info("[Video] Extracting frames from: %s", video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("[Video] Could not open video file")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        logger.warning("[Video] Video has no frames")
        return []

    step = max(1, total_frames // max_frames)
    frames = []

    for idx in range(0, total_frames, step):
        if len(frames) >= max_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pil_frame.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION))
            frames.append(pil_frame)

    cap.release()
    logger.info("[Video] Extracted %d frames", len(frames))
    return frames


def _build_prompt(patient_text: str, language: str, has_image: bool, has_video: bool) -> str:
    """Build a short, conversational doctor prompt."""
    lang_name = LANGUAGE_NAMES.get(language, "English")

    if has_video:
        # Video uploaded — use it as primary source
        prompt = (
            f"You are a real skin care doctor speaking directly to your patient. "
            f"Reply ONLY in {lang_name}. "
            f"The patient said: \"{patient_text}\" "
            f"You are examining a video of the affected area. "
            f"The video gives you a clear, multi-angle view. "
            f"Respond like a doctor in a live consultation — natural, calm, reassuring. "
            f"1 to 3 short sentences only. "
            f"If you notice something, say it simply. "
            f"If you need more info, ask ONE short follow-up question. "
            f"Never explain your reasoning. Never use markdown, asterisks, or symbols. "
            f"Never mention that you are an AI. "
            f"Start directly with your medical observation or question."
        )
    elif has_image:
        # Image only — recommend video, then analyze
        prompt = (
            f"You are a real skin care doctor speaking directly to your patient. "
            f"Reply ONLY in {lang_name}. "
            f"The patient said: \"{patient_text}\" "
            f"You are looking at a photo of the affected area. "
            f"First, briefly suggest that a short 5-10 second video of the area would help "
            f"you assess it more accurately. Then give your initial observation from the image. "
            f"Keep it to 2-4 short sentences total. "
            f"If you need more info, ask ONE short follow-up question. "
            f"Never explain your reasoning. Never use markdown, asterisks, or symbols. "
            f"Never mention that you are an AI. "
            f"Start directly with your medical observation or suggestion."
        )
    else:
        # No visual — text only
        prompt = (
            f"You are a real skin care doctor speaking directly to your patient. "
            f"Reply ONLY in {lang_name}. "
            f"The patient said: \"{patient_text}\" "
            f"Respond like a doctor in a live consultation — natural, calm, reassuring. "
            f"1 to 3 short sentences only. "
            f"If you need more info, ask ONE short follow-up question. "
            f"Never explain your reasoning. Never use markdown, asterisks, or symbols. "
            f"Never mention that you are an AI. "
            f"Start directly with your medical observation or question."
        )

    return prompt


def _call_groq_vision(api_key: str, model_name: str, prompt: str, image_data: str) -> str:
    """Make the Groq vision API call with error handling."""
    logger.info("[API] Calling Groq vision (model: %s)...", model_name)
    start = time.time()

    try:
        client = Groq(api_key=api_key, timeout=REQUEST_TIMEOUT)
        response = client.chat.completions.create(
            model=model_name,
            max_completion_tokens=1500,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a real doctor in a live consultation. "
                        "Output ONLY the spoken response to the patient. "
                        "No thinking, no analysis, no planning, no reasoning. "
                        "No markdown, no symbols, no disclaimers. "
                        "Reply in the same language as the patient. "
                        "1 to 4 short sentences maximum."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_data}",
                            },
                        },
                    ],
                },
            ],
        )

        elapsed = time.time() - start
        result = response.choices[0].message.content
        result = _strip_thinking(result)
        logger.info("[API] Groq response received in %.2fs (%d chars)", elapsed, len(result))
        return result

    except GroqAPIError as e:
        elapsed = time.time() - start
        logger.error("[API] Groq API error (code=%s) after %.2fs: %s", e.status_code, elapsed, str(e))

        if e.status_code == 429:
            raise ValueError(
                "Groq API rate limit exceeded. Please try again in a few moments."
            ) from e
        if e.status_code == 401:
            raise ValueError("Invalid Groq API key. Please check your GROQ_API_KEY.") from e
        if e.status_code == 400:
            raise ValueError(
                f"Invalid request to Groq API: {e.message}"
            ) from e
        raise ValueError(f"Groq API error: {e.message}") from e

    except Exception as e:
        elapsed = time.time() - start
        logger.error("[API] Unexpected error after %.2fs: %s", elapsed, str(e))
        raise ValueError(f"Vision analysis failed: {e}") from e


def brain_of_the_doctor(patient_text, image_filepath=None, video_filepath=None, language="en"):
    """Analyze patient skin concern using Groq vision model.

    Args:
        patient_text: Transcribed patient description.
        image_filepath: Path to skin image.
        video_filepath: Path to skin video.
        language: Detected language code ('en' or 'ur').

    Returns:
        Doctor's analysis text.
    """
    request_id = hashlib.md5(f"{time.time()}".encode()).hexdigest()[:8]
    logger.info("=== GROQ ANALYSIS [%s] STARTED ===", request_id)
    logger.info("[Request %s] Text: '%s'", request_id, patient_text[:100] if patient_text else "None")
    logger.info("[Request %s] Image: %s", request_id, image_filepath)
    logger.info("[Request %s] Video: %s", request_id, video_filepath)
    logger.info("[Request %s] Language: %s", request_id, language)

    # --- Phase 7: Safety checks ---
    _validate_inputs(patient_text, image_filepath, video_filepath)
    api_key = _validate_api_keys()

    model_name = os.environ.get("GROQ_MODEL", "qwen/qwen3.6-27b")

    # --- Phase 2: Input validation ---
    kind, source_path = choose_visual_input(image_filepath, video_filepath)
    if not kind:
        raise ValueError("Please upload a skin image for analysis.")

    if kind == "image":
        _validate_image(str(source_path))
        image_data = encode_image_for_groq(str(source_path))
    else:
        _validate_video(str(source_path))
        frames = extract_key_frames(source_path)
        if not frames:
            raise ValueError("Could not extract frames from the video. Please upload an image instead.")
        # Use the first frame as the primary image for Groq vision
        buffer = BytesIO()
        frames[0].convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
        image_data = base64.b64encode(buffer.getvalue()).decode("utf-8")

    # --- Phase 4: Build prompt (concise) ---
    prompt = _build_prompt(
        patient_text, language,
        has_image=(kind == "image"),
        has_video=(kind == "video"),
    )

    # --- Phase 3: API call ---
    result = _call_groq_vision(api_key, model_name, prompt, image_data)

    logger.info("=== GROQ ANALYSIS [%s] DONE ===", request_id)
    return result
