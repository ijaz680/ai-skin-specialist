import logging
import os
from pathlib import Path

import cv2
import PIL.Image
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError

load_dotenv()

logger = logging.getLogger(__name__)

LANGUAGE_NAMES = {"en": "English", "ur": "Urdu"}


def choose_visual_input(image_path=None, video_path=None):
    if image_path:
        return "image", Path(image_path)
    if video_path:
        return "video", Path(video_path)
    return None, None


def extract_key_frames(video_path, max_frames=5):
    logger.info("Extracting frames from video: %s", video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Could not open video file")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        logger.warning("Video has no frames")
        return []

    step = max(1, total_frames // max_frames)
    frames = []

    for idx in range(0, total_frames, step):
        if len(frames) >= max_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(PIL.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

    cap.release()
    logger.info("Extracted %d frames from video", len(frames))
    return frames


def brain_of_the_doctor(patient_text, image_filepath=None, video_filepath=None, language="en"):
    """Analyze patient skin concern using Gemini."""
    logger.info("=== GEMINI ANALYSIS STARTED ===")
    logger.info("Patient text: '%s'", patient_text[:100] if patient_text else "None")
    logger.info("Image: %s", image_filepath)
    logger.info("Video: %s", video_filepath)
    logger.info("Language: %s", language)

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Missing GOOGLE_API_KEY in .env")

    kind, source_path = choose_visual_input(image_filepath, video_filepath)
    if not kind:
        raise ValueError("Please upload a skin image or video for analysis.")

    logger.info("Visual input type: %s, path: %s", kind, source_path)

    client = genai.Client(api_key=api_key)
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

    lang_name = LANGUAGE_NAMES.get(language, "English")

    system_instruction = (
        "You are a confident, natural doctor specializing in skin care. "
        "Speak with the reassurance, clarity, and authority of a real doctor. "
        "You MUST respond in the same language the patient used. "
        f"The patient is speaking {lang_name}. Your entire response must be in {lang_name}. "
        "Do not use any special characters, symbols, asterisks, or markdown formatting "
        "in your response because it will be converted directly to audio. "
        "Keep your response to 3-5 sentences maximum."
    )

    prompt = (
        f"{system_instruction}\n\n"
        f"Patient said: {patient_text}\n\n"
        "Provide your medical guidance based on the visual evidence and patient description."
    )

    logger.info("Sending request to Gemini (model: %s)...", model_name)

    try:
        if kind == "image":
            img = PIL.Image.open(str(source_path))
            logger.info("Image loaded: %s, size: %s", img.format, img.size)
            response = client.models.generate_content(
                model=model_name, contents=[prompt, img]
            )
        else:
            frames = extract_key_frames(source_path)
            if not frames:
                raise ValueError("Could not extract frames from the video.")
            response = client.models.generate_content(
                model=model_name, contents=[prompt] + frames
            )
    except APIError as e:
        logger.error("Gemini API error (code=%s, status=%s): %s", e.code, e.status, e.message)
        if e.code == 429:
            raise ValueError(
                "Gemini API quota exceeded. Please try again later or use another API key."
            ) from e
        if e.code == 404:
            raise ValueError(
                f"Model '{model_name}' not found. Set GEMINI_MODEL to a valid model "
                "like gemini-2.0-flash in your .env file."
            ) from e
        raise ValueError(f"Gemini API error: {e.message}") from e

    result = response.text
    logger.info("Gemini response: '%s'", result[:150])
    logger.info("=== GEMINI ANALYSIS DONE ===")
    return result
