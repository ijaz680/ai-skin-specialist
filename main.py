import hashlib
import logging
import time
import traceback
from pathlib import Path

import gradio as gr

from brain_of_the_doctor_groq import brain_of_the_doctor
from voice_of_the_doctor import convert_text_to_doctor_audio
from voice_of_the_patient import transcribe_patient_voice

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _compute_sha256(filepath: Path) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _inspect_file(label: str, filepath) -> None:
    """Log comprehensive file details: path, size, ext, exists, sha256, first bytes."""
    logger.info("  [%s] Raw value: %r (type=%s)", label, filepath, type(filepath).__name__)

    if filepath is None:
        logger.warning("  [%s] File is None", label)
        return

    path = Path(filepath)
    logger.info("  [%s] Resolved path: %s", label, path)
    logger.info("  [%s] Exists: %s", label, path.exists())

    if not path.exists():
        logger.error("  [%s] File does NOT exist on disk!", label)
        return

    size = path.stat().st_size
    logger.info("  [%s] Size: %d bytes (%.2f KB)", label, size, size / 1024)
    logger.info("  [%s] Extension: %s", label, path.suffix.lower())

    if size == 0:
        logger.error("  [%s] File is EMPTY (0 bytes)!", label)
        return

    sha256_hash = _compute_sha256(path)
    logger.info("  [%s] SHA-256: %s", label, sha256_hash)

    try:
        with open(path, "rb") as f:
            first_bytes = f.read(64)
        logger.info("  [%s] First 64 bytes (hex): %s", label, first_bytes.hex())
        logger.info("  [%s] First 64 bytes (repr): %r", label, first_bytes)
    except (OSError, IOError) as e:
        logger.error("  [%s] Cannot read file: %s", label, e)

    logger.info("  [%s] Inspection complete", label)


APP_TITLE = "AI Skin Specialist"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@100..900&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=swap');

:root {
    --ais-bg: #eef3fd;
    --ais-surface: #ffffff;
    --ais-surface-low: #f5f8ff;
    --ais-surface-container: #eaf0fc;
    --ais-border: #dde6f4;
    --ais-border-strong: #8ba0c4;
    --ais-text: #0e1730;
    --ais-muted: #54648a;
    --ais-primary: #1e5eff;
    --ais-primary-dark: #0a3fd8;
    --ais-primary-soft: #e8f0ff;
    --ais-primary-grad: linear-gradient(135deg, #3b82ff, #1e5eff 55%, #0a3fd8);
    --ais-white: #ffffff;
    --ais-radius: 18px;
    --body-background-fill: #eef3fd;
    --body-text-color: #0e1730;
    --background-fill-primary: #ffffff;
    --background-fill-secondary: #f5f8ff;
    --block-background-fill: #ffffff;
    --block-border-color: #dde6f4;
    --block-info-text-color: #54648a;
    --block-label-background-fill: #ffffff;
    --block-label-border-color: #dde6f4;
    --block-label-text-color: #54648a;
    --input-background-fill: #ffffff;
    --input-background-fill-focus: #ffffff;
    --input-border-color: #dde6f4;
    --input-border-color-focus: #1e5eff;
    --input-placeholder-color: #8ba0c4;
    --button-primary-background-fill: #1e5eff;
    --button-primary-background-fill-hover: #0a3fd8;
    --button-primary-text-color: #ffffff;
    color-scheme: light;
}

.gradio-container {
    background: linear-gradient(180deg, #dce9ff 0%, #eef3fd 340px, #f7faff 100%) !important;
    color: var(--ais-text) !important;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif !important;
}

.gradio-container,
.gradio-container * {
    color-scheme: light !important;
}

.ais-shell {
    max-width: 1240px;
    margin: 0 auto;
    padding: 32px 40px 48px;
}

/* ---------- Top bar ---------- */
.ais-topbar {
    align-items: center;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(221, 230, 244, 0.9);
    border-radius: 20px;
    box-shadow: 0 18px 44px rgba(30, 94, 255, 0.10);
    display: flex;
    justify-content: space-between;
    margin-bottom: 32px;
    padding: 18px 24px;
    position: relative;
    overflow: hidden;
}

.ais-topbar::after {
    content: '';
    inset: 0;
    pointer-events: none;
    position: absolute;
    background: radial-gradient(620px 130px at 6% 0%, rgba(59, 130, 255, 0.12), transparent 60%);
}

.ais-brand {
    align-items: center;
    display: flex;
    gap: 16px;
    position: relative;
    z-index: 1;
}

.ais-logo {
    align-items: center;
    background: var(--ais-primary-grad);
    border-radius: 14px;
    box-shadow: 0 8px 20px rgba(30, 94, 255, 0.35);
    color: var(--ais-white);
    display: flex;
    height: 52px;
    justify-content: center;
    width: 52px;
}

.ais-logo .ais-icon {
    color: var(--ais-white);
    font-size: 28px;
}

.ais-brand h1 {
    color: var(--ais-text);
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 30px;
    margin: 0;
}

.ais-brand p,
.ais-section-sub {
    color: var(--ais-muted);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.04em;
    line-height: 16px;
    margin: 3px 0 0;
    text-transform: uppercase;
}

.ais-badge {
    align-items: center;
    background: var(--ais-primary-soft);
    border: 1px solid #d4e2ff;
    border-radius: 999px;
    color: var(--ais-primary-dark);
    display: inline-flex;
    font-size: 12px;
    font-weight: 700;
    gap: 8px;
    padding: 8px 14px;
    position: relative;
    z-index: 1;
}

.ais-badge .ais-icon {
    color: var(--ais-primary);
    font-size: 18px;
}

.ais-icon {
    color: var(--ais-primary);
    font-family: 'Material Symbols Outlined';
    font-size: 22px;
    font-variation-settings: 'FILL' 0, 'wght' 450, 'GRAD' 0, 'opsz' 24;
    line-height: 1;
}

/* ---------- Grid ---------- */
.ais-grid {
    align-items: start;
    display: grid;
    gap: 24px;
    grid-template-columns: minmax(0, 5fr) minmax(0, 7fr);
}

.ais-section-title {
    align-items: center;
    display: flex;
    gap: 12px;
    margin: 0 0 16px;
}

.ais-title-chip {
    align-items: center;
    background: var(--ais-primary-soft);
    border-radius: 10px;
    color: var(--ais-primary);
    display: inline-flex;
    flex: none;
    height: 34px;
    justify-content: center;
    width: 34px;
}

.ais-title-chip .ais-icon {
    font-size: 20px;
}

.ais-section-title h2 {
    color: var(--ais-text);
    font-size: 22px;
    font-weight: 700;
    line-height: 26px;
    margin: 0;
}

.ais-section-title .ais-section-sub {
    font-size: 11px;
    letter-spacing: 0.05em;
    margin: 2px 0 0;
}

/* ---------- Cards ---------- */
.ais-card {
    background: var(--ais-surface);
    border: 1px solid var(--ais-border);
    border-radius: var(--ais-radius);
    box-shadow: 0 16px 40px rgba(23, 43, 92, 0.08);
    padding: 24px;
}

.ais-input-card {
    display: flex;
    flex-direction: column;
    gap: 18px;
}

/* Step indicator */
.ais-steps {
    display: flex;
    gap: 8px;
    margin-bottom: 4px;
}

.ais-step {
    align-items: center;
    background: var(--ais-surface-low);
    border: 1px solid var(--ais-border);
    border-radius: 999px;
    color: var(--ais-muted);
    display: inline-flex;
    font-size: 11px;
    font-weight: 700;
    gap: 6px;
    letter-spacing: 0.04em;
    padding: 6px 12px;
    text-transform: uppercase;
}

.ais-step .ais-step-num {
    align-items: center;
    background: #c9d7f4;
    border-radius: 999px;
    color: #3a4a6e;
    display: inline-flex;
    font-size: 11px;
    height: 18px;
    justify-content: center;
    width: 18px;
}

.ais-step.ais-step-active {
    background: var(--ais-primary-soft);
    border-color: #cfe0ff;
    color: var(--ais-primary-dark);
}

.ais-step.ais-step-active .ais-step-num {
    background: var(--ais-primary);
    color: var(--ais-white);
}

.ais-field-label {
    align-items: center;
    color: var(--ais-text);
    display: flex;
    font-size: 14px;
    font-weight: 700;
    gap: 8px;
    margin-bottom: 10px;
}

.ais-media-row {
    display: grid;
    gap: 16px;
    grid-template-columns: repeat(2, minmax(0, 1fr));
}

/* Analyze button */
.ais-submit-wrap .gr-button-primary {
    background: var(--ais-primary-grad) !important;
    border: 0 !important;
    border-radius: 16px !important;
    box-shadow: 0 14px 28px rgba(30, 94, 255, 0.32) !important;
    color: var(--ais-white) !important;
    font-size: 17px !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
    min-height: 62px !important;
    transition: transform .15s ease, box-shadow .2s ease !important;
}

.ais-submit-wrap .gr-button-primary:hover {
    box-shadow: 0 18px 34px rgba(30, 94, 255, 0.42) !important;
    transform: translateY(-1px);
}

.ais-submit-wrap .gr-button-primary:active {
    transform: translateY(0) scale(0.99);
}

/* Info note */
.ais-note {
    align-items: flex-start;
    background: linear-gradient(135deg, #edf4ff, #f2f7ff);
    border: 1px solid #d8e6ff;
    border-radius: 14px;
    color: #1a4fc0 !important;
    display: flex;
    gap: 10px;
    padding: 14px 16px;
}

.ais-note span:not(.ais-icon) {
    color: #1a4fc0 !important;
    font-size: 13px;
    font-weight: 600 !important;
    line-height: 20px;
}

.ais-note .ais-icon {
    color: #1e5eff !important;
    font-size: 20px;
}

/* Response card */
.ais-response-card {
    min-height: 620px;
    position: relative;
}

.ais-empty {
    align-items: center;
    color: var(--ais-muted);
    display: flex;
    flex-direction: column;
    gap: 18px;
    justify-content: center;
    min-height: 210px;
    padding: 28px 24px;
    text-align: center;
}

.ais-empty .ais-icon {
    align-items: center;
    background: radial-gradient(circle at 30% 25%, #f5f9ff, #e8f0ff);
    border: 1px solid var(--ais-border);
    border-radius: 999px;
    box-shadow: 0 12px 30px rgba(30, 94, 255, 0.12);
    color: var(--ais-primary);
    display: inline-flex;
    font-size: 44px;
    height: 96px;
    justify-content: center;
    width: 96px;
}

.ais-empty strong {
    color: var(--ais-text) !important;
    display: block;
    font-size: 19px;
    font-weight: 700;
    line-height: 28px;
    margin-bottom: 6px;
}

.ais-empty p,
.ais-panel-copy {
    color: var(--ais-muted) !important;
    font-size: 14px;
    font-weight: 500;
    line-height: 22px;
    margin: 0;
    max-width: 380px;
}

.ais-panel-copy {
    letter-spacing: 0 !important;
    text-transform: none !important;
}

/* Output stack */
.ais-output-stack {
    display: flex;
    flex-direction: column;
    gap: 18px;
}

.ais-output-stack .gradio-textbox textarea {
    background: var(--ais-surface-low) !important;
    border: 1px solid var(--ais-border) !important;
    border-radius: 12px !important;
    color: var(--ais-text) !important;
    font-size: 15px !important;
    line-height: 24px !important;
}

.ais-transcript textarea {
    color: var(--ais-muted) !important;
    font-style: italic;
}

.ais-audio {
    border-top: 1px solid var(--ais-border);
    padding-top: 18px;
}

/* Footer */
.ais-footer {
    align-items: center;
    background: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(10px);
    border: 1px solid var(--ais-border);
    border-radius: 16px;
    display: flex;
    justify-content: space-between;
    margin-top: 32px;
    padding: 16px 22px;
}

.ais-footer strong {
    color: var(--ais-text);
}

.ais-footer div {
    color: var(--ais-muted);
    font-size: 13px;
    font-weight: 500;
    line-height: 20px;
}

/* ---------- Gradio internals cleanup ---------- */
.ais-card .wrap,
.ais-card .block,
.ais-card .form,
.ais-card .gradio-container,
.ais-card .gradio-row {
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
}

.ais-card .gradio-audio,
.ais-card .gradio-image,
.ais-card .gradio-video,
.ais-card .gradio-textbox {
    background: transparent !important;
    border: 0 !important;
    color: var(--ais-text) !important;
}

.ais-card .gradio-audio > div,
.ais-card .gradio-image > div,
.ais-card .gradio-video > div,
.ais-card .gradio-textbox > div {
    background: var(--ais-surface-low) !important;
    border: 1px solid var(--ais-border) !important;
    border-radius: 12px !important;
    color: var(--ais-text) !important;
}

.ais-card .gradio-audio [class*="container"],
.ais-card .gradio-image [class*="container"],
.ais-card .gradio-video [class*="container"],
.ais-card .gradio-textbox [class*="container"],
.ais-card .gradio-audio [class*="wrap"],
.ais-card .gradio-image [class*="wrap"],
.ais-card .gradio-video [class*="wrap"],
.ais-card .gradio-textbox [class*="wrap"] {
    background: var(--ais-surface-low) !important;
    border-color: var(--ais-border) !important;
    color: var(--ais-text) !important;
}

.ais-card .gradio-audio button,
.ais-card .gradio-image button,
.ais-card .gradio-video button,
.ais-card .gradio-textbox button {
    color: var(--ais-primary) !important;
}

.ais-card [data-testid="block-label"],
.ais-card div[class*="block-label"],
.ais-card label[class*="container"] {
    background: var(--ais-surface) !important;
    border-color: var(--ais-border) !important;
    color: var(--ais-muted) !important;
}

.ais-card [data-testid="block-label"] *,
.ais-card div[class*="block-label"] *,
.ais-card label[class*="container"] * {
    color: var(--ais-muted) !important;
}

.ais-card label span,
.ais-output-stack label span {
    color: var(--ais-muted) !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

.ais-card input,
.ais-card textarea,
.ais-card select,
.ais-card .upload-container,
.ais-card .file-preview,
.ais-card .input-container,
.ais-card .dropzone,
.ais-card .empty,
.ais-card .icon-wrap,
.ais-card video,
.ais-card img {
    background: var(--ais-surface-low) !important;
    border-color: var(--ais-border) !important;
    border-radius: 12px !important;
    color: var(--ais-text) !important;
}

.ais-card input:disabled,
.ais-card textarea:disabled,
.ais-card [aria-disabled="true"],
.ais-card .disabled {
    background: var(--ais-surface-low) !important;
    color: var(--ais-text) !important;
    opacity: 1 !important;
    -webkit-text-fill-color: var(--ais-text) !important;
}

.ais-card .upload-container,
.ais-card .dropzone {
    min-height: 200px !important;
}

.ais-card .gradio-audio .upload-container,
.ais-card .gradio-audio .dropzone {
    min-height: 120px !important;
}

.ais-media-row .gradio-image,
.ais-media-row .gradio-video,
.ais-media-row .gradio-image > div,
.ais-media-row .gradio-video > div,
.ais-media-row .gradio-image [class*="container"],
.ais-media-row .gradio-video [class*="container"],
.ais-media-row .gradio-image [class*="wrap"],
.ais-media-row .gradio-video [class*="wrap"] {
    min-height: 280px !important;
    overflow: visible !important;
}

.ais-media-row .gradio-image .upload-container,
.ais-media-row .gradio-video .upload-container,
.ais-media-row .gradio-image .dropzone,
.ais-media-row .gradio-video .dropzone {
    height: 210px !important;
    min-height: 210px !important;
}

.ais-media-row .gradio-image button,
.ais-media-row .gradio-video button {
    min-height: 36px !important;
}

.ais-card .upload-container *,
.ais-card .file-preview *,
.ais-card .input-container *,
.ais-card .dropzone *,
.ais-card .empty * {
    color: var(--ais-text) !important;
}

.ais-card ::placeholder {
    color: var(--ais-border-strong) !important;
}

@media (max-width: 900px) {
    .ais-shell {
        padding: 20px;
    }

    .ais-topbar,
    .ais-footer {
        align-items: flex-start;
        flex-direction: column;
        gap: 14px;
    }

    .ais-grid,
    .ais-media-row {
        grid-template-columns: 1fr;
    }

    .ais-section-title h2 {
        font-size: 20px;
        line-height: 28px;
    }
}
"""


def process_inputs(audio_filepath, image_filepath, video_filepath):
    """Main pipeline: audio -> transcript -> doctor analysis -> TTS -> response."""
    pipeline_start = time.time()
    logger.info("=" * 60)
    logger.info("PIPELINE STARTED")
    logger.info("=" * 60)

    # --- Stage 0: Inspect raw inputs from Gradio ---
    logger.info("[Stage 0] Raw Gradio inputs received")
    _inspect_file("Audio", audio_filepath)
    _inspect_file("Image", image_filepath)
    _inspect_file("Video", video_filepath)

    # --- Stage 1: Validate inputs ---
    logger.info("[Stage 1] Validating inputs...")
    logger.info("  Audio filepath: %s", audio_filepath)
    logger.info("  Image filepath: %s", image_filepath)
    logger.info("  Video filepath: %s", video_filepath)

    if audio_filepath is None:
        logger.error("No audio provided")
        raise gr.Error("No audio received. Please record or upload a voice message.")

    audio_path = Path(audio_filepath)
    if not audio_path.exists():
        logger.error("Audio file does not exist: %s", audio_filepath)
        raise gr.Error("Audio file not found. Please record your voice again.")

    audio_size = audio_path.stat().st_size
    logger.info("[Stage 1] Audio file exists: %s (size=%d bytes)", audio_filepath, audio_size)

    if audio_size == 0:
        logger.error("Audio file is EMPTY: %s", audio_filepath)
        raise gr.Error("Audio file is empty. Please record your voice again.")

    if not image_filepath and not video_filepath:
        logger.error("No image or video provided")
        raise gr.Error("Please upload a skin image or video before analysis.")

    logger.info("[Stage 1] Inputs validated OK")

    try:
        # --- Stage 2: Transcription ---
        stage_start = time.time()
        logger.info("[Stage 2] Starting transcription...")
        logger.info("[Stage 2] Audio file at transcription entry: exists=%s, size=%d",
                     audio_path.exists(), audio_path.stat().st_size if audio_path.exists() else 0)
        patient_text, language = transcribe_patient_voice(audio_filepath)
        elapsed = time.time() - stage_start
        logger.info("[Stage 2] Transcription OK (%.2fs): language=%s, text='%s'",
                     elapsed, language, patient_text[:80])

        # --- Stage 3: Doctor Analysis ---
        stage_start = time.time()
        logger.info("[Stage 3] Starting doctor analysis...")
        doctor_text = brain_of_the_doctor(
            patient_text=patient_text,
            image_filepath=image_filepath,
            video_filepath=video_filepath,
            language=language,
        )
        elapsed = time.time() - stage_start
        logger.info("[Stage 3] Doctor analysis OK (%.2fs): '%s'", elapsed, doctor_text[:80])

        # --- Stage 4: Text-to-Speech ---
        stage_start = time.time()
        logger.info("[Stage 4] Starting TTS...")
        doctor_audio = convert_text_to_doctor_audio(doctor_text, language=language)
        audio_path_str = str(Path(doctor_audio))
        elapsed = time.time() - stage_start
        logger.info("[Stage 4] TTS OK (%.2fs): %s", elapsed, audio_path_str)

        # --- Stage 5: Return results ---
        total_elapsed = time.time() - pipeline_start
        logger.info("[Stage 5] Returning results to UI (total: %.2fs)", total_elapsed)
        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY (%.2fs)", total_elapsed)
        logger.info("=" * 60)

        return patient_text, doctor_text, audio_path_str

    except gr.Error:
        raise
    except FileNotFoundError as e:
        logger.error("File not found: %s", e)
        raise gr.Error(f"File not found: {e}") from e
    except ValueError as e:
        logger.error("Validation error: %s", e)
        raise gr.Error(str(e)) from e
    except Exception as e:
        logger.error("Unexpected error: %s\n%s", e, traceback.format_exc())
        raise gr.Error(f"Pipeline error: {e}") from e


with gr.Blocks(title=APP_TITLE) as iface:
    with gr.Column(elem_classes="ais-shell"):
        gr.HTML(
            """
            <header class="ais-topbar">
                <div class="ais-brand">
                    <div class="ais-logo">
                        <span class="ais-icon">dermatology</span>
                    </div>
                    <div>
                        <h1>AI Skin Specialist</h1>
                        <p>Voice &middot; Image &middot; Video Skin Consultation</p>
                    </div>
                </div>
                <span class="ais-badge">
                    <span class="ais-icon">lock</span>
                    <span>Private &amp; Secure</span>
                </span>
            </header>
            """
        )

        with gr.Row(elem_classes="ais-grid"):
            with gr.Column(scale=5):
                gr.HTML(
                    """
                    <div class="ais-section-title">
                        <span class="ais-title-chip"><span class="ais-icon">clinical_notes</span></span>
                        <div>
                            <h2>Patient Input</h2>
                            <p class="ais-section-sub">Share your skin concern with us</p>
                        </div>
                    </div>
                    """
                )

                with gr.Column(elem_classes="ais-card ais-input-card"):
                    gr.HTML(
                        """
                        <div class="ais-steps">
                            <span class="ais-step ais-step-active"><span class="ais-step-num">1</span>Describe</span>
                            <span class="ais-step"><span class="ais-step-num">2</span>Show</span>
                            <span class="ais-step"><span class="ais-step-num">3</span>Analyze</span>
                        </div>
                        """
                    )

                    gr.HTML('<span class="ais-field-label">Describe your skin concern</span>')
                    audio_input = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label="Patient Voice",
                    )

                    with gr.Row(elem_classes="ais-media-row"):
                        image_input = gr.Image(
                            type="filepath",
                            label="Skin Image",
                            height=280,
                        )
                        video_input = gr.Video(label="Skin Video", height=280)

                    with gr.Column(elem_classes="ais-submit-wrap"):
                        analyze_button = gr.Button(
                            "Analyze Concern",
                            variant="primary",
                            size="lg",
                        )

                    gr.HTML(
                        """
                        <div class="ais-note">
                            <span class="ais-icon">info</span>
                            <span>For better assessment, include a short video showing the affected area from multiple angles and under good lighting.</span>
                        </div>
                        """
                    )

            with gr.Column(scale=7):
                gr.HTML(
                    """
                    <div class="ais-section-title">
                        <span class="ais-title-chip"><span class="ais-icon">smart_toy</span></span>
                        <div>
                            <h2>Doctor Response</h2>
                            <p class="ais-section-sub">Your consultation summary &amp; guidance</p>
                        </div>
                    </div>
                    """
                )

                with gr.Column(elem_classes="ais-card ais-response-card"):
                    gr.HTML(
                        """
                        <div class="ais-empty">
                            <span class="ais-icon">pending_actions</span>
                            <div>
                                <strong>Ready for Analysis</strong>
                                <p class="ais-panel-copy">Your consultation summary, transcript, and guidance will appear below after analysis.</p>
                            </div>
                        </div>
                        """
                    )

                    with gr.Column(elem_classes="ais-output-stack"):
                        transcript_output = gr.Textbox(
                            label="Your Speech Transcript",
                            lines=4,
                            interactive=False,
                            elem_classes="ais-transcript",
                        )
                        response_output = gr.Textbox(
                            label="Doctor's Guidance",
                            lines=9,
                            interactive=False,
                        )
                        audio_output = gr.Audio(
                            label="Doctor Voice Response",
                            type="filepath",
                            autoplay=True,
                            elem_classes="ais-audio",
                        )

                gr.HTML(
                    """
                    <div class="ais-badge" style="justify-content:center; width:100%; box-shadow:none; margin-top:16px;">
                        <span class="ais-icon">verified</span>
                        <span>AI guidance is informational and not a medical diagnosis</span>
                    </div>
                    """
                )

        gr.HTML(
            """
            <footer class="ais-footer">
                <div><strong>AI Skin Specialist</strong><br/>Consult a licensed dermatologist for urgent or serious symptoms.</div>
                <div>Privacy Policy &middot; Terms of Service &middot; Medical Disclaimer</div>
            </footer>
            """
        )

    analyze_button.click(
        fn=process_inputs,
        inputs=[audio_input, image_input, video_input],
        outputs=[transcript_output, response_output, audio_output],
    )


if __name__ == "__main__":
    iface.launch(debug=True, css=CSS, theme=gr.themes.Base())
