# AI Skin Specialist

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)]()
[![Gradio](https://img.shields.io/badge/Gradio-6.x-orange)](https://www.gradio.app/)

**AI Skin Specialist** is a voice-first, AI-powered skin consultation assistant. It lets a patient describe their skin concern by voice, upload a photo or video of the affected area, and receive an instant doctor-style written response plus a spoken (text-to-speech) reply.

> **Disclaimer:** This project provides general informational guidance only. It is **not** a medical diagnosis and must **not** replace care from a licensed dermatologist or clinician.

---

## Features

- 🎙️ **Voice-first input** – record or upload the patient's description
- 🖼️ **Visual analysis** – upload a skin image or video of the affected area
- 🧠 **Groq AI analysis** – whisper transcription + vision/chat model for guidance
- 🗣️ **Spoken response** – doctor reply converted to audio (Deepgram, with gTTS fallback)
- 🌐 **Bilingual support** – auto-detects English and Urdu (Nastaliq + Roman Urdu)
- 🛡️ **Input validation** – file type, size, integrity (WAV header, SHA-256) and API checks
- 🎨 **Polished UI** – modern medical-grade Gradio interface

## Tech Stack

| Layer        | Technology                                          |
| ------------ | --------------------------------------------------- |
| Web UI       | [Gradio](https://www.gradio.app/)                    |
| Transcription| [Groq](https://groq.com/) Whisper (`whisper-large-v3`) |
| Vision/Analysis | [Groq](https://groq.com/) vision model            |
| Text-to-Speech | [Deepgram](https://deepgram.com/) (fallback: gTTS) |
| Env config   | `python-dotenv`                                     |
| Packaging    | `uv` + `pyproject.toml` + `uv.lock`                 |

## Project Structure

```text
ai-skin-specialist/
├── main.py                     # Gradio application entry point
├── brain_of_the_doctor_groq.py # Groq vision/text response generation
├── brain_of_the_doctor_gemini.py # Alternative Gemini-based analysis module
├── voice_of_the_patient.py     # Audio validation + Groq transcription
├── voice_of_the_doctor.py      # Deepgram/gTTS text-to-speech generation
├── free_text_to_speech.py      # Standalone gTTS text-to-speech helper
├── stitch_ai_skin_specialist_dashboard/
│   ├── code.html               # Standalone HTML dashboard design
│   ├── DESIGN.md               # Design system documentation
│   └── screen.png              # Dashboard preview screenshot
├── tests/                      # Unit tests
├── pyproject.toml              # Package metadata & dependencies
├── uv.lock                     # Locked dependency versions
└── README.md
```

## Requirements

- **Python 3.11+**
- **uv** package manager
- **FFmpeg** for audio conversion/playback support
- **API keys**: [Groq](https://console.groq.com/) and [Deepgram](https://console.deepgram.com/)

---

## Installation

### 1. Install system dependencies (FFmpeg)

**Windows (PowerShell, Administrator):**

```powershell
choco install ffmpeg portaudio
```

**macOS (Homebrew):**

```bash
brew install ffmpeg portaudio
```

**Ubuntu/Debian:**

```bash
sudo apt update
sudo apt install ffmpeg portaudio19-dev python3-dev build-essential
```

Verify:

```bash
ffmpeg -version
```

### 2. Install uv

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows PowerShell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 3. Sync dependencies

```bash
uv sync
```

This creates `.venv`, installs Python if needed, and installs all locked dependencies.

### 4. Configure environment variables

Create a `.env` file in the project root:

```bash
GROQ_API_KEY=your_groq_api_key_here
DEEPGRAM_API_KEY=your_deepgram_api_key_here

# Optional overrides
WHISPER_MODEL=whisper-large-v3
GROQ_MODEL=qwen/qwen3.6-27b
DEEPGRAM_TTS_MODEL=aura-2-thalia-en
```

> ⚠️ **Never commit real API keys.** The `.gitignore` already excludes `.env`.

---

## Usage

Run the app:

```bash
uv run python main.py
```

Open the printed URL (usually `http://127.0.0.1:7860`).

**How it works:**

1. Record or upload the patient's voice description.
2. Upload a skin **image** (or **video**).
3. Click **Analyze Concern**.
4. Review the transcript, doctor's guidance, and the spoken audio response.

> ℹ️ The current Groq implementation uses the image as the primary visual reference. For video input, key frames are extracted and analyzed.

## Common uv Commands

```bash
uv sync                              # Install dependencies
uv run python main.py                # Run the app
uv add package-name                  # Add a dependency
uv add --dev package-name            # Add a dev dependency
uv remove package-name               # Remove a dependency
uv lock                              # Update lockfile
uv lock --upgrade                    # Upgrade dependencies
uv pip list                          # List installed packages
uv tree                              # Show dependency tree
```

## Running Tests

```bash
uv run pytest
```

## Troubleshooting

### `ffmpeg` not found

Install FFmpeg for your OS, restart your terminal, then run `ffmpeg -version`.

### Missing API key errors

Ensure `.env` exists with `GROQ_API_KEY` and `DEEPGRAM_API_KEY`. Restart the app from the project root.

### `pyaudio` fails to install

Install PortAudio / Microsoft C++ Build Tools for your OS, then run `uv sync` again.

### Groq rate limit (429)

You are being rate limited. Wait a few moments and try again, or check your Groq account limits.

### Mic not detected

- Check OS and browser microphone permissions.
- Close other apps using the microphone.
- Verify PortAudio is installed.

## Security

- Keep `.env` private — never commit real keys.
- Treat patient images, videos, and audio as **sensitive data**.
- Define a clear data retention & privacy policy for production use.

## License

This project is provided for informational and educational purposes. See the repository for license details.

## Medical Disclaimer

This app is an AI assistant for general skin care information. It **cannot** diagnose disease, prescribe medication, or replace a medical professional. For severe symptoms, rapid spreading, fever, pain, bleeding, infection signs, or urgent concerns, contact a licensed clinician immediately.
