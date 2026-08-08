from pathlib import Path

from brain_of_the_doctor_groq import choose_visual_input, extract_key_frames


def test_choose_visual_input_prefers_image_when_both_present(tmp_path):
    image_path = tmp_path / "skin.png"
    image_path.write_bytes(b"fake-image")
    video_path = tmp_path / "skin.mp4"
    video_path.write_bytes(b"fake-video")

    kind, source_path = choose_visual_input(image_path=image_path, video_path=video_path)

    assert kind == "image"
    assert source_path == image_path


def test_extract_key_frames_returns_frames_for_video_file():
    video_path = Path(__file__).resolve().parents[1] / "test-video.mp4"

    frames = extract_key_frames(video_path)

    assert frames
