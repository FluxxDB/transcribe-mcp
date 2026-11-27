from transcribe_mcp import audio


def test_ffmpeg_bin_prefers_env(monkeypatch):
    monkeypatch.setenv("FFMPEG_BIN", "/opt/ff")
    assert audio.ffmpeg_bin() == "/opt/ff"


def test_ffmpeg_bin_falls_back_to_bundled_when_not_on_path(monkeypatch):
    monkeypatch.delenv("FFMPEG_BIN", raising=False)
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    import imageio_ffmpeg

    assert audio.ffmpeg_bin() == imageio_ffmpeg.get_ffmpeg_exe()
