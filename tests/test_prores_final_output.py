"""CPU-only ProRes regression tests and opt-in installed-VHS smoke tests."""

import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
PROFILES = [
    ("422 LT", 1, "yuv422p10le", "LT", "apcs"),
    ("422", 2, "yuv422p10le", "Standard", "apcn"),
    ("422 HQ", 3, "yuv422p10le", "HQ", "apch"),
    ("4444", 4, "yuv444p10le", "4444", "ap4h"),
    ("4444 XQ", 5, "yuv444p10le", "XQ", "ap4x"),
]


@pytest.fixture
def h3(monkeypatch):
    package = ModuleType("_h3_prores_test")
    package.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    stream = importlib.import_module(f"{package.__name__}.h3_streaming_vhs")
    prores = importlib.import_module(f"{package.__name__}.h3_prores")
    return stream, prores


@pytest.mark.parametrize("choice,number,pixel_format,profile,tag", PROFILES)
def test_prores_dispatch(h3, monkeypatch, choice, number, pixel_format, profile, tag):
    stream, prores = h3
    vhs_class = type("StubVHS", (), {})
    monkeypatch.setattr(stream, "_resolve_vhs_video_combine", lambda: vhs_class)
    calls = []
    monkeypatch.setattr(prores, "combine_prores", lambda *args: calls.append(args))
    frames, audio = object(), object()
    for crf, trim in [(0, False), (99, True)]:
        stream._run_vhs_h264(frames, audio, "sample", "ProRes", crf, False, trim,
                            True, None, None, "test", prores_type=choice)
        vhs, common, settings, passed_audio, passed_trim = calls[-1]
        assert isinstance(vhs, vhs_class)
        assert common["images"] is frames
        assert common["frame_rate"] == 24
        assert passed_audio is audio
        assert passed_trim is trim
        assert settings == (number, pixel_format)
    assert calls[0][1] == calls[1][1]
    assert "crf" not in calls[0][1]


def test_prores_profile_is_optional_and_defaults_to_422(h3, monkeypatch):
    stream, prores = h3
    for node in (stream.MiniMaxH3StreamLiveMusicVideoToVHS,
                 stream.MiniMaxH3StreamLiveExtensionAVToVHS):
        schema = node.INPUT_TYPES()
        assert "prores_type" not in schema["required"]
        assert schema["optional"]["prores_type"] == ([p[0] for p in PROFILES], {"default": "422"})
    monkeypatch.setattr(stream, "_resolve_vhs_video_combine", lambda: object)
    monkeypatch.setattr(prores, "combine_prores", lambda _vhs, _common, profile, *_: profile)
    args = (object(), None, "sample", "ProRes", 19, False, False, True, None, None, "test")
    assert stream._run_vhs_h264(*args) == (2, "yuv422p10le")
    with pytest.raises(ValueError, match="Unknown ProRes profile"):
        stream._run_vhs_h264(*args, prores_type="unknown")


def test_missing_encoder_reports_vhs_path_and_remedy(h3, monkeypatch):
    _, prores = h3
    monkeypatch.setattr(prores.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(stdout=" A..... pcm_s24le\n"))
    with pytest.raises(RuntimeError, match="test-ffmpeg.*missing prores_ks.*VHS_FORCE_FFMPEG_PATH"):
        prores._check_encoders("test-ffmpeg", audio={})


def test_missing_format_reports_how_to_restore_it(h3, monkeypatch):
    _, prores = h3
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(folder_names_and_paths={}))
    with pytest.raises(RuntimeError, match="format unavailable.*video_formats/h3-stream-prores.json"):
        prores._register_format(SimpleNamespace())


def test_frontend_quality_widgets():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to exercise the frontend extension")
    subprocess.run([node, str(ROOT / "tests" / "test_stream_output_quality.mjs")], check=True)


@pytest.fixture
def installed_vhs(tmp_path, monkeypatch):
    vhs_dir = os.environ.get("H3_TEST_VHS_DIR")
    comfy_dir = os.environ.get("H3_TEST_COMFY_DIR")
    if not vhs_dir or not comfy_dir:
        pytest.skip("Set H3_TEST_VHS_DIR and H3_TEST_COMFY_DIR for installed VHS encoding")
    ffprobe = os.environ.get("H3_TEST_FFPROBE") or shutil.which("ffprobe")
    assert ffprobe, "Set H3_TEST_FFPROBE or put ffprobe on PATH"
    # Use real folder_paths and VideoCombine, with the unused server/queue stubbed.
    monkeypatch.syspath_prepend(comfy_dir)
    app_nodes = ModuleType("nodes")
    app_nodes.VAEEncode = object
    monkeypatch.setitem(sys.modules, "nodes", app_nodes)
    server = ModuleType("server")
    server.PromptServer = SimpleNamespace(instance=SimpleNamespace(prompt_queue=object()))
    monkeypatch.setitem(sys.modules, "server", server)
    folder_paths = importlib.import_module("folder_paths")
    monkeypatch.setattr(folder_paths, "folder_names_and_paths",
                        {k: (list(v[0]), v[1].copy()) for k, v in
                         folder_paths.folder_names_and_paths.items()
                         if k != "VHS_video_formats"})
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path))
    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path))
    package = ModuleType("_h3_installed_vhs")
    package.__path__ = [str(Path(vhs_dir) / "videohelpersuite")]
    # Reload nodes for each test so it initializes the registry afresh.
    monkeypatch.delitem(sys.modules, f"{package.__name__}.nodes", raising=False)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    vhs = importlib.import_module(f"{package.__name__}.nodes")
    app_nodes.NODE_CLASS_MAPPINGS = {"VHS_VideoCombine": vhs.VideoCombine}
    return vhs, ffprobe


def _encode_frame_sequence(stream, vhs, monkeypatch, audio, choice, trim=False,
                           save_metadata=True, extra_pnginfo=None):
    seen = []
    gradient = torch.linspace(0, 1, 1024).repeat(64, 1)

    def generate():
        for index in range(6):
            seen.append(index)
            frame = gradient.unsqueeze(-1).repeat(1, 1, 3)
            frame[16:32, :, index % 3] = 1.0
            frame[48:, :, :] = index / 8
            yield frame

    actual = {}
    ffmpeg_process = vhs.ffmpeg_process

    def capture(args, video_format, metadata, file_path, env):
        actual["args"] = args
        process = ffmpeg_process(args, video_format, metadata, file_path, env)
        frame = yield next(process)
        actual["levels"] = len(np.unique(np.frombuffer(frame, dtype="<u2")[:1024 * 3]))
        try:
            while True:
                frame = yield process.send(frame)
        except StopIteration:
            return

    monkeypatch.setattr(vhs, "ffmpeg_process", capture)
    frames = stream._OneShotFrameSequence(6, generate)
    result = stream._run_vhs_h264(frames, audio, "synthetic", "ProRes", 81, save_metadata,
                                 trim, True, {"test": "metadata"}, extra_pnginfo, "test",
                                 prores_type=choice)
    assert seen == list(range(6))
    file_path = Path(result["result"][0][1][-1])
    assert result["ui"]["images"][0]["filename"] == file_path.name
    assert actual["levels"] == 1024
    return file_path, actual["args"]


@pytest.mark.parametrize("choice,number,pixel_format,profile,tag", PROFILES)
def test_installed_vhs_prores_mov(h3, installed_vhs, monkeypatch,
                                  choice, number, pixel_format, profile, tag):
    stream, _ = h3
    vhs, ffprobe = installed_vhs
    # This amplitude would round to zero in a signed 16-bit intermediate.
    sample = 2 ** -18
    waveform = torch.ones(1, 2, 24000) * sample
    waveform[:, 1] *= -1
    audio = {"waveform": waveform, "sample_rate": 48000}
    movie, args = _encode_frame_sequence(stream, vhs, monkeypatch, audio, choice)
    assert movie.suffix == ".mov"
    assert args[args.index("-pix_fmt") + 1] in {"rgb48", "rgb48le"}
    assert args[args.index("-profile:v") + 1] == str(number)
    assert args[args.index("-profile:v") + 3] == pixel_format
    assert "-crf" not in args
    info = json.loads(subprocess.check_output(
        [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(movie)]
    ))
    video, soundtrack = info["streams"]
    assert info["format"]["tags"]["major_brand"].strip() == "qt"
    assert "metadata" in info["format"]["tags"]["comment"]
    assert video["codec_name"] == "prores"
    assert video["profile"] == profile
    assert video["codec_tag_string"] == tag
    # FFmpeg's decoder exposes 4444 as 12-bit even with 10-bit encoder input.
    decoded_formats = {pixel_format, "yuv444p12le"} if number > 3 else {pixel_format}
    assert video["pix_fmt"] in decoded_formats
    assert video["color_range"] == "tv"
    assert video["color_space"] == video["color_primaries"] == video["color_transfer"] == "bt709"
    assert video["r_frame_rate"] == "24/1"
    assert int(video["nb_frames"]) == 6
    assert float(video["duration"]) == pytest.approx(0.25)
    assert soundtrack["codec_name"] == "pcm_s24le"
    assert int(soundtrack["sample_rate"]) == 48000
    assert soundtrack["channels"] == 2
    assert float(soundtrack["duration"]) == pytest.approx(0.5)
    audio_bytes = subprocess.check_output([vhs.ffmpeg_path, "-v", "error", "-i", str(movie),
                                          "-map", "0:a", "-f", "f32le", "-"])
    np.testing.assert_array_equal(np.frombuffer(audio_bytes, "<f4").reshape(-1, 2),
                                  waveform[0].T.numpy())
    video_bytes = subprocess.check_output([vhs.ffmpeg_path, "-v", "error", "-i", str(movie),
                                          "-map", "0:v", "-pix_fmt", pixel_format,
                                          "-f", "rawvideo", "-"])
    frame_words = 64 * 1024 * (3 if number > 3 else 2)
    luminance = np.frombuffer(video_bytes, "<u2").reshape(6, frame_words)[:, :64 * 1024]
    assert np.unique(luminance[0, :1024]).size > 256
    levels = luminance[:, -1024:].mean(axis=1)
    np.testing.assert_allclose(levels, 64 + np.arange(6) * 876 / 8, atol=3)
    print(vhs.ffmpeg_path, choice, video["pix_fmt"], video["duration"], soundtrack["duration"])


@pytest.mark.parametrize("trim", [True, False])
def test_installed_vhs_short_audio(h3, installed_vhs, monkeypatch, trim):
    stream, _ = h3
    vhs, ffprobe = installed_vhs
    audio = {"waveform": torch.zeros(1, 2, 4000), "sample_rate": 48000}
    workflow = {"workflow": {"extra": {"VHS_KeepIntermediate": False}}}
    movie, _ = _encode_frame_sequence(stream, vhs, monkeypatch, audio, "422 HQ",
                                      trim, save_metadata=False, extra_pnginfo=workflow)
    info = json.loads(subprocess.check_output(
        [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(movie)]
    ))
    video, soundtrack = info["streams"]
    frames = int(video["nb_frames"])
    assert 0 < frames < 6 if trim else frames == 6
    assert float(soundtrack["duration"]) == pytest.approx(4000 / 48000, abs=1e-6)
    assert "comment" not in info["format"]["tags"]
    assert not movie.with_name(movie.name.replace("-audio.mov", ".mov")).exists()


def test_installed_vhs_prores_without_audio(h3, installed_vhs, monkeypatch):
    stream, _ = h3
    vhs, ffprobe = installed_vhs
    movie, _ = _encode_frame_sequence(stream, vhs, monkeypatch, None, "422 HQ")
    info = json.loads(subprocess.check_output(
        [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(movie)]
    ))
    video, = info["streams"]
    assert not movie.stem.endswith("-audio")
    assert video["codec_name"] == "prores"
    assert video["color_space"] == "bt709"
    assert int(video["nb_frames"]) == 6


def test_installed_vhs_seven_clip_music_timing(h3, installed_vhs, monkeypatch):
    stream, _ = h3
    _, ffprobe = installed_vhs
    decoded = []
    released = []

    def decode(_vae, video):
        clip_number = int(video[0, 0, 0, 0, 0])
        decoded.append(clip_number)
        frames = stream._pixel_frames(video.shape[2])
        return torch.full((frames, 32, 32, 3), clip_number / 8)

    monkeypatch.setattr(stream, "_decode_h3_video_cpu", decode)
    monkeypatch.setattr(stream, "_release_decode_memory", lambda: released.append(decoded[-1]))
    clips = {
        f"clip_{index}": {"samples": (torch.full((1, 1, steps, 2, 2), index),
                                      torch.zeros((1, 1, 2, 1)))}
        for index, steps in enumerate([107] * 6 + [67], start=1)
    }
    audio = {"waveform": torch.zeros((1, 2, 92 * 48000)), "sample_rate": 48000}
    result = stream.MiniMaxH3StreamLiveMusicVideoToVHS().stream_to_vhs(
        video_vae=None, master_audio=audio, input_count=7, context_frames=39,
        video_overlap_frames=39, pix_fmt="ProRes", trim_to_audio=False,
        filename_prefix="seven-clips", **clips,
    )
    assert decoded == released == list(range(1, 8))
    movie = result["result"][0][1][-1]
    info = json.loads(subprocess.check_output(
        [ffprobe, "-v", "error", "-show_streams", "-of", "json", movie]
    ))
    video, soundtrack = info["streams"]
    assert video["profile"] == "Standard"
    assert int(video["nb_frames"]) == 2164
    assert video["avg_frame_rate"] == "24/1"
    assert float(video["duration"]) == pytest.approx(2164 / 24)
    assert float(soundtrack["duration"]) == pytest.approx(92)
