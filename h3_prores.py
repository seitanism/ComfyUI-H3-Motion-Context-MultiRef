"""VHS-backed ProRes video encoding with a separate, lossless video remux."""

import inspect
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


_FORMAT_NAME = "h3-stream-prores.json"
_FORMAT_GROUP = "VHS_video_formats"


def _register_format(vhs_module):
    import folder_paths

    path = Path(__file__).resolve().parent / "video_formats" / _FORMAT_NAME
    builtin_dir = getattr(vhs_module, "base_formats_dir", None)
    registry = folder_paths.folder_names_and_paths
    if not path.is_file() or not builtin_dir or _FORMAT_GROUP not in registry:
        raise RuntimeError(
            "H3 ProRes format unavailable. Verify that MultiRef includes "
            "video_formats/h3-stream-prores.json and that VideoHelperSuite supports "
            "the VHS_video_formats folder registry."
        )
    paths, extensions = registry[_FORMAT_GROUP]
    if str(path.parent) not in paths:
        # A fresh VHS installation initializes the path list as an empty tuple.
        registry[_FORMAT_GROUP] = ([*paths, str(path.parent)], extensions)
    resolved = folder_paths.get_full_path(_FORMAT_GROUP, _FORMAT_NAME)
    if (not resolved or Path(resolved).resolve() != path
            or (Path(builtin_dir) / (_FORMAT_NAME + ".json")).exists()):
        raise RuntimeError(f"H3 ProRes format is shadowed in VideoHelperSuite: {_FORMAT_NAME}")


def _check_encoders(ffmpeg, audio):
    hint = (
        "Set VHS_FORCE_FFMPEG_PATH to an FFmpeg build with prores_ks and "
        "pcm_s24le, then restart ComfyUI."
    )
    if not ffmpeg:
        raise RuntimeError(f"VideoHelperSuite has no FFmpeg executable. {hint}")
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"], check=True, capture_output=True,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Could not query VideoHelperSuite FFmpeg at {ffmpeg}. {hint}") from exc
    encoders = {columns[1] for line in result.stdout.splitlines()
                if len(columns := line.split()) >= 2 and len(columns[0]) == 6}
    required = {"prores_ks", "pcm_s24le"} if audio is not None else {"prores_ks"}
    missing = required - encoders
    if missing:
        raise RuntimeError(f"FFmpeg at {ffmpeg} is missing {', '.join(sorted(missing))}. {hint}")


def _mux_audio(ffmpeg, video, audio, trim_to_audio):
    output = video.with_stem(video.stem + "-audio")
    waveform = audio["waveform"]
    samples = waveform[0].detach().cpu().float().transpose(0, 1).contiguous().numpy()
    samples = samples.astype("<f4", copy=False)
    args = [
        ffmpeg, "-v", "error", "-i", str(video), "-f", "f32le",
        "-ar", str(audio["sample_rate"]), "-ac", str(waveform.shape[1]), "-i", "-",
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "pcm_s24le",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+write_colr",
    ]
    if trim_to_audio:
        args.append("-shortest")
    # Publish the numbered output only after FFmpeg has finished the MOV.
    with TemporaryDirectory(prefix=".h3-prores-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        try:
            subprocess.run(
                [*args, str(staged)], input=memoryview(samples).cast("B"),
                capture_output=True, check=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"H3 ProRes PCM audio mux failed: {detail}") from exc
        output.touch(exist_ok=False)
        try:
            staged.replace(output)
        except OSError:
            output.unlink(missing_ok=True)
            raise
    return output


def combine_prores(vhs, common, profile, audio, trim_to_audio):
    vhs_module = inspect.getmodule(vhs.combine_video)
    _register_format(vhs_module)
    ffmpeg = getattr(vhs_module, "ffmpeg_path", None)
    _check_encoders(ffmpeg, audio)
    profile_number, output_pixel_format = profile
    # VHS always adds -shortest when it handles audio. Keep its frame writer,
    # numbered filenames, and metadata, then copy the video stream during mux.
    result = vhs.combine_video(
        **common, format=f"video/{_FORMAT_NAME}", audio=None,
        profile=str(profile_number), pix_fmt=output_pixel_format,
    )
    save_output, files = result["result"][0]
    video = Path(files[-1])
    if not video.is_file() or not video.stat().st_size:
        raise RuntimeError("VideoHelperSuite did not write the H3 ProRes MOV. Check the FFmpeg log.")
    if audio is not None:
        output = _mux_audio(ffmpeg, video, audio, trim_to_audio)
        workflow = (common["extra_pnginfo"] or {}).get("workflow", {})
        if workflow.get("extra", {}).get("VHS_KeepIntermediate", True) is False:
            video.unlink()
            files = files[:-1]
        result["result"] = ((save_output, [*files, str(output)]),)
        result["ui"]["gifs"][0].update(filename=output.name, fullpath=str(output))
    return result
