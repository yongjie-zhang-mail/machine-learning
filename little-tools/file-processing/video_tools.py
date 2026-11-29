"""合并当前目录中的 WMV 视频为高压缩 H.265 MP4。

用法：
    uv run python video_tools.py
    uv run python video_tools.py --output merged.mp4
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

DEFAULT_OUTPUT = "merged.mp4"
DEFAULT_CRF = 28
VIDEO_FILTER = (
    "scale=w='min(iw,1920)':h='min(ih,1080)':"
    "force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,"
    "fps=fps='min(source_fps,30)',format=yuv420p"
)


def natural_sort_key(path: Path) -> list[str | int]:
    """按文件名中的数字排序，例如 2.wmv 排在 10.wmv 前。"""
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", path.name)
    ]


def find_wmv_files(directory: Path) -> list[Path]:
    """查找目录第一层中的 WMV 文件，不递归扫描子目录。"""
    files = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".wmv"
    ]
    return sorted(files, key=natural_sort_key)


def probe_media(path: Path) -> tuple[float, bool]:
    """读取视频时长及是否包含音频，用于统一 concat 滤镜的输入。"""
    reader = imageio_ffmpeg.read_frames(str(path))
    try:
        metadata = next(reader)
    finally:
        reader.close()

    duration = float(metadata.get("duration", 0))
    if duration <= 0:
        raise RuntimeError(f"无法读取视频时长：{path}")
    return duration, bool(metadata.get("audio_codec"))


def build_concat_filter(media: list[tuple[float, bool]]) -> str:
    """统一各片段的流布局，无音频片段补静音，避免 concat 丢流或错位。"""
    filters = []
    segment_inputs = []

    for index, (duration, has_audio) in enumerate(media):
        filters.append(
            f"[{index}:v:0]{VIDEO_FILTER},setpts=PTS-STARTPTS[v{index}]"
        )
        if has_audio:
            filters.append(
                f"[{index}:a:0]aresample=sample_rate=48000:async=1:first_pts=0,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"asetpts=PTS-STARTPTS[a{index}]"
            )
        else:
            filters.append(
                "anullsrc=channel_layout=stereo:sample_rate=48000,"
                f"atrim=duration={duration:.6f},asetpts=PTS-STARTPTS[a{index}]"
            )
        segment_inputs.append(f"[v{index}][a{index}]")

    filters.append(
        f"{''.join(segment_inputs)}concat=n={len(media)}:v=1:a=1[vout][aout]"
    )
    return ";".join(filters)


def find_ffmpeg() -> str:
    """优先使用系统 FFmpeg，否则使用 imageio-ffmpeg 自带的可执行文件。"""
    if ffmpeg := shutil.which("ffmpeg"):
        return ffmpeg
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (OSError, RuntimeError) as error:
        raise RuntimeError("无法找到或启动 FFmpeg。") from error


def merge_wmv_videos(
    directory: Path,
    output: Path,
    crf: int = DEFAULT_CRF,
) -> Path:
    """按自然文件名顺序合并 WMV，覆盖输出同名的 H.265/AAC MP4。"""
    directory = directory.resolve()
    output = output.resolve()
    files = find_wmv_files(directory)

    if not files:
        raise RuntimeError(f"当前目录没有 WMV 视频：{directory}")
    if output.suffix.lower() != ".mp4":
        raise ValueError("输出文件必须使用 .mp4 扩展名。")
    ffmpeg = find_ffmpeg()

    media = [probe_media(path) for path in files]

    print(f"扫描目录：{directory}")
    print(f"按以下顺序合并 {len(files)} 个视频：")
    for index, (path, (_, has_audio)) in enumerate(
        zip(files, media, strict=True), start=1
    ):
        audio_note = "" if has_audio else "（无音频，补静音）"
        print(f"  {index:>3}. {path.name}{audio_note}")

    command = [ffmpeg, "-hide_banner", "-y"]
    for path in files:
        command.extend(["-fflags", "+genpts", "-i", str(path)])
    command.extend(
        [
            "-filter_complex",
            build_concat_filter(media),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-sn",
            "-dn",
            "-c:v",
            "libx265",
            "-preset",
            "slow",
            "-crf",
            str(crf),
            "-profile:v",
            "main",
            "-level:v",
            "4.1",
            "-tag:v",
            "hvc1",
            "-pix_fmt",
            "yuv420p",
            "-x265-params",
            "log-level=error:ref=3:bframes=3",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            "90000",
            "-map_metadata",
            "-1",
            "-shortest",
            str(output),
        ]
    )
    subprocess.run(command, check=True)

    size_mb = output.stat().st_size / (1024 * 1024)
    print(f"\n合并完成：{output}")
    print(f"文件大小：{size_mb:.2f} MB")
    return output


def crf_value(value: str) -> int:
    crf = int(value)
    if not 0 <= crf <= 51:
        raise argparse.ArgumentTypeError("CRF 必须在 0 到 51 之间。")
    return crf


def main() -> int:
    parser = argparse.ArgumentParser(
        description="将当前目录中的 WMV 视频按文件名顺序合并为高压缩 H.265 MP4。"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT),
        help=f"输出文件名（默认：{DEFAULT_OUTPUT}，覆盖同名文件）",
    )
    parser.add_argument(
        "--crf",
        type=crf_value,
        default=DEFAULT_CRF,
        help="H.265 质量参数，越大体积越小（默认：28，建议 26～30）",
    )
    args = parser.parse_args()

    try:
        merge_wmv_videos(
            directory=Path.cwd(),
            output=args.output,
            crf=args.crf,
        )
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"\n错误：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
