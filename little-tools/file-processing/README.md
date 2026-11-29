# File Processing

提供大文件扫描和 WMV 视频合并工具：

- `pic_tools.py`：递归查找当前工作目录中严格大于 900 KB 的文件，并按路径排序输出文件大小和绝对路径。
- `video_tools.py`：将当前工作目录中的多个 WMV 视频合并为高压缩 H.265 MP4。

## 环境要求

- Python 3.13 或更高版本
- [uv](https://docs.astral.sh/uv/)

安装项目依赖：

```bash
cd little-tools/file-processing
uv sync
```

视频工具优先使用系统 `ffmpeg`；未安装时自动使用 `imageio-ffmpeg` 自带的 FFmpeg，无需单独配置。

## 大文件扫描：pic_tools.py

进入工具目录后运行：

```bash
cd little-tools/file-processing
uv run python pic_tools.py
```

也可以直接使用 Python：

```bash
python pic_tools.py
```

输出示例：

```text
扫描目录：/path/to/directory
找到 2 个大于 900 KB 的文件：
1024.00 KB	/path/to/directory/example.zip
2048.50 KB	/path/to/directory/nested/video.mp4
```

如果没有符合条件的文件，则输出：

```text
未找到大于 900 KB 的文件。
```

> 注意：扫描范围是执行命令时的当前工作目录。如需扫描其他目录，请先切换到目标目录，再调用脚本的绝对路径。

## WMV 视频合并：video_tools.py

脚本扫描当前工作目录第一层的 WMV 文件，扩展名不区分大小写，不递归扫描子目录。文件按自然文件名顺序合并，例如 `2.wmv` 排在 `10.wmv` 前。当前目录没有 WMV 文件时，脚本会报错并退出。

合并时分别读取每个 WMV 并统一音视频流格式，支持混合仅含视频和同时包含音视频的文件。无音频片段会自动补充等长静音，有音频片段会保留声音并统一转换为 AAC。

在存放 WMV 文件的目录中运行，并将 `/path/to/little-tools/file-processing` 替换为本项目的实际路径：

```bash
cd /path/to/videos
uv run --project /path/to/little-tools/file-processing \
  python /path/to/little-tools/file-processing/video_tools.py
```

默认在当前目录生成 `merged.mp4`，也可以通过 `--output` 指定其他输出路径：

```bash
uv run --project /path/to/little-tools/file-processing \
  python /path/to/little-tools/file-processing/video_tools.py \
  --output merged.mp4
```

> 注意：输出路径必须使用 `.mp4` 扩展名。目标文件已存在时会直接覆盖，不会要求确认，无需额外指定覆盖参数。

可用参数：

| 参数 | 说明 |
| --- | --- |
| `-o, --output` | 输出 MP4 文件路径，默认为 `merged.mp4`，覆盖同名文件 |
| `--crf` | H.265 质量参数，范围为 0～51；数值越大，体积越小、画质越低，默认为 28 |

默认编码设置：

- H.265（libx265），CRF 28，`slow` 预设。
- 超过 1080p 的视频按比例缩小，低分辨率视频不放大。
- 缩放时保留原始显示长宽比，包括使用非方形像素的视频。
- 帧率最高限制为 30fps，低帧率视频不补帧。
- `yuv420p` 像素格式和 `hvc1` 标签，兼顾手机兼容性。
- AAC 立体声音频，48 kHz、96 kbps。
- 启用 `faststart`，便于手机播放和拖动。

如需进一步减小体积，可尝试 `--crf 30`；如需保留更多细节，可尝试 `--crf 26`。
