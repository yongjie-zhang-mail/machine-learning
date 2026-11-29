# File Processing

一个基于 Python 标准库的文件扫描工具，递归查找当前工作目录中严格大于 900 KB 的文件，并按路径排序输出文件大小和绝对路径。

## 环境要求

- Python 3.13 或更高版本
- [uv](https://docs.astral.sh/uv/)（可选）

## 使用方法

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
