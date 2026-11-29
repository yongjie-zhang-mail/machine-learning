import os
from pathlib import Path

SIZE_THRESHOLD = 900 * 1024


def find_large_files(directory: Path) -> list[tuple[Path, int]]:
    """递归查找目录中所有大于 900 KB 的文件，并按路径排序。"""
    large_files = []
    pending = [directory]

    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_file():
                    if (size := entry.stat().st_size) > SIZE_THRESHOLD:
                        large_files.append((Path(entry.path).resolve(), size))
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))

    return sorted(large_files, key=lambda item: item[0])


def main() -> None:
    directory = Path.cwd()
    large_files = find_large_files(directory)

    print(f"扫描目录：{directory.resolve()}")
    if not large_files:
        print("未找到大于 900 KB 的文件。")
        return

    print(f"找到 {len(large_files)} 个大于 900 KB 的文件：")
    for path, size in large_files:
        print(f"{size / 1024:.2f} KB\t{path}")


if __name__ == "__main__":
    main()
