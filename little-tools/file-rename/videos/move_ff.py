import os
import re
import shutil
import sys

# 用法: 把脚本放进待处理目录执行 python move_ff.py，只处理脚本所在目录
#   递归移平子文件夹 + 清理文件名（方括号、@ 前缀）+ 删空目录 + 根目录文件改名
#   python move_ff.py rename: 递归清理当前目录及所有子目录中的文件名
#   python move_ff.py urls: 递归查找并删除 .url 文件


def remove_brackets(name):
    """
    去掉文件名中的方括号，并在原 ']' 的位置补上 ' - ' 分隔符。

    规则：按方括号把文件名切成若干段，压缩每段空白、丢弃空段后用 ' - ' 连接。

    示例:
        '[Blacked] Hime Marie - Gym Body.mp4' -> 'Blacked - Hime Marie - Gym Body.mp4'
        'Title [1080p].mp4'                   -> 'Title - 1080p.mp4'
        '[A][B] Name.mp4'                     -> 'A - B - Name.mp4'

    参数:
        name (str): 文件名（可带扩展名）

    返回:
        str: 去掉方括号后的文件名；名字全是方括号时原样返回
    """
    if '[' not in name and ']' not in name:
        return name

    base, ext = os.path.splitext(name)
    parts = (' '.join(p.split()) for p in re.split(r'[\[\]]', base))
    new_base = ' - '.join(p for p in parts if p)

    return new_base + ext if new_base else name


def remove_at_prefix(name):
    """去掉最后一个 @ 及其之前的字符；@ 后为空时保留原名。"""
    _, separator, suffix = name.rpartition('@')
    return suffix if separator and suffix else name


def clean_filename(name):
    """依次去掉文件名中的方括号和 @ 前缀。"""
    return remove_at_prefix(remove_brackets(name))


def _unique_path(root_dir, filename):
    """
    在 root_dir 下为 filename 生成一个不冲突的路径（冲突时追加 _1、_2 ...）。
    """
    base, ext = os.path.splitext(filename)
    dest_path = os.path.join(root_dir, filename)
    counter = 0
    while os.path.exists(dest_path):
        counter += 1
        dest_path = os.path.join(root_dir, f"{base}_{counter}{ext}")
    return dest_path


def _resolve_dir(path):
    """
    返回目录的绝对路径；目录不存在时打印错误并返回 None。
    """
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        print(f"错误：目录不存在 - {path}")
        return None
    return path


def move_files_from_subfolders(root_dir):
    """
    一次性完成：递归把各级子文件夹中的文件移到根目录（顺带清理文件名）、
    删除空子文件夹，并对根目录原有文件也做一次清理重命名。
    """
    if not (root_dir := _resolve_dir(root_dir)):
        return

    print(f"开始处理目录: {root_dir}")

    # 1. 收集子目录中的文件（先收集再移动，避免边遍历边改动目录）
    pending = []
    for current_root, dirs, files in os.walk(root_dir):
        if current_root == root_dir:
            continue
        pending.extend(os.path.join(current_root, f) for f in files)

    # 2. 移动到根目录，并清理文件名
    for src_path in pending:
        filename = os.path.basename(src_path)
        dest_path = _unique_path(root_dir, clean_filename(filename))  # 目标已存在时自动加后缀
        shutil.move(src_path, dest_path)
        print(f"  移动文件: {filename} -> {os.path.basename(dest_path)}")

    # 3. 自底向上删除空子文件夹
    for current_root, dirs, files in os.walk(root_dir, topdown=False):
        if current_root == root_dir:
            continue
        if os.listdir(current_root):  # 如果非空
            print(f"警告：子文件夹非空，未删除 - {current_root}")
            continue
        os.rmdir(current_root)
        print(f"删除空子文件夹: {current_root}")

    # 4. 根目录原有的文件也清理文件名
    rename_files_recursively(root_dir)

    print("处理完成。")


def rename_files_recursively(root_dir):
    """递归清理当前目录及所有子目录中的文件名。"""
    if not (root_dir := _resolve_dir(root_dir)):
        return

    print(f"开始递归清理文件名: {root_dir}")
    for current_root, dirs, files in os.walk(root_dir):
        for filename in files:
            new_name = clean_filename(filename)
            if new_name == filename:
                continue
            src_path = os.path.join(current_root, filename)
            new_path = _unique_path(current_root, new_name)
            os.rename(src_path, new_path)
            print(f"  重命名文件: {src_path} -> {new_path}")

    print("重命名完成。")


def delete_url_files(root_dir):
    """递归查找并删除所有 .url 文件。"""
    if not (root_dir := _resolve_dir(root_dir)):
        return

    print(f"开始查找并删除 .url 文件: {root_dir}")

    count = 0
    for current_root, dirs, files in os.walk(root_dir):
        for filename in files:
            if not filename.lower().endswith(".url"):
                continue
            path = os.path.join(current_root, filename)
            os.remove(path)
            count += 1
            print(f"  已删除: {path}")

    print(f"处理完成，共删除 {count} 个 .url 文件。")


if __name__ == "__main__":
    args = sys.argv[1:]

    # 只处理脚本所在目录：无参数执行移平+清理，也可单独执行重命名或删除 .url 文件
    commands = {
        "rename": rename_files_recursively,
        "urls": delete_url_files,
    }
    if args and (len(args) != 1 or args[0] not in commands):
        print(f"错误：无法识别的参数 - {' '.join(args)}")
        print("用法: python move_ff.py [rename|urls]")
        sys.exit(1)

    root_dir = os.path.dirname(os.path.abspath(__file__))
    if args:
        commands[args[0]](root_dir)
    else:
        move_files_from_subfolders(root_dir)
