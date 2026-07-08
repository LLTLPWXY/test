"""项目路径工具：无论从哪个目录运行脚本，路径均相对于项目根目录解析。"""

import os

# src/paths.py -> src -> 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_path(path: str) -> str:
    """将相对路径解析为基于项目根目录的绝对路径。"""
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))
