"""uv / uvx 运行环境辅助。

为什么需要这个模块
-----------------
uv 运行时会锁定并写入三个目录：

    UV_CACHE_DIR          %LOCALAPPDATA%\\uv\\cache
    UV_TOOL_DIR           %APPDATA%\\uv\\tools
    UV_PYTHON_INSTALL_DIR %APPDATA%\\uv\\python

在受限上下文里（低完整性级别、沙盒进程、或 ACL 被收紧的账户）这些目录不可
写，uv 会在第一个需要写入的地方直接失败：

    error: Could not acquire lock cause: failed to open file
    C:\\Users\\<user>\\AppData\\Local\\uv\\cache\\.lock: 拒绝访问。 (os error 5)

只重定向 UV_CACHE_DIR 还不够：uvx 随后会在 tools 目录再锁一次
（`%APPDATA%\\uv\\tools\\.lock`），所以三个目录都要一起处理。

复用优先，下载其次
-----------------
把三个目录整体重定向到项目内，等于让 uv 认为缓存是空的：
`uvx --torch-backend=cu128 muscriptor` 会重新下载并解压整套 CUDA 版 PyTorch
（2.6 GB 以上），每次启动都重来一遍，而界面上没有任何进度，看起来就是卡死。

所以这里先做一件便宜得多的事：只要 uv 的全局缓存里曾经成功跑过 muscriptor，
就存在一个完整、可重定位（`relocatable = true`）的虚拟环境：

    <UV_CACHE_DIR>\\archive-v0\\<id>\\Scripts\\muscriptor.exe

直接调用这个 exe 就能转录，完全不需要 uv 参与，因此也不需要写缓存目录。只有
在缓存里确实找不到可用环境时，才回退到 uvx，并按需重定向三个目录。

用户显式设置的环境变量永远优先，不会被覆盖。
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

# 环境变量 -> 项目内的回退子目录
PROJECT_SUBDIRS = {
    "UV_CACHE_DIR": ".uv-cache",
    "UV_TOOL_DIR": ".uv-tools",
    "UV_PYTHON_INSTALL_DIR": ".uv-python",
}

# 一个可复用的 muscriptor 环境至少要满足这些。
CACHED_EXE = Path("Scripts") / "muscriptor.exe"
CACHED_PACKAGES = Path("Lib") / "site-packages"
CACHED_REQUIRED = ("muscriptor", "torch")


def add_winget_links_to_path() -> None:
    """winget 安装的 uv/uvx 位于 Links 目录，可能不在当前 PATH 里。"""
    local = os.environ.get("LOCALAPPDATA", "")
    if not local:
        return
    links = Path(local) / "Microsoft" / "WinGet" / "Links"
    if not links.is_dir():
        return
    current = os.environ.get("PATH", "")
    if str(links) not in current.split(os.pathsep):
        os.environ["PATH"] = str(links) + os.pathsep + current


def find_uvx() -> str | None:
    """定位 uvx 可执行文件，找不到返回 None。"""
    add_winget_links_to_path()
    found = shutil.which("uvx") or shutil.which("uvx.exe")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA", "")
    if not local:
        return None
    candidates = [
        Path(local) / "Microsoft" / "WinGet" / "Links" / "uvx.exe",
        Path(local) / "Programs" / "uv" / "uvx.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def default_dirs() -> dict[str, Path | None]:
    """uv 三个可写目录的默认值；非 Windows 一律返回 None（不做干预）。"""
    if os.name != "nt":
        return {name: None for name in PROJECT_SUBDIRS}

    local = os.environ.get("LOCALAPPDATA", "")
    roaming = os.environ.get("APPDATA", "")
    return {
        "UV_CACHE_DIR": Path(local) / "uv" / "cache" if local else None,
        "UV_TOOL_DIR": Path(roaming) / "uv" / "tools" if roaming else None,
        "UV_PYTHON_INSTALL_DIR": Path(roaming) / "uv" / "python" if roaming else None,
    }


def is_writable(directory: Path) -> bool:
    """uv 能否在这个目录里落盘（含 `.lock` 的创建与加锁）。"""
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False

    lock = directory / ".lock"
    try:
        if lock.exists():
            # 已存在时，uv 需要以写方式打开它来加锁。
            with lock.open("ab"):
                pass
            return True
    except OSError:
        return False

    probe = directory / f".write-probe-{os.getpid()}"
    try:
        probe.write_bytes(b"")
    except OSError:
        return False
    try:
        probe.unlink()
    except OSError:
        # 写成功了但删不掉，目录仍然是可写的。
        pass
    return True


def cache_roots() -> list[Path]:
    """uv 缓存目录候选，按优先级去重：显式环境变量优先，其次是默认位置。"""
    roots: list[Path] = []
    explicit = os.environ.get("UV_CACHE_DIR", "").strip()
    if explicit:
        roots.append(Path(explicit).expanduser())
    default = default_dirs().get("UV_CACHE_DIR")
    if default is not None:
        roots.append(default)

    seen: set[str] = set()
    unique: list[Path] = []
    for root in roots:
        key = str(root).lower()
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _torch_version(site_packages: Path) -> str | None:
    """读取缓存环境里的 torch 版本，读不到返回 None。"""
    version_file = site_packages / "torch" / "version.py"
    try:
        text = version_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = re.search(r"""^__version__\s*=\s*['"]([^'"]+)['"]""", text, re.MULTILINE)
    return match.group(1) if match else None


def find_cached_muscriptor() -> dict | None:
    """在 uv 全局缓存里找一个已经装好的 muscriptor 环境，直接复用。

    命中时返回 dict：
        exe       —— 可以直接调用的 muscriptor.exe
        env_dir   —— 该环境根目录（含 Scripts / Lib）
        cache_dir —— 所属的 uv 缓存根
        torch     —— 环境里的 torch 版本，例如 "2.11.0+cu128"
        cuda      —— torch 是否为 CUDA 构建

    多个候选时优先 CUDA 构建，其次取最近修改的那个。找不到返回 None。
    """
    best: dict | None = None
    for root in cache_roots():
        archive = root / "archive-v0"
        try:
            entries = list(archive.iterdir())
        except OSError:
            continue

        for env_dir in entries:
            exe = env_dir / CACHED_EXE
            if not exe.is_file():
                continue
            site_packages = env_dir / CACHED_PACKAGES
            if not all((site_packages / name).is_dir() for name in CACHED_REQUIRED):
                continue

            torch_version = _torch_version(site_packages)
            cuda = bool(torch_version and "cu" in torch_version)
            try:
                mtime = exe.stat().st_mtime
            except OSError:
                mtime = 0.0
            score = (1 if cuda else 0, mtime)

            if best is None or score > best["_score"]:
                best = {
                    "_score": score,
                    "exe": exe,
                    "env_dir": env_dir,
                    "cache_dir": root,
                    "torch": torch_version,
                    "cuda": cuda,
                }

    if best is not None:
        best.pop("_score", None)
    return best


def resolve_dirs(base: Path) -> dict[str, Path]:
    """返回需要覆盖的目录；只包含默认目录不可用的项。"""
    base = Path(base)
    defaults = default_dirs()
    resolved: dict[str, Path] = {}

    for name, subdir in PROJECT_SUBDIRS.items():
        explicit = os.environ.get(name, "").strip()
        if explicit:
            # 用户显式指定，尊重用户的选择。
            resolved[name] = Path(explicit).expanduser()
            continue

        system_dir = defaults[name]
        if system_dir is not None and is_writable(system_dir):
            continue

        resolved[name] = base / subdir

    return resolved


def build_runtime_env(**overrides: str | None) -> dict[str, str]:
    """构造直接调用缓存环境的子进程用环境变量。

    这条路完全不经过 uv，因此不需要也不应该改写 UV_* 三个目录。
    """
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    for key, value in overrides.items():
        if value is not None:
            env[key] = value
    return env


def build_env(base: Path, **overrides: str | None) -> dict[str, str]:
    """构造调用 uv/uvx 子进程用的环境变量。"""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    for name, directory in resolve_dirs(Path(base)).items():
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        env[name] = str(directory)

    for key, value in overrides.items():
        if value is not None:
            env[key] = value
    return env


def failure_hint(base: Path, log: str) -> str:
    """针对 uv 目录锁失败补充可执行的修复提示，其他错误返回空串。"""
    lowered = log.lower()
    if "could not acquire lock" not in lowered and "os error 5" not in lowered:
        return ""

    base = Path(base)
    lines = [
        "",
        "",
        "—— uv 目录写入失败（os error 5 / 拒绝访问）——",
        "uv 无法创建或锁定 cache / tools / python 目录。常见原因：受限账户或",
        "沙盒进程、杀毒软件占用、目录 ACL 被收紧。可以这样绕过：",
        "",
        f"  set UV_CACHE_DIR={base / PROJECT_SUBDIRS['UV_CACHE_DIR']}",
        f"  set UV_TOOL_DIR={base / PROJECT_SUBDIRS['UV_TOOL_DIR']}",
        f"  set UV_PYTHON_INSTALL_DIR={base / PROJECT_SUBDIRS['UV_PYTHON_INSTALL_DIR']}",
        "",
        "然后重新启动服务；或在管理员权限下把 %LOCALAPPDATA%\\uv 和",
        "%APPDATA%\\uv 的修改权限授予当前用户。",
    ]
    return "\n".join(lines)
