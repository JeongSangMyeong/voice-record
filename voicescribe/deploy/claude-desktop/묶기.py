#!/usr/bin/env python3
"""Claude 앱에 추가하는 파일(.mcpb)을 만든다.

    python3 묶기.py            dist/녹음받아쓰기.mcpb 를 만든다
    python3 묶기.py --lock     requirements.in 을 고친 뒤 라이브러리 목록을 다시 정한다(uv 필요)

파이썬 표준 라이브러리만 쓴다. 설치 도구 uv 는 공식 배포본을 받아 확인값이 맞을 때만 넣는다.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REPOSITORY = PROJECT.parent
OUTPUT = HERE / "dist" / "녹음받아쓰기.mcpb"

UV_VERSION = "0.14.0"
UV_URL = (
    f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-x86_64-pc-windows-msvc.zip"
)
UV_SHA256 = "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"


def lock() -> None:
    subprocess.run(
        [
            "uv", "pip", "compile", "requirements.in", "--output-file", "server/requirements.txt",
            "--python-version", "3.11", "--python-platform", "x86_64-pc-windows-msvc",
            "--generate-hashes", "--only-binary", ":all:", "--no-header", "--upgrade", "--quiet",
        ],
        cwd=HERE,
        check=True,
    )


def uv_exe() -> bytes:
    cache = HERE / "dist" / f"uv-{UV_VERSION}.zip"
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(UV_URL, timeout=120) as response:  # noqa: S310 - 고정 주소
            cache.write_bytes(response.read())
    data = cache.read_bytes()
    if hashlib.sha256(data).hexdigest() != UV_SHA256:
        cache.unlink()
        raise SystemExit("uv 파일의 확인값이 다릅니다. 다시 받아 보고, 또 다르면 쓰지 마세요.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return archive.read("uv.exe")


def contents() -> dict[str, bytes]:
    """묶음에 들어갈 파일(uv 제외). 시험에서도 쓴다."""
    files = {
        "manifest.json": HERE / "manifest.json",
        "icon.png": REPOSITORY / "icon-512.png",
        "server/index.js": HERE / "server" / "index.js",
        "server/requirements.txt": HERE / "server" / "requirements.txt",
        "server/uv-LICENSE.txt": HERE / "server" / "uv-LICENSE.txt",
    }
    package = PROJECT / "src" / "voicescribe"
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        # 화면(web)과 다른 연결 방식은 이 묶음에서 쓰지 않는다.
        if relative.parts[0] in {"web", "mcp_server.py"}:
            continue
        files[f"server/python/voicescribe/{relative.as_posix()}"] = path
    return {name: path.read_bytes() for name, path in files.items()}


def build() -> Path:
    files = contents()
    files["server/bin/uv.exe"] = uv_exe()
    OUTPUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in files.items():
            archive.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    version = json.loads(files["manifest.json"])["version"]
    print(f"{OUTPUT} (판 {version}, {OUTPUT.stat().st_size / 1_000_000:.1f}MB)")
    return OUTPUT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", action="store_true", help="라이브러리 목록을 다시 정한다")
    if parser.parse_args().lock:
        lock()
    build()
