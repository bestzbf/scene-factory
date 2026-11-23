"""Download and verify the model weights used for photo geometry."""

from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
RELEASE = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv"
WEIGHTS = {
    "superpoint_v1.pth": (
        "superpoint_v1.pth",
        5206086,
        "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e",
    ),
    "superpoint_lightglue_v0-1_arxiv.pth": (
        "superpoint_lightglue.pth",
        47500279,
        "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a",
    ),
}


def sha256(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def verify_weights():
    for name, (_, _, expected) in WEIGHTS.items():
        path = WEIGHTS_DIR / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"{name} 缺失或校验失败。请运行 python download_weights.py。")


def download_file(url, partial, expected_size, expected_hash):
    for attempt in range(4):
        offset = partial.stat().st_size if partial.is_file() else 0
        headers = {"User-Agent": "SceneFactory-Photo-Demo"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                resuming = response.status == 206
                if resuming and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise OSError("下载响应没有返回请求的文件区间")
                with partial.open("ab" if resuming else "wb") as output:
                    copyfileobj(response, output, length=1024 * 1024)
        except (OSError, HTTPException) as exc:
            print(f"下载连接中断（{type(exc).__name__}）", flush=True)

        size = partial.stat().st_size if partial.is_file() else 0
        if size == expected_size and sha256(partial) == expected_hash:
            return
        if size >= expected_size:
            partial.unlink()
        if attempt < 3:
            print(f"重新尝试下载，已收到 {size} / {expected_size} 字节", flush=True)
    raise ValueError(f"{url.rsplit('/', 1)[-1]} 下载不完整或 SHA-256 校验失败。")


def main():
    WEIGHTS_DIR.mkdir(exist_ok=True)
    for name, (upstream_name, size, expected) in WEIGHTS.items():
        target = WEIGHTS_DIR / name
        if target.is_file() and sha256(target) == expected:
            print(f"已校验 {name}", flush=True)
            continue
        print(f"正在获取 {name}", flush=True)
        with TemporaryDirectory(prefix=".download-", dir=WEIGHTS_DIR) as scratch:
            partial = Path(scratch) / name
            download_file(f"{RELEASE}/{upstream_name}", partial, size, expected)
            partial.replace(target)
        print(f"已校验 {name}", flush=True)


if __name__ == "__main__":
    main()
