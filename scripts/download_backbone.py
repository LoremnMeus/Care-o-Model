import os

os.environ["HF_HUB_DISABLE_XET"] = "1"

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from huggingface_hub import snapshot_download


def _stream(url: str, destination: Path) -> None:
    import urllib.request

    request = urllib.request.Request(url, headers={"User-Agent": "careo-download"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=60) as response, destination.open("wb") as handle:
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    target = ROOT / "models" / "Qwen2.5-1.5B"
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="Qwen/Qwen2.5-1.5B",
        local_dir=str(target),
        max_workers=4,
        ignore_patterns=["*.safetensors"],
    )
    weights = target / "model.safetensors"
    if not weights.exists() or weights.stat().st_size < 3_000_000_000:
        mirrors = (
            "https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B/resolve/master/model.safetensors",
            "https://hf-mirror.com/Qwen/Qwen2.5-1.5B/resolve/main/model.safetensors",
        )
        last_error: Exception | None = None
        for mirror in mirrors:
            print("streaming", mirror)
            try:
                _stream(mirror, weights)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                print("stream failed", exc)
        if last_error is not None:
            raise last_error
    print(target, weights.stat().st_size)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    main()
