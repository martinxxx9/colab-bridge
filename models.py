"""Perfiles estimados. Tamaños en GiB, coste de caché en KiB por token."""
import json
import re
import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


# Resolve filenames and sizes on demand, like a pasted Hugging Face URL.
EXTRA_REPOS = (
    "sergiogmn/Inkling-2-Mini-Cyber-GGUF",
    "rayanupc/Llama-3.2-3B-Cyber-Abliterated-GGUF",
    "mradermacher/Qwen3.5-9B-CyberSecurity-Abliterated-i1-GGUF",
    "mradermacher/GPT-OSS-Cybersecurity-20B-Merged-advanced-abliterated-GGUF",
    "mradermacher/GPT-OSS-Cybersecurity-20B-Merged-informed-abliterated-GGUF",
    "IMPERUM/Imperum-CybersecurityLLM-v1.0-GGUF",
    "unsloth/Qwen3.5-4B-GGUF",
    "unsloth/Qwen3.5-9B-GGUF",
    "unsloth/Qwen3.5-27B-GGUF",
    "unsloth/gpt-oss-20b-GGUF",
    "unsloth/Qwen3-Coder-Next-GGUF",
)


@dataclass(frozen=True)
class Model:
    name: str
    repo: str
    file: str
    category: str
    size: float
    kv: int
    limit: int
    projection: str = ""
    quant: str = ""

    def memory(self, context, vision=False):
        return self.size + max(2.4, self.size * .12) + context * self.kv / 1048576 + (1.2 if vision and self.projection else 0)

    def context(self, available, vision=False, requested=0):
        if self.projection and available < 48 and not requested and self.limit >= 32768:
            requested = 32768 if self.memory(32768, vision) <= available else 0
        options = [requested] if requested else [131072, 65536, 32768, 16384, 8192, 4096]
        return next((n for n in options if n <= self.limit and self.memory(n, vision) <= available), 0)

    def args(self, context, vision):
        alias = re.sub("[^a-z0-9]+", "-", self.name.lower()).strip("-")[:44] or "model"
        alias += "-" + hashlib.sha256((self.repo + "/" + self.file).encode()).hexdigest()[:7]
        return ["up", "--existing", "--test-tools", "--tunnel", "ssh", "--provider", "colab",
                "--repo", self.repo, "--model-file", self.file, "--alias", alias,
                *(["--quant", self.quant] if self.quant else []),
                "--display-name", self.name + " · Colab", "--context", str(context),
                "--output", str(min(16384, context // 2)), "--size-gib", str(self.size),
                *(["--mmproj-file", self.projection] if vision and self.projection else ["--no-mmproj"])]


@lru_cache(maxsize=4)
def _catalog_rows(source, mtime_ns, size, inode):
    # sync_catalog replaces the file atomically. Invalidate even for same-size updates.
    return json.loads(source.read_text("utf-8-sig"))


def catalog(quant, path=None):
    source = path if path and path.is_file() else Path(__file__).with_name("catalog.json")
    stat = source.stat()
    rows = _catalog_rows(source, stat.st_mtime_ns, stat.st_size, stat.st_ino)
    for name, repo, category, q4, q6, kv, limit, *proj in rows:
        size = q4 if quant == "Q4_K_M" else q6
        if size:
            file = repo.split("/")[1].removesuffix("-GGUF") + "-" + quant + ".gguf"
            yield Model(name + " · " + quant, repo, file, category, size, kv, limit, *proj, quant=quant)


def hf_json(path):
    with urlopen("https://huggingface.co/api/models" + path, timeout=18) as response:
        return json.loads(response.read(12000000))


def search(query):
    repo = query.removeprefix("https://huggingface.co/").strip("/")
    if "/" not in repo:
        return [r["id"] for r in hf_json("?filter=gguf&limit=18&search=" + quote(repo))
                if not r.get("private") and not r.get("gated")]
    repo = "/".join(repo.split("/")[:2])
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or ".." in repo:
        raise ValueError("Repositorio no válido")
    data = hf_json("/" + repo + "?blobs=true")
    if data.get("private") or data.get("gated"):
        return []
    results = []
    for item in data["siblings"]:
        f = item["rfilename"]
        size = item.get("size")
        if (isinstance(size, int) and size >= 2**20 and
                re.fullmatch(r"[\w.+/-]+\.gguf", f, re.I) and not f.startswith(("/", "-"))
                and ".." not in f and not re.search("mmproj|[0-9]-of-[0-9]", f, re.I)):
            results.append(Model(f[:-5], repo, f, "Externo", size / 2**30, 256, 8192))
    return results
