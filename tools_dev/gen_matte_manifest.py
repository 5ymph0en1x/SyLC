# tools_dev/gen_matte_manifest.py
"""Regenerates models/MATTE_MANIFEST.json: everything the in-app installer of
the human matte (MatAnyone 2) downloads, each file pinned by size and SHA-256.

    .venv\\Scripts\\python.exe tools_dev\\gen_matte_manifest.py

The matte is not part of the player. It runs in a Python interpreter of its
own, beside the executable, and `sylc/matte_fetcher.py` assembles that
interpreter on the user's machine from the publishers' own servers -- nothing
is redistributed by SyLC, which is what the MatAnyone 2 licence (S-Lab 1.0,
non-commercial) and the size (PyTorch alone is 2.7 GiB) both call for.

WHAT IS PINNED, AND WHY EXACTLY THESE VERSIONS

The set below is the runtime the matte was developed and measured with
(`tools_dev/setup_matanyone2_runtime.ps1` at the time: uv, Python 3.14, the
PyTorch cu128 index). `uv pip install` resolved "newest" on the day of that
run; resolving again today would hand the user a combination nothing was ever
run against, so every distribution is named with the version that venv holds.
To move a pin: rebuild a venv, run the matte in the player on real content,
then copy its versions here.

WHERE THE HASHES COME FROM -- never from a file this script merely received:

  * PyPI wheels and the one sdist: the SHA-256 PyPI publishes in its JSON API.
  * torch / torchvision: the `#sha256=` fragment of the PyTorch index.
  * the Python embeddable package: python.org publishes an MD5 and a size, not
    a SHA-256, so the archive is fetched once here, checked against both, and
    its SHA-256 computed.
  * the MatAnyone 2 sources: each file is fetched at the pinned COMMIT and its
    git blob id recomputed and compared with the commit's own tree (GitHub
    API), so the bytes are the commit's, whatever served them.
  * the checkpoints and the three torch.hub backbones: pinned below, as
    recorded when they were adopted (models_dev_nc/matanyone2/README.md), and
    compared with the local copies when those exist.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "models", "MATTE_MANIFEST.json")
USER_AGENT = "sylc-manifest-tool/1.0"

PYTHON_VERSION = "3.14.2"
PYTHON_TAG = "cp314"
PLATFORM = "win_amd64"
PYTHON_EMBED = f"python-{PYTHON_VERSION}-embed-amd64.zip"
PYTHON_URL = f"https://www.python.org/ftp/python/{PYTHON_VERSION}/{PYTHON_EMBED}"
PYTHON_RELEASE_API = ("https://www.python.org/api/v2/downloads/release/"
                      "?slug=python-" + PYTHON_VERSION.replace(".", ""))
PYTHON_FILES_API = ("https://www.python.org/api/v2/downloads/release_file/"
                    "?release={release}")

TORCH_INDEX = "https://download.pytorch.org/whl/cu128/{package}/"
TORCH_PINS = (("torch", "2.10.0+cu128"), ("torchvision", "0.25.0+cu128"))

# Every distribution of the verified venv except its own tooling shims.
PYPI_PINS = (
    ("certifi", "2026.7.22"), ("charset-normalizer", "3.4.9"),
    ("colorama", "0.4.6"), ("filelock", "3.29.0"), ("fsspec", "2026.4.0"),
    ("huggingface_hub", "0.36.2"), ("hydra-core", "1.3.4"), ("idna", "3.18"),
    ("imageio", "2.25.0"), ("Jinja2", "3.1.6"), ("MarkupSafe", "3.0.3"),
    ("mpmath", "1.3.0"), ("networkx", "3.6.1"), ("numpy", "2.4.4"),
    ("omegaconf", "2.3.1"), ("opencv-python-headless", "5.0.0.93"),
    ("packaging", "26.2"), ("pillow", "12.2.0"), ("PyYAML", "6.0.3"),
    ("requests", "2.34.2"), ("setuptools", "78.1.0"), ("sympy", "1.14.0"),
    ("tqdm", "4.70.0"), ("typing_extensions", "4.15.0"), ("urllib3", "2.7.0"),
)
# Published as a source archive only. Pure Python: the package directory is
# copied out of the archive, nothing is built.
SDIST_PINS = (
    ("antlr4-python3-runtime", "4.9.3",
     "antlr4-python3-runtime-4.9.3/src/antlr4/", "antlr4/"),
)

MATANYONE2_REPO = "pq-yang/MatAnyone2"
MATANYONE2_COMMIT = "0079197acd6d16a741f71558809c06c586c579e0"
MATANYONE2_PACKAGE = "matanyone2/"
MATANYONE2_LICENCE = "LICENSE.txt"
LICENCE_NAME = "S-Lab License 1.0 (non-commercial use only)"
GITHUB_TREE = "https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"
GITHUB_RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"

# (name, url, bytes, sha256, directory under the install's weights/)
#
# The last three are not "the model": they are the ImageNet backbones that
# torchvision's constructors fetch through torch.hub when MatAnyone 2 builds
# its ResNet encoders and when the seed segmenter builds its MobileNet -- every
# one of them overwritten a moment later by the checkpoint that is loaded on
# top. Left out, the first matte of a fresh install would stop to download
# 171 MB in the middle of a film, and would not start at all offline. The
# player points TORCH_HOME at weights/torch-cache, so that is where torch.hub
# looks and where they are put; the eight hex digits in each name are the
# first eight of its SHA-256, which is torch.hub's own check.
HUB = "torch-cache/hub/checkpoints/"
WEIGHTS = (
    ("matanyone2.pth",
     "https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth",
     141429115,
     "5e9821e4087231427376b437c85bb6e072b41e582314f06fd524f75bc4af5914", ""),
    ("lraspp_mobilenet_v3_large-d234d4ea.pth",
     "https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth",
     13097061,
     "d234d4eae9d55d5f76de18b77cf0dc62c66fe5c5482758209d00f950c92bb280", ""),
    ("resnet18-5c106cde.pth",
     "https://download.pytorch.org/models/resnet18-5c106cde.pth",
     46827520,
     "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8", HUB),
    ("resnet50-19c8e357.pth",
     "https://download.pytorch.org/models/resnet50-19c8e357.pth",
     102502400,
     "19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097", HUB),
    ("mobilenet_v3_large-8738ca79.pth",
     "https://download.pytorch.org/models/mobilenet_v3_large-8738ca79.pth",
     22139423,
     "8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04", HUB),
)

# The oldest GPU architecture the pinned PyTorch build carries kernels for
# (`torch.cuda.get_arch_list()` on the verified runtime: sm_70 .. sm_120).
# Below it the install would download 3.1 GiB and then fail its own check.
MIN_COMPUTE_CAPABILITY = 70

# What the assembled runtime weighs on disk, byte-compiled modules included:
# 5 127 063 739 bytes measured on an install made by matte_fetcher from this
# manifest, rounded up. The free-space check adds it to what is still to
# download, and the confirmation quotes it.
INSTALLED_BYTES = 5_200_000_000

SITE_PACKAGES = "python/Lib/site-packages/"


def _get(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _json(url):
    return json.loads(_get(url).decode("utf-8"))


def _content_length(url):
    request = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return int(response.headers["Content-Length"])


def _wheel_rank(filename):
    """Lower is better; None when the wheel cannot run on this interpreter."""
    if not filename.endswith(".whl"):
        return None
    python, abi, platform = filename[:-4].split("-")[-3:]
    if platform == PLATFORM:
        if python == PYTHON_TAG and abi == PYTHON_TAG:
            return 0
        match = re.fullmatch(r"cp3(\d+)", python)
        if abi == "abi3" and match and int(match.group(1)) <= int(PYTHON_TAG[3:]):
            return 1
        return None
    if platform == "any" and abi == "none" and "py3" in python.split("."):
        return 2
    return None


def pypi_wheel(name, version):
    data = _json(f"https://pypi.org/pypi/{name}/{version}/json")
    ranked = sorted(
        (rank, entry) for entry in data["urls"]
        for rank in [_wheel_rank(entry["filename"])] if rank is not None)
    if not ranked:
        raise SystemExit(f"{name}=={version}: no wheel for {PYTHON_TAG}/{PLATFORM}")
    entry = ranked[0][1]
    return {"kind": "wheel", "name": entry["filename"], "url": entry["url"],
            "bytes": int(entry["size"]), "sha256": entry["digests"]["sha256"]}


def pypi_sdist(name, version, members, dest):
    data = _json(f"https://pypi.org/pypi/{name}/{version}/json")
    entry = next(e for e in data["urls"] if e["packagetype"] == "sdist")
    return {"kind": "sdist", "name": entry["filename"], "url": entry["url"],
            "bytes": int(entry["size"]), "sha256": entry["digests"]["sha256"],
            "members": members, "dest": SITE_PACKAGES + dest}


def torch_wheel(package, version):
    index = TORCH_INDEX.format(package=package)
    page = _get(index).decode("utf-8")
    wanted = (f"{package}-{version}-{PYTHON_TAG}-{PYTHON_TAG}-{PLATFORM}.whl")
    for href in re.findall(r'href="([^"]+)"', page):
        url, _, fragment = urllib.parse.urljoin(index, href).partition("#")
        if urllib.parse.unquote(url.rsplit("/", 1)[-1]) != wanted:
            continue
        if not fragment.startswith("sha256="):
            raise SystemExit(f"{wanted}: the index publishes no sha256")
        return {"kind": "wheel", "name": wanted, "url": url,
                "bytes": _content_length(url), "sha256": fragment[7:]}
    raise SystemExit(f"{wanted}: not on {index}")


def python_embed():
    release = _json(PYTHON_RELEASE_API)[0]["resource_uri"].rstrip("/").rsplit("/", 1)[-1]
    entry = next(e for e in _json(PYTHON_FILES_API.format(release=release))
                 if e["url"] == PYTHON_URL)
    body = _get(PYTHON_URL)
    if len(body) != int(entry["filesize"]):
        raise SystemExit(f"{PYTHON_EMBED}: {len(body)} bytes, python.org says "
                         f"{entry['filesize']}")
    if hashlib.md5(body).hexdigest() != entry["md5_sum"]:
        raise SystemExit(f"{PYTHON_EMBED}: MD5 differs from python.org's")
    return {"kind": "python", "name": PYTHON_EMBED, "url": PYTHON_URL,
            "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
            "dest": "python/"}


def _git_blob_id(body):
    return hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest()


def matanyone2_sources():
    tree = _json(GITHUB_TREE.format(repo=MATANYONE2_REPO,
                                    commit=MATANYONE2_COMMIT))
    if tree.get("truncated"):
        raise SystemExit("the GitHub tree listing is truncated")
    out = []
    for item in tree["tree"]:
        path = item["path"]
        if item["type"] != "blob":
            continue
        if path == MATANYONE2_LICENCE:
            dest = "LICENSE-MATANYONE2.txt"
        elif path.startswith(MATANYONE2_PACKAGE):
            dest = SITE_PACKAGES + path
        else:
            continue
        url = GITHUB_RAW.format(repo=MATANYONE2_REPO, commit=MATANYONE2_COMMIT,
                                path=urllib.parse.quote(path))
        body = _get(url)
        if _git_blob_id(body) != item["sha"]:
            raise SystemExit(f"{path}: not the bytes of commit {MATANYONE2_COMMIT}")
        out.append({"kind": "source", "name": "matanyone2-src--" + path.replace("/", "--"),
                    "url": url, "bytes": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(), "dest": dest})
    if not any(a["dest"].endswith("matanyone2/__init__.py") for a in out):
        raise SystemExit("the matanyone2 package was not found in the tree")
    return out


def weights():
    out = []
    for name, url, size, sha256, directory in WEIGHTS:
        local = os.path.join(ROOT, "models_dev_nc", "matanyone2",
                             directory.replace("/", os.sep), name)
        if os.path.isfile(local):
            digest = hashlib.sha256()
            with open(local, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            if (os.path.getsize(local), digest.hexdigest()) != (size, sha256):
                raise SystemExit(f"{name}: the local copy is not the pinned file")
        if _content_length(url) != size:
            raise SystemExit(f"{name}: the server no longer serves {size} bytes")
        out.append({"kind": "weight", "name": name, "url": url, "bytes": size,
                    "sha256": sha256, "dest": "weights/" + directory + name})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default=DEST)
    args = parser.parse_args()

    artifacts = [python_embed()]
    artifacts += [torch_wheel(*pin) for pin in TORCH_PINS]
    artifacts += [pypi_wheel(*pin) for pin in PYPI_PINS]
    artifacts += [pypi_sdist(*pin) for pin in SDIST_PINS]
    artifacts += matanyone2_sources()
    artifacts += weights()

    names = [a["name"] for a in artifacts]
    if len(set(n.lower() for n in names)) != len(names):
        raise SystemExit("two artifacts share a file name")
    # The revision names this exact set: an install made from another one is
    # reported as such instead of being taken for this one.
    canonical = json.dumps(artifacts, sort_keys=True, separators=(",", ":"))
    manifest = {
        "schema": 1,
        "label": "Human matte — MatAnyone 2",
        "revision": hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16],
        "licence": {
            "name": LICENCE_NAME,
            "url": f"https://github.com/{MATANYONE2_REPO}/blob/"
                   f"{MATANYONE2_COMMIT}/{MATANYONE2_LICENCE}",
        },
        "python": {"version": PYTHON_VERSION, "tag": PYTHON_TAG,
                   "platform": PLATFORM},
        "gpu": {"min_compute_capability": MIN_COMPUTE_CAPABILITY},
        "bytes": sum(a["bytes"] for a in artifacts),
        "installed_bytes": INSTALLED_BYTES,
        "artifacts": artifacts,
    }
    with open(args.dest, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    kinds = {}
    for artifact in artifacts:
        count, size = kinds.get(artifact["kind"], (0, 0))
        kinds[artifact["kind"]] = (count + 1, size + artifact["bytes"])
    for kind, (count, size) in kinds.items():
        print(f"  {kind:7s} {count:3d} file(s) {size / 2**20:9.1f} MiB")
    print(f"{len(artifacts)} artifacts, {manifest['bytes'] / 2**30:.2f} GiB to "
          f"download, revision {manifest['revision']} -> {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
