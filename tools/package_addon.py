"""Package a local release DLL and validated viewport shaders with 0.2.1 assets.

Run with Python 3.11+:
    python tools/package_addon.py ../original.zip ../build/ignis_rt.dll ../ignis_rt_addon.zip --shaders ../shader-build

The input is ignis_rt_0.2.1.zip from github.com/kalexis1994/ignis-rt/releases/tag/0.2.1.
"""

import argparse
import hashlib
import re
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / "blender" / "ignis_rt"
RELEASE_SHA256 = "c4063aab89d720fba67f94c6fc40bf28d808c135b8f430ef21c7fb2a34dbac99"


def build(original: Path, dll: Path, output: Path, shaders: Path) -> None:
    if output.suffix.lower() != ".zip" or output.resolve() == original.resolve():
        raise ValueError("Choose a separate output .zip file")

    native_name = "ignis_rt/lib/ignis_rt.dll"
    native = dll.read_bytes()
    if not native.startswith(b"MZ"):
        raise ValueError("Expected the locally built Windows ignis_rt.dll")
    sources = {"ignis_rt/LICENSE": (ROOT / "LICENSE").read_bytes(), native_name: native}
    if __package__:
        from .build_shaders import read_shaders
    else:
        from build_shaders import read_shaders
    for name, shader in read_shaders(shaders):
        sources["ignis_rt/shaders/" + name] = shader
    manifest = (ADDON / "blender_manifest.toml").read_bytes()
    metadata = tomllib.loads(manifest.decode("utf-8"))
    if metadata["id"] != "ignis_rt" or metadata["type"] != "add-on":
        raise ValueError("Expected the ignis_rt Blender extension manifest")
    sources["ignis_rt/blender_manifest.toml"] = manifest
    for path in ADDON.glob("*.py"):
        data = path.read_bytes()
        compile(data, path.name, "exec")
        sources["ignis_rt/" + path.name] = data

    with original.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != RELEASE_SHA256:
            raise ValueError("SHA-256 mismatch: expected the official ignis_rt_0.2.1.zip")
        stream.seek(0)
        with ZipFile(stream) as release:
            names = {entry.filename for entry in release.infolist() if not entry.is_dir()}
            missing = {name for name in names if name.endswith(".py")} - sources.keys()
            if missing:
                raise ValueError(f"Missing add-on modules: {sorted(missing)}")
            if native == release.read(native_name):
                raise ValueError("Rebuild ignis_rt.dll from this fork before packaging")
            # Catch obvious ABI mismatches without loading or running native code.
            required = set(re.findall(rb"\b_lib\.(ignis_\w+)", sources["ignis_rt/dll_wrapper.py"]))
            absent = sorted(symbol for symbol in required if symbol + b"\0" not in native)
            if absent:
                raise ValueError(f"Missing native symbol names in {dll}: {absent}")

            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as temp:
                candidate = Path(temp) / "addon.zip"
                files = sorted(names | sources.keys())
                digests = {}
                with ZipFile(candidate, "w") as archive:
                    for name in files:
                        data = sources[name] if name in sources else release.read(name)
                        digests[name] = hashlib.sha256(data).digest()
                        # Fixed timestamps and member order make rebuilds reproducible.
                        archive.writestr(ZipInfo(name), data, ZIP_DEFLATED, compresslevel=5)

                with ZipFile(candidate) as archive:
                    if archive.namelist() != files:
                        raise ValueError("Archive member list mismatch")
                    for name in files:
                        if hashlib.sha256(archive.read(name)).digest() != digests[name]:
                            raise ValueError(f"Archive verification failed: {name}")
                candidate.replace(output)

    print(f"Verified {len(files)} files for {metadata['name']} {metadata['version']}: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Local copy of the upstream 0.2.1 ZIP")
    parser.add_argument("dll", type=Path, help="Locally built x64 Release ignis_rt.dll")
    parser.add_argument("output", type=Path, help="Target Blender extension ZIP")
    parser.add_argument("--shaders", type=Path, required=True, help="Output directory from tools/build_shaders.py")
    args = parser.parse_args()
    build(args.original, args.dll, args.output, args.shaders)
