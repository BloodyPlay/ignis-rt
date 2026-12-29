"""Rebuild the fork's viewport shaders outside the source tree.

    python tools/build_shaders.py ../shader-build --sdk "D:/Vulkan SDK"

The Vulkan SDK's glslangValidator and spirv-val may also be on PATH.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


SOURCE = Path(__file__).resolve().parents[1] / "shaders"
SHADERS = ("raygen_blender.rgen", "surfel_resolve.comp", "tonemap.comp")
TARGET = "vulkan1.2"


def _tool(name, sdk):
    executable = shutil.which(name, path=str(sdk / "Bin") if sdk else None)
    if not executable:
        raise FileNotFoundError(f"Missing {name}. Set VULKAN_SDK or pass --sdk.")
    return executable


def _inputs():
    # Include the shared GLSL files so an edit can't silently reuse old SPIR-V.
    paths = [SOURCE / filename for filename in SHADERS]
    paths.extend((SOURCE / "include").glob("*.glsl"))
    return {path.relative_to(SOURCE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def build(output, sdk):
    output = output.resolve()
    if output.is_relative_to(SOURCE):
        raise ValueError("Choose an output directory outside shaders/")
    compiler = _tool("glslangValidator", sdk)
    validator = _tool("spirv-val", sdk)
    output.mkdir(parents=True, exist_ok=True)
    inputs = _inputs()
    binaries = {}
    with TemporaryDirectory(dir=output) as temp:
        for name in SHADERS:
            path = Path(temp) / (name + ".spv")
            # Match CMake's release flags. The older compile_shaders.bat adds -Os.
            subprocess.run([compiler, "--target-env", TARGET, "-V", "-I.", name, "-o", path],
                           cwd=SOURCE, check=True)
            # MaterialBuffer uses layout(scalar), including a 2204-byte array stride.
            subprocess.run([validator, "--target-env", TARGET, "--scalar-block-layout", path],
                           check=True)
            binaries[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            print(f"Validated {path.name}  {binaries[path.name]}")
        if inputs != _inputs():
            raise RuntimeError("Shader sources changed during compilation. Run the build again.")
        manifest = Path(temp) / "shaders.json"
        manifest.write_text(json.dumps({"inputs": inputs, "outputs": binaries},
                                       sort_keys=True, indent=2) + "\n", encoding="utf-8")
        for name in binaries:
            (Path(temp) / name).replace(output / name)
        manifest.replace(output / manifest.name)


def read_shaders(folder):
    """Only package the validated files from the current source revision."""
    manifest = json.loads((folder / "shaders.json").read_text(encoding="utf-8"))
    if manifest["inputs"] != _inputs():
        raise ValueError("Shader sources changed. Run tools/build_shaders.py again.")
    for name in SHADERS:
        filename = name + ".spv"
        data = (folder / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["outputs"][filename]:
            raise ValueError(f"{filename} changed after validation. Rebuild the shaders.")
        yield filename, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for validated SPIR-V files")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"),
                        help="Vulkan SDK root (default: VULKAN_SDK, then PATH)")
    args = parser.parse_args()
    build(args.output, args.sdk)
