"""Launch a clean copy of Blender with only the packaged Ignis extension."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def run(blender, package, backend):
    script = Path(__file__).resolve().with_name("benchmark_viewport.py")
    with TemporaryDirectory(prefix="ignis-benchmark-") as folder:
        root = Path(folder)
        env = os.environ.copy()
        # Blender reconciles extension wheels at startup. Never point a factory
        # session at the real extension tree or its shared site-packages.
        for key in ("RESOURCES", "CONFIG", "EXTENSIONS", "SCRIPTS", "DATAFILES"):
            directory = root / key.lower()
            directory.mkdir()
            env[f"BLENDER_USER_{key}"] = str(directory)
        env.update(TEMP=folder, TMP=folder)
        with ZipFile(package) as archive:
            if "ignis_rt/blender_manifest.toml" not in archive.namelist():
                raise ValueError("Expected the ZIP produced by tools/package_addon.py")
            archive.extractall(root / "extensions" / "user_default")
        command = [
            blender, "--factory-startup", "--offline-mode",
            "--addons", "bl_ext.user_default.ignis_rt",
            "--gpu-backend", backend, "-p", "0", "0", "1550", "930",
            "--python-exit-code", "17", "--python", str(script),
        ]
        subprocess.run(command, env=env, cwd=folder, check=True, timeout=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--blender", default="blender", help="Path to blender.exe or command on PATH")
    parser.add_argument("--backend", choices=("vulkan", "opengl"), default="vulkan")
    args = parser.parse_args()
    run(args.blender, args.package, args.backend)
