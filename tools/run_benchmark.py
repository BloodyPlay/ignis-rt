"""Launch a clean copy of Blender with only the packaged Ignis extension."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def run(blender, package, backend, gi=False, output=None):
    script = Path(__file__).resolve().with_name("probe_gi.py" if gi else "benchmark_viewport.py")
    if output is not None and (not gi or output.exists()):
        raise ValueError("Choose a new results directory and pass --gi")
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
        if gi:
            env.update(GI_WORK_DIR=folder, GI_SOURCE=package.name, GI_OPTIONS="{}")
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
        if gi:
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            print(json.dumps(summary, indent=2))
            if output is not None:
                output.mkdir(parents=True)
                for path in [root / "summary.json", root / "probe.csv", *root.glob("*.png")]:
                    shutil.copyfile(path, output / path.name)
            if not summary["indirect_verified"] or not summary["surface_gi"]:
                raise RuntimeError("Failed the shadow color test or Surface GI was unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--blender", default="blender", help="Path to blender.exe or command on PATH")
    parser.add_argument("--backend", choices=("vulkan", "opengl"), default="vulkan")
    parser.add_argument("--gi", action="store_true", help="Measure the response to a moving light")
    parser.add_argument("--output", type=Path, help="New directory for --gi captures and measurements")
    args = parser.parse_args()
    run(args.blender, args.package, args.backend, args.gi, args.output)
