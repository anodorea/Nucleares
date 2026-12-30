"""Compila l'app desktop standalone con PyInstaller e la impacchetta in uno zip."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_NAME = "NuclearesDCS"
DIST_DIR = ROOT / "dist"


def _add_data_arg(src: Path, dest: str = ".") -> str:
    sep = ";" if sys.platform == "win32" else ":"
    return f"{src}{sep}{dest}"


def _platform_tag() -> str:
    if sys.platform == "win32":
        os_name = "windows"
    elif sys.platform == "darwin":
        os_name = "macos"
    else:
        os_name = "linux"
    arch = platform.machine().lower() or "unknown"
    return f"{os_name}-{arch}"


def build() -> Path:
    data_files = [
        ROOT / "scada_ui.html",
        ROOT / "nucleares_nn.npz",
        ROOT / "nucleares_model.json",
    ]
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name",
        APP_NAME,
    ]
    if sys.platform == "win32":
        cmd.append("--windowed")

    for df in data_files:
        if df.exists():
            cmd.extend(["--add-data", _add_data_arg(df, ".")])
        elif df.name == "scada_ui.html":
            raise FileNotFoundError(f"File obbligatorio mancante: {df}")

    for mod in ("rich", "pygments", "markdown_it", "mdurl"):
        cmd.extend(["--exclude-module", mod])

    cmd.append(str(ROOT / "nucleares_scada.py"))

    print("Eseguo:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)

    exe_name = f"{APP_NAME}.exe" if sys.platform == "win32" else APP_NAME
    exe_path = DIST_DIR / exe_name
    if not exe_path.exists():
        raise FileNotFoundError(f"Eseguibile non trovato dopo la build: {exe_path}")

    zip_path = DIST_DIR / f"{APP_NAME}-{_platform_tag()}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo.from_file(exe_path, arcname=exe_name)
        info.compress_type = zipfile.ZIP_DEFLATED
        if os.name == "posix":
            info.external_attr = 0o100755 << 16
        zf.writestr(info, exe_path.read_bytes())

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Pacchetto creato: {zip_path} ({size_mb:.1f} MB)")
    return zip_path


if __name__ == "__main__":
    build()
