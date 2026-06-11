from __future__ import annotations

import importlib.metadata as metadata
import os
import platform
import sys
from pathlib import Path


PACKAGES = ["openai", "numpy", "python-dotenv", "PyPDF2", "tiktoken", "ipykernel", "notebook"]


def package_version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def mask_key(value: str | None) -> str:
    if not value:
        return "missing"
    if len(value) <= 8:
        return "present, too short to display safely"
    return f"present ({value[:3]}...{value[-4:]})"


def main() -> int:
    print("Python executable:", sys.executable)
    print("Python version:   ", sys.version.split()[0])
    print("Platform:         ", platform.platform())
    print("Machine:          ", platform.machine())
    print("Project root:     ", Path.cwd())

    print("\nPackages:")
    for package in PACKAGES:
        print(f"  {package:14s} {package_version(package)}")

    print("\nAPI keys:")
    print("  OPENAI_API_KEY: ", mask_key(os.getenv("OPENAI_API_KEY")))
    print("  ANTHROPIC_API_KEY:", mask_key(os.getenv("ANTHROPIC_API_KEY")))
    print("\nNote: Anthropic is not required for this lab; this project uses OpenAI native APIs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
