# src/radtran/paths.py
from pathlib import Path

# Project root = two levels up from this file (src/radtran/paths.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# libRadtran install
LIBRADTRAN  = Path.home() / "libRadtran-2.0.6"
LIBRADTRAN_DATA_FILES  = LIBRADTRAN / "data"
UVSPEC      = LIBRADTRAN / "bin" / "uvspec"