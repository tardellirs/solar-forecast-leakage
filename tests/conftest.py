import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

HAVE_DATA = all((ROOT / "data" / n).exists() for n in ("SN_m_tot_V2.0.txt", "SN_ms_tot_V2.0.txt", "SW-All.csv"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="input data missing: run python scripts/get_data.py")
