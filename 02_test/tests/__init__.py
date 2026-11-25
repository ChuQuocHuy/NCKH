"""Camera AI regression tests. Fixtures and outputs stay on E:."""
from pathlib import Path
import sys

_TEST_DIR = Path(__file__).resolve().parents[1]
_WORKSPACE = _TEST_DIR.parent
for _p in (str(_WORKSPACE / '01_code'), str(_WORKSPACE / '03_user'), str(_TEST_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
