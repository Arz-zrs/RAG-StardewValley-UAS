import os
from pathlib import Path
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / ".env", override=False)

_hf = os.getenv("HF_HOME")
if _hf and Path(_hf).anchor and not Path(Path(_hf).anchor).exists():
    os.environ["HF_HOME"] = str(_ROOT / ".hf-cache")