import requests
from src.config import LLM_BASE, GEN_MODEL, JUDGE_MODEL
NATIVE = LLM_BASE.replace("/v1", "") + "/api/v0/models"   # LM Studio 0.3.x REST

def loaded():
    try:
        return [m["id"] for m in requests.get(NATIVE, timeout=5).json()["data"]
                if m.get("state") == "loaded"]
    except Exception:
        return None                      # endpoint shape varies; degrade to a warning

def ensure(want, forbid):
    if not want:
        raise SystemExit("Model env var is not set in .env")
    forbid = [f for f in forbid if f]
    ls = loaded()
    if ls is None:
        print("WARN: cannot query residency; confirm manually with `lms ps`."); return
    bad = [m for m in ls if any(f in m for f in forbid)]
    if bad:
        raise SystemExit(f"Wrong phase: loaded={ls}. Run: lms unload --all && lms load <model>")
    if not any(want in m for m in ls):
        print(f"note: {want} not resident; LM Studio will JIT-load it (safe: nothing forbidden loaded).")

def ensure_generator(): ensure(GEN_MODEL, (JUDGE_MODEL,))
def ensure_judge():     ensure(JUDGE_MODEL, (GEN_MODEL,))