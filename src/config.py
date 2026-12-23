"""Shared paths, constants and small helpers. Every script imports from here."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, EXT = ROOT/"data/raw", ROOT/"data/processed", ROOT/"data/external"
DB = ROOT/"database/msme_intelligence.db"
MODELS, EXPT, DASH = ROOT/"models", ROOT/"experiments", ROOT/"dashboards"
TAB, REP, FIG, DOCS = DASH/"tableau_data", ROOT/"reports", ROOT/"reports/figures", ROOT/"documentation"
RESULTS = REP/"results"
for p in (PROC, EXT, DB.parent, MODELS, EXPT, TAB, FIG, DOCS, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42                       # used only for splits / subsampling / model initialisation
RETRIEVED = "2026-12-22 (UTC)"  # date all raw files were downloaded

NAICS = {"11":"Agriculture","21":"Mining, oil & gas","22":"Utilities","23":"Construction","31":"Manufacturing",
 "32":"Manufacturing","33":"Manufacturing","42":"Wholesale trade","44":"Retail trade","45":"Retail trade",
 "48":"Transport & warehousing","49":"Transport & warehousing","51":"Information","52":"Finance & insurance",
 "53":"Real estate & rental","54":"Professional services","55":"Management of companies",
 "56":"Admin & waste services","61":"Educational services","62":"Health & social care",
 "71":"Arts & recreation","72":"Accommodation & food","81":"Other services","92":"Public administration"}
SIC_DIV = {"A":"Agriculture","B":"Mining","C":"Construction","D":"Manufacturing","E":"Transport & utilities",
 "F":"Wholesale trade","G":"Retail trade","H":"Finance & real estate","I":"Services","J":"Public administration"}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float(o)
    return o

def save_json(obj, name, folder=RESULTS):
    p = Path(folder)/name
    p.write_text(json.dumps(_clean(obj), indent=1, ensure_ascii=False), encoding="utf-8")
    return p

def load_json(name, folder=RESULTS):
    return json.loads((Path(folder)/name).read_text(encoding="utf-8"))

def ratio(num, den, positive_den=True):
    """num/den, returned as missing (never imputed) when the denominator is zero or, by default, negative."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = (den > 0) if positive_den else (den != 0)
    out = np.full(num.shape, np.nan)
    out[ok] = num[ok]/den[ok]
    return out

def winsor(s, lo=.01, hi=.99):
    a, b = np.nanquantile(s, [lo, hi])
    return np.clip(s, a, b)
