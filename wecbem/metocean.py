"""NOAA NDBC standard-meteorological buoy data -> sea-state occurrence table."""
import gzip
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = ("https://www.ndbc.noaa.gov/view_text_file.php?"
       "filename={station}h{year}.txt.gz&dir=data/historical/stdmet/")


def download(station: str, year: int, folder="data") -> Path:
    """Save one year of NDBC stdmet data as text (skips if already present)."""
    out = Path(folder) / f"{station}h{year}.txt"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL.format(station=station, year=year), timeout=60) as r:
            raw = r.read()
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass  # the view_text_file endpoint already returns plain text
        out.write_bytes(raw)
    return out


def read_stdmet(path) -> pd.DataFrame:
    """Parse an NDBC stdmet file; returns hourly-ish rows with hs [m] and tp [s]."""
    text = Path(path).read_text()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header = lines[0].lstrip("#").split()
    body = [ln for ln in lines[1:] if not ln.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(body)), sep=r"\s+", names=header)
    df = df.rename(columns={"WVHT": "hs", "DPD": "tp"})
    df = df[(df.hs < 90) & (df.tp < 90) & (df.hs > 0) & (df.tp > 0)]  # 99 = missing
    return df[["hs", "tp"]].reset_index(drop=True)


def occurrence(df, hs_edges, tp_edges) -> np.ndarray:
    """Fraction of time in each (Hs, Tp) bin; rows = Hs, columns = Tp."""
    counts, _, _ = np.histogram2d(df.hs, df.tp, bins=[hs_edges, tp_edges])
    return counts / counts.sum()
