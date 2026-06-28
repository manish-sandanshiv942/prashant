"""
src/pvgis.py
============
Independent PV-output estimate from **PVGIS** — the European Commission Joint
Research Centre's *Photovoltaic Geographical Information System*.

PVGIS takes a latitude/longitude and a PV-system specification and returns the
expected annual & monthly energy yield, computed from its OWN validated
satellite radiation databases (PVGIS-SARAH2 / ERA5) — completely independently
of this project's Open-Meteo / NASA POWER inputs.

We use it as a *third-party cross-check* of the project's own physics-based
yield.  Because it is coordinate-driven (exactly like NASA POWER and Open-Meteo)
it fits the project's live design, and it gives a citable, independent number to
validate the yield estimate in a dissertation / paper.

Free, no API key.  Endpoint: https://re.jrc.ec.europa.eu/api/v5_2/PVcalc
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

import pandas as pd

import config

PVGIS_PVCALC_URL = "https://re.jrc.ec.europa.eu/api/v5_2/PVcalc"
_TIMEOUT = 60
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _get_json(url: str, params: dict) -> dict:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(
        f"{url}?{query}", headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def pvgis_yield(latitude: float, longitude: float,
                peakpower_kwp: float | None = None, loss: float = 14.0,
                tilt: float | None = None, aspect: float = 0.0,
                pvtech: str = "crystSi", mounting: str = "building") -> dict:
    """
    Query PVGIS PVcalc for a fixed PV system at this coordinate and return an
    independent yield estimate.

    aspect: PVGIS azimuth convention — 0 = south (correct for India / Northern
            Hemisphere), -90 = east, +90 = west.

    Returns a dict with annual energy, specific yield (kWh/kWp), in-plane
    irradiation, a 12-row monthly-energy DataFrame, the radiation database used,
    and a source label.  Raises on network/parse failure (callers handle it).
    """
    if peakpower_kwp is None:
        peakpower_kwp = config.PV_AREA_M2 * config.PV_EFFICIENCY      # DC nameplate
    if tilt is None:
        tilt = config.PV_TILT_DEG

    params = {
        "lat": round(float(latitude), 4),
        "lon": round(float(longitude), 4),
        "peakpower": round(float(peakpower_kwp), 3),
        "loss": float(loss),
        "angle": float(tilt),
        "aspect": float(aspect),
        "pvtechchoice": pvtech,
        "mountingplace": mounting,
        "pvcalculation": 1,
        "outputformat": "json",
        "browser": 0,
    }
    data = _get_json(PVGIS_PVCALC_URL, params)
    outputs = data["outputs"]
    totals = outputs["totals"]["fixed"]

    annual_kwh = float(totals["E_y"])
    in_plane = float(totals.get("H(i)_y", float("nan")))

    monthly = pd.DataFrame(
        [{"month": int(m["month"]),
          "Month": MONTHS[int(m["month"]) - 1],
          "Energy_kWh": float(m["E_m"])}
         for m in outputs["monthly"]["fixed"]])

    rad_db = (data.get("inputs", {}).get("meteo_data", {})
              .get("radiation_db", "PVGIS"))

    return {
        "peakpower_kwp": float(peakpower_kwp),
        "annual_energy_kwh": annual_kwh,
        "specific_yield": annual_kwh / peakpower_kwp if peakpower_kwp else float("nan"),
        "in_plane_irradiation_kwh_m2": in_plane,
        "loss_pct": float(loss),
        "tilt_deg": float(tilt),
        "aspect_deg": float(aspect),
        "monthly": monthly,
        "radiation_db": rad_db,
        "source": "PVGIS v5.2 (EU Joint Research Centre)",
    }
