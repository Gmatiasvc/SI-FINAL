"""
Motor meteorológico para la simulación operativa de SolarGuard AI.

Soporta dos modos:
- `local`: curva solar diurna determinista (100% offline para feria).
- `open-meteo`: consulta opcional en vivo para Trujillo (-8.1116, -79.0288) con
  timeout corto (2.5s) y fallback transparente a simulación local si no hay internet.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import requests

from src.core.logging_config import get_logger

logger = get_logger(__name__)

TRUJILLO_LAT = -8.1116
TRUJILLO_LON = -79.0288


def format_sim_hour(sim_hour: float) -> str:
    """Convierte hora decimal (ej. 12.5) a cadena `HH:MM`."""
    clamped = sim_hour % 24.0
    hh = int(clamped)
    mm = int(round((clamped - hh) * 60))
    if mm == 60:
        hh = (hh + 1) % 24
        mm = 0
    return f"{hh:02d}:{mm:02d}"


def compute_local_solar_weather(sim_hour: float, cloud_factor: float) -> Dict[str, Any]:
    """Calcula irradiancia normalizada [0, 1.1] y temperaturas acopladas de forma determinista."""
    cloud = max(0.15, min(1.0, float(cloud_factor)))
    daylight = max(0.0, math.exp(-(((sim_hour - 12.5) / 3.35) ** 2)))
    if sim_hour < 5.5 or sim_hour > 19.0:
        daylight = 0.0
    irradiance = round(min(1.15, daylight * cloud * 0.98), 3)
    ambient_temp = round(18.5 + daylight * 10.5, 1)
    module_temp = round(ambient_temp + irradiance * 24.5, 1)
    return {
        "sim_hour": round(float(sim_hour), 2),
        "sim_label": format_sim_hour(sim_hour),
        "irradiance": irradiance,
        "ambient_temp": ambient_temp,
        "module_temp": module_temp,
        "cloud_factor": round(cloud, 2),
        "weather_source": "Simulación local",
        "iso_timestamp": f"2020-06-15T{format_sim_hour(sim_hour)}:00",
    }


def get_weather_snapshot(
    sim_hour: float,
    cloud_factor: float,
    weather_mode: str = "local",
) -> Dict[str, Any]:
    """Obtiene clima simulado local o intenta Open-Meteo (Trujillo) con fallback seguro."""
    if weather_mode != "open-meteo":
        return compute_local_solar_weather(sim_hour, cloud_factor)

    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": TRUJILLO_LAT,
                "longitude": TRUJILLO_LON,
                "current": "temperature_2m,cloud_cover,shortwave_radiation",
                "timezone": "America/Lima",
            },
            timeout=2.5,
        )
        resp.raise_for_status()
        cur = resp.json().get("current") or {}
        sw_rad = float(cur.get("shortwave_radiation", 0.0))
        amb_t = float(cur.get("temperature_2m", 24.0))
        cloud_pct = float(cur.get("cloud_cover", 20.0))
        # Normalizar radiación W/m2 (referencia 1000 W/m2 -> 1.0) acotando al rango físico del modelo.
        irrad_norm = round(max(0.0, min(1.3, sw_rad / 1000.0)), 3)
        mod_t = round(amb_t + irrad_norm * 24.0, 1)
        return {
            "sim_hour": round(float(sim_hour), 2),
            "sim_label": format_sim_hour(sim_hour),
            "irradiance": irrad_norm,
            "ambient_temp": round(amb_t, 1),
            "module_temp": mod_t,
            "cloud_factor": round(max(0.15, 1.0 - cloud_pct / 100.0), 2),
            "weather_source": "Open-Meteo Trujillo (vivo)",
            "iso_timestamp": f"2020-06-15T{format_sim_hour(sim_hour)}:00",
        }
    except Exception as exc:
        logger.warning(f"[WEATHER] Fallback a simulación local por indisponibilidad Open-Meteo: {exc}")
        fallback = compute_local_solar_weather(sim_hour, cloud_factor)
        fallback["weather_source"] = "Simulación local (fallback offline)"
        return fallback
