"""Last 24 hours of rain from Open-Meteo, mapped to NBRO-style alert levels."""
import time

import httpx

URL = "https://api.open-meteo.com/v1/forecast"
CACHE_SECONDS = 600
_cache: dict[tuple, tuple] = {}


def rain_level(mm: float) -> int:
    if mm > 150:
        return 3
    if mm > 100:
        return 2
    if mm > 75:
        return 1
    return 0


def total_last_24h(hourly: dict, now: float) -> float:
    values = [v for t, v in zip(hourly["time"], hourly["precipitation"])
              if now - 24 * 3600 < t <= now and v is not None]
    if len(values) < 20:       # too many gaps to give a safe total
        raise ValueError("Not enough rainfall data")
    return round(sum(values), 1)


async def rain_24h(lat: float, lon: float) -> float | None:
    """Returns None if rainfall cannot be fetched."""
    key = (round(lat, 2), round(lon, 2))
    now = time.time()
    if key in _cache and now - _cache[key][0] < CACHE_SECONDS:
        return _cache[key][1]
    params = {"latitude": key[0], "longitude": key[1], "hourly": "precipitation",
              "past_days": 2, "forecast_days": 1, "timeformat": "unixtime"}
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            response = await client.get(URL, params=params)
        response.raise_for_status()
        total = total_last_24h(response.json()["hourly"], now)
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        return None
    _cache[key] = (now, total)
    return total
