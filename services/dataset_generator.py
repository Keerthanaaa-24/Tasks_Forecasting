"""Synthetic demonstration dataset generator for all 10 Smart City modules.

IMPORTANT: These datasets are SYNTHETIC demonstration data generated with
realistic seasonal, weather, and temporal relationships so that the Random
Forest models learn genuine patterns. They are NOT real city telemetry.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from config import DATASETS_DIR, DAY_NAMES, DAY_TYPES, TIME_PERIODS, WEATHER_OPTIONS, ZONES


def _season_temp(dates: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    doy = dates.dayofyear.values
    # Smooth annual temperature cycle between ~14C and ~36C
    return 25.0 + 9.5 * np.sin(2 * np.pi * (doy - 80) / 365.0) + rng.normal(0, 2.0, len(dates))


def generate_all_datasets(force: bool = False) -> dict:
    """Generate all 10 synthetic CSV datasets if missing (or when force=True)."""
    rng = np.random.default_rng(42)
    n_days = 450
    dates = pd.date_range(end="2026-12-20", periods=n_days, freq="D")
    created = {}

    generators = {
        "traffic_volume.csv": lambda: _gen_traffic(dates, rng),
        "water_consumption.csv": lambda: _gen_water(dates, rng),
        "electricity_demand.csv": lambda: _gen_electricity(dates, rng),
        "air_quality.csv": lambda: _gen_air_quality(dates, rng),
        "rainfall.csv": lambda: _gen_rainfall(dates, rng),
        "waste_generation.csv": lambda: _gen_waste(dates, rng),
        "urban_flood.csv": lambda: _gen_flood(dates, rng),
        "traffic_congestion.csv": lambda: _gen_congestion(dates, rng),
        "multi_zone_electricity.csv": lambda: _gen_multi_zone(dates, rng),
        "urban_air_pollution.csv": lambda: _gen_pollution(dates, rng),
    }

    for filename, fn in generators.items():
        path = Path(DATASETS_DIR) / filename
        if force or not path.exists():
            df = fn()
            df.to_csv(path, index=False)
            created[filename] = len(df)
    return created


def _gen_traffic(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    temps = np.round(_season_temp(dates, rng), 1)
    weathers = rng.choice(WEATHER_OPTIONS, size=n, p=[0.46, 0.25, 0.17, 0.05, 0.07])
    weather_factor = {"Clear": 1.0, "Cloudy": 0.96, "Rain": 0.84, "Storm": 0.68, "Fog": 0.80}
    days = [DAY_NAMES[d.weekday()] for d in dates]
    is_weekend = dates.weekday >= 5
    volumes = np.zeros(n)
    prev = 4200.0
    for i in range(n):
        base = 3400 if is_weekend[i] else 4850
        seasonal = 280 * np.cos(2 * np.pi * dates[i].dayofyear / 365.0)
        wf = weather_factor[weathers[i]]
        temp_adj = -12 * abs(temps[i] - 24)
        val = 0.55 * (base + seasonal + temp_adj) * wf + 0.45 * prev + rng.normal(0, 145)
        volumes[i] = max(1200, round(val))
        prev = volumes[i]

    prev_series = np.roll(volumes, 1)
    prev_series[0] = 4200
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "day": days,
        "weather": weathers,
        "temperature": temps,
        "previous_volume": prev_series.astype(int),
        "traffic_volume": volumes.astype(int),
    })


def _gen_water(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    temps = np.round(_season_temp(dates, rng), 1)
    pop = np.round(np.linspace(1_150_000, 1_245_000, n) + rng.normal(0, 1800, n)).astype(int)
    consumption = np.zeros(n)
    prev = 185.0
    for i in range(n):
        per_capita = 0.000148 + 0.0000024 * max(0, temps[i] - 18)
        base = pop[i] * per_capita
        val = 0.65 * base + 0.35 * prev + rng.normal(0, 3.2)
        consumption[i] = round(max(110.0, val), 2)
        prev = consumption[i]
    prev_series = np.roll(consumption, 1)
    prev_series[0] = 185.0
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "temperature": temps,
        "population": pop,
        "previous_consumption": np.round(prev_series, 2),
        "water_consumption": consumption,
    })


def _gen_electricity(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    temps = np.round(_season_temp(dates, rng), 1)
    day_types = []
    for i, d in enumerate(dates):
        if i % 37 == 0:
            day_types.append("Holiday")
        elif d.weekday() >= 5:
            day_types.append("Weekend")
        else:
            day_types.append("Weekday")
    type_mult = {"Weekday": 1.0, "Weekend": 0.87, "Holiday": 0.80}
    demand = np.zeros(n)
    prev = 820.0
    for i in range(n):
        hvac = 14.5 * max(0, temps[i] - 23) + 8.0 * max(0, 18 - temps[i])
        base = (760 + hvac) * type_mult[day_types[i]]
        val = 0.68 * base + 0.32 * prev + rng.normal(0, 18)
        demand[i] = round(max(450.0, val), 2)
        prev = demand[i]
    prev_series = np.roll(demand, 1)
    prev_series[0] = 820.0
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "temperature": temps,
        "previous_demand": np.round(prev_series, 2),
        "day_type": day_types,
        "electricity_demand": demand,
    })


def _gen_air_quality(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    temps = np.round(_season_temp(dates, rng), 1)
    humidity = np.round(np.clip(58 + 20 * np.sin(2 * np.pi * (dates.dayofyear - 160) / 365.0) + rng.normal(0, 9, n), 20, 98), 1)
    pm25 = np.round(np.clip(48 + 32 * np.cos(2 * np.pi * dates.dayofyear / 365.0) + rng.normal(0, 18, n), 8, 220), 1)
    pm10 = np.round(np.clip(pm25 * rng.uniform(1.45, 2.05, n) + rng.normal(0, 12, n), 18, 360), 1)
    aqi = np.zeros(n)
    prev = 95.0
    for i in range(n):
        raw = 1.18 * pm25[i] + 0.32 * pm10[i] + 0.25 * max(0, humidity[i] - 55) - 0.55 * (temps[i] - 22)
        val = 0.72 * raw + 0.28 * prev + rng.normal(0, 6.5)
        aqi[i] = round(np.clip(val, 15, 420), 1)
        prev = aqi[i]
    prev_series = np.roll(aqi, 1)
    prev_series[0] = 95.0
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "pm25": pm25,
        "pm10": pm10,
        "temperature": temps,
        "humidity": humidity,
        "previous_aqi": np.round(prev_series, 1),
        "aqi": aqi,
    })


def _gen_rainfall(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    temps = np.round(_season_temp(dates, rng), 1)
    monsoon = np.maximum(0, np.sin(2 * np.pi * (dates.dayofyear - 140) / 365.0))
    humidity = np.round(np.clip(45 + 42 * monsoon + rng.normal(0, 8, n), 22, 99), 1)
    rainfall = np.zeros(n)
    prev = 2.0
    for i in range(n):
        wet_prob = np.clip((humidity[i] - 48) / 55.0, 0.05, 0.88)
        if rng.random() < wet_prob:
            base = 0.42 * max(0, humidity[i] - 52) + 0.30 * prev + 16 * monsoon[i]
            rainfall[i] = round(max(0.0, base + rng.normal(0, 5.5)), 2)
        else:
            rainfall[i] = round(max(0.0, rng.normal(0.4, 0.8)), 2)
        prev = rainfall[i]
    prev_series = np.roll(rainfall, 1)
    prev_series[0] = 2.0
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "humidity": humidity,
        "temperature": temps,
        "previous_rainfall": np.round(prev_series, 2),
        "rainfall": rainfall,
    })


def _gen_waste(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    pop = np.round(np.linspace(1_150_000, 1_245_000, n) + rng.normal(0, 1600, n)).astype(int)
    day_types = []
    for i, d in enumerate(dates):
        if i % 37 == 0:
            day_types.append("Holiday")
        elif d.weekday() >= 5:
            day_types.append("Weekend")
        else:
            day_types.append("Weekday")
    type_mult = {"Weekday": 1.0, "Weekend": 1.14, "Holiday": 1.24}
    waste = np.zeros(n)
    prev = 740.0
    for i in range(n):
        base = pop[i] * 0.00062 * type_mult[day_types[i]]
        val = 0.66 * base + 0.34 * prev + rng.normal(0, 16)
        waste[i] = round(max(450.0, val), 2)
        prev = waste[i]
    prev_series = np.roll(waste, 1)
    prev_series[0] = 740.0
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "population": pop,
        "day_type": day_types,
        "previous_waste": np.round(prev_series, 2),
        "waste_generation": waste,
    })


def _gen_flood(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    rainfall = np.round(np.clip(rng.gamma(shape=1.6, scale=18.0, size=n), 0, 185), 1)
    prev_rain = np.roll(rainfall, 1)
    prev_rain[0] = 8.0
    humidity = np.round(np.clip(48 + 0.32 * rainfall + rng.normal(0, 8, n), 30, 99), 1)
    drainage = np.round(np.clip(rng.uniform(35, 100, size=n), 30, 100), 1)
    water_level = np.round(np.clip(0.8 + 0.025 * rainfall + 0.012 * prev_rain - 0.016 * drainage + rng.normal(0, 0.35, n), 0.2, 6.5), 2)

    risk_score = (
        0.42 * rainfall
        + 0.22 * prev_rain
        + 10.5 * water_level
        + 0.18 * humidity
        - 0.45 * drainage
        + rng.normal(0, 3.0, n)
    )
    risk = []
    for s in risk_score:
        if s >= 34:
            risk.append("High")
        elif s >= 14:
            risk.append("Medium")
        else:
            risk.append("Low")
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "rainfall": rainfall,
        "humidity": humidity,
        "drainage_capacity": drainage,
        "water_level": water_level,
        "previous_rainfall": np.round(prev_rain, 1),
        "flood_risk": risk,
    })


def _gen_congestion(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    time_periods = rng.choice(TIME_PERIODS, size=n, p=[0.30, 0.24, 0.32, 0.14])
    weathers = rng.choice(WEATHER_OPTIONS, size=n, p=[0.48, 0.24, 0.16, 0.05, 0.07])
    period_mult = {"Morning Peak": 1.18, "Midday": 0.90, "Evening Peak": 1.24, "Night": 0.62}
    weather_add = {"Clear": 0, "Cloudy": 3, "Rain": 12, "Storm": 20, "Fog": 14}
    road_cap = rng.integers(2500, 6500, size=n)
    vehicle_count = np.round(road_cap * rng.uniform(0.32, 1.38, size=n)).astype(int)
    congestion_idx = []
    for i in range(n):
        ratio = vehicle_count[i] / max(road_cap[i], 1)
        idx = ratio * 58 * period_mult[time_periods[i]] + weather_add[weathers[i]] + rng.normal(0, 3.2)
        congestion_idx.append(round(float(np.clip(idx, 5, 100)), 1))
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "vehicle_count": vehicle_count,
        "road_capacity": road_cap,
        "time_period": time_periods,
        "weather": weathers,
        "congestion_index": congestion_idx,
    })


def _gen_multi_zone(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    zone_base = {
        "North": 165.0,
        "South": 190.0,
        "East": 145.0,
        "West": 175.0,
        "Central": 240.0,
    }
    type_mult = {"Weekday": 1.0, "Weekend": 0.86, "Holiday": 0.78}
    temps = np.round(_season_temp(dates, rng), 1)

    for z in ZONES:
        prev = zone_base[z]
        for i, d in enumerate(dates):
            if i % 37 == 0:
                dt = "Holiday"
            elif d.weekday() >= 5:
                dt = "Weekend"
            else:
                dt = "Weekday"
            hvac = 3.2 * max(0, temps[i] - 23) + 1.8 * max(0, 18 - temps[i])
            base = (zone_base[z] + hvac) * type_mult[dt]
            val = round(max(80.0, 0.65 * base + 0.35 * prev + rng.normal(0, 5.5)), 2)
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "zone": z,
                "temperature": float(temps[i]),
                "day_type": dt,
                "previous_demand": round(prev, 2),
                "zone_demand": val,
            })
            prev = val
    df = pd.DataFrame(rows)
    return df.sort_values(["date", "zone"]).reset_index(drop=True)


def _gen_pollution(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    pm25 = np.round(np.clip(52 + 28 * np.cos(2 * np.pi * dates.dayofyear / 365.0) + rng.normal(0, 18, n), 10, 220), 1)
    pm10 = np.round(np.clip(pm25 * rng.uniform(1.4, 2.0, n) + rng.normal(0, 10, n), 20, 350), 1)
    vehicle_density = np.round(np.clip(rng.normal(62, 18, n), 15, 100), 1)
    industrial_activity = np.round(np.clip(rng.normal(55, 20, n), 10, 100), 1)
    weathers = rng.choice(WEATHER_OPTIONS, size=n, p=[0.46, 0.25, 0.16, 0.05, 0.08])
    weather_adj = {"Clear": 0, "Cloudy": 4, "Rain": -14, "Storm": -18, "Fog": 16}

    idx = []
    for i in range(n):
        val = (
            0.34 * pm25[i]
            + 0.11 * pm10[i]
            + 0.26 * vehicle_density[i]
            + 0.24 * industrial_activity[i]
            + weather_adj[weathers[i]]
            + rng.normal(0, 2.8)
        )
        idx.append(round(float(np.clip(val, 8, 200)), 1))
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "pm25": pm25,
        "pm10": pm10,
        "vehicle_density": vehicle_density,
        "industrial_activity": industrial_activity,
        "weather": weathers,
        "pollution_index": idx,
    })

