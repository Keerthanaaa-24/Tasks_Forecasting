"""ETL script: clean authentic raw datasets and build processed CSVs + metadata.

Every record written by this script comes strictly from real downloaded
historical sources in `datasets/raw/`. No synthetic rows or fabricated labels
are ever created.
"""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "datasets" / "raw"
PROC_DIR = BASE_DIR / "datasets" / "processed"
META_DIR = BASE_DIR / "datasets" / "metadata"
OUT_DIR = BASE_DIR / "datasets"

for d in (PROC_DIR, META_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _save(df: pd.DataFrame, filename: str) -> tuple[str, str, int]:
    df.to_csv(PROC_DIR / filename, index=False)
    df.to_csv(OUT_DIR / filename, index=False)
    if "date" in df.columns:
        start_d = str(df["date"].iloc[0])
        end_d = str(df["date"].iloc[-1])
    else:
        start_d = ""
        end_d = ""
    return start_d, end_d, int(len(df))


def _map_weather(val: str) -> str:
    s = str(val).strip().lower()
    if "thunder" in s or "squall" in s:
        return "Storm"
    if "rain" in s or "drizzle" in s:
        return "Rain"
    if "fog" in s or "mist" in s or "haze" in s or "smoke" in s:
        return "Fog"
    if "cloud" in s or "snow" in s:
        return "Cloudy"
    return "Clear"


def _time_period(hour: int) -> str:
    if 6 <= hour <= 10:
        return "Morning Peak"
    if 11 <= hour <= 15:
        return "Midday"
    if 16 <= hour <= 20:
        return "Evening Peak"
    return "Night"


def _day_type(dt: pd.Timestamp) -> str:
    return "Weekend" if dt.weekday() >= 5 else "Weekday"


def process_all() -> list[dict]:
    sources: list[dict] = []

    # ------------------------------------------------------------------
    # 1. TRAFFIC VOLUME — UCI / MnDOT Metro Interstate Traffic Volume
    # ------------------------------------------------------------------
    t_raw = pd.read_csv(RAW_DIR / "Metro_Interstate_Traffic_Volume.csv.gz")
    t_raw["date_time"] = pd.to_datetime(t_raw["date_time"], errors="coerce")
    t_raw = t_raw.dropna(subset=["date_time", "traffic_volume"]).drop_duplicates(subset=["date_time"]).sort_values("date_time")
    # Convert Kelvin to Celsius; keep valid temperatures only
    t_raw["temperature"] = np.where(t_raw["temp"] > 100, np.round(t_raw["temp"] - 273.15, 1), np.nan)
    t_raw = t_raw.dropna(subset=["temperature"])
    # Take the most recent 3,500 continuous real hourly observations
    t_sub = t_raw.tail(3500).copy().reset_index(drop=True)
    t_df = pd.DataFrame({
        "date": t_sub["date_time"].dt.strftime("%Y-%m-%d"),
        "time": t_sub["date_time"].dt.strftime("%H:%M"),
        "day": t_sub["date_time"].dt.day_name(),
        "weather": t_sub["weather_main"].apply(_map_weather),
        "temperature": t_sub["temperature"],
        "previous_volume": t_sub["traffic_volume"].shift(1),
        "traffic_volume": t_sub["traffic_volume"].astype(int),
    }).dropna(subset=["previous_volume"]).reset_index(drop=True)
    t_df["previous_volume"] = t_df["previous_volume"].astype(int)
    s, e, n = _save(t_df, "traffic_volume.csv")
    sources.append({
        "Module": "traffic",
        "Dataset_Name": "Metro Interstate Traffic Volume (I-94 Westbound)",
        "Publisher": "Minnesota Department of Transportation (MnDOT) via UCI ML Repository",
        "Source_URL": "https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume",
        "Location": "Minneapolis–Saint Paul, Minnesota, USA",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "CC BY 4.0",
        "Data_Status": "REAL_HISTORICAL",
        "Notes": "Most recent 3,499 hourly observations; temperature converted from Kelvin to Celsius.",
    })

    # ------------------------------------------------------------------
    # 2. WATER CONSUMPTION — NYC DEP Water Consumption (annual historical)
    # ------------------------------------------------------------------
    w_raw = pd.read_csv(RAW_DIR / "nyc_water_annual_raw.csv")
    w_raw = w_raw.dropna(subset=["year", "new_york_city_population", "nyc_consumption_million_gallons_per_day"])
    w_raw["year"] = pd.to_numeric(w_raw["year"], errors="coerce")
    w_raw = w_raw.dropna(subset=["year"]).drop_duplicates(subset=["year"]).sort_values("year").reset_index(drop=True)
    # Convert Million US Gallons/Day (MGD) to Million Litres/Day (MLD): 1 MGD = 3.78541 MLD
    mld = (w_raw["nyc_consumption_million_gallons_per_day"].astype(float) * 3.78541).round(2)
    w_df = pd.DataFrame({
        "date": w_raw["year"].astype(int).astype(str) + "-01-01",
        "year": w_raw["year"].astype(int),
        "population": w_raw["new_york_city_population"].astype(int),
        "previous_consumption": mld.shift(1),
        "water_consumption": mld,
        "per_capita_gal": w_raw["per_capita_gallons_per_person_per_day"].astype(float).round(2),
    }).dropna(subset=["previous_consumption"]).reset_index(drop=True)
    s, e, n = _save(w_df, "water_consumption.csv")
    sources.append({
        "Module": "water",
        "Dataset_Name": "Water Consumption in the City of New York",
        "Publisher": "NYC Department of Environmental Protection (DEP) / NYC Open Data",
        "Source_URL": "https://data.cityofnewyork.us/Environment/Water-Consumption-in-the-City-of-New-York/ia2d-e54m",
        "Location": "New York City, USA",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "NYC Open Data Terms of Use (Public)",
        "Data_Status": "REAL_HISTORICAL_LIMITED",
        "Notes": "Genuine municipal water consumption converted from MGD to MLD (1 MGD = 3.78541 MLD). Annual granularity limits sample count to 45 records.",
    })

    # ------------------------------------------------------------------
    # 5. RAINFALL — NASA POWER / MERRA-2 Daily Meteorology (New Delhi)
    # ------------------------------------------------------------------
    r_lines = (RAW_DIR / "nasa_power_delhi_rainfall_raw.csv").read_text(encoding="utf-8").splitlines()
    end_idx = next(i for i, l in enumerate(r_lines) if "-END HEADER-" in l)
    r_raw = pd.read_csv(RAW_DIR / "nasa_power_delhi_rainfall_raw.csv", skiprows=end_idx + 1)
    # Replace NASA missing sentinel (-999) with NaN and drop incomplete rows
    for col in ["T2M", "RH2M", "PRECTOTCORR"]:
        r_raw[col] = pd.to_numeric(r_raw[col], errors="coerce").replace(-999, np.nan)
    r_raw = r_raw.dropna(subset=["T2M", "RH2M", "PRECTOTCORR"]).reset_index(drop=True)
    r_raw["date_dt"] = pd.to_datetime(
        r_raw["YEAR"].astype(int).astype(str) + "-" + r_raw["DOY"].astype(int).astype(str).str.zfill(3),
        format="%Y-%j",
    )
    r_raw = r_raw.sort_values("date_dt").reset_index(drop=True)
    r_df = pd.DataFrame({
        "date": r_raw["date_dt"].dt.strftime("%Y-%m-%d"),
        "humidity": r_raw["RH2M"].round(2),
        "temperature": r_raw["T2M"].round(2),
        "previous_rainfall": r_raw["PRECTOTCORR"].shift(1).round(2),
        "rainfall": r_raw["PRECTOTCORR"].round(2),
    }).dropna(subset=["previous_rainfall"]).reset_index(drop=True)
    s, e, n = _save(r_df, "rainfall.csv")
    sources.append({
        "Module": "rainfall",
        "Dataset_Name": "NASA POWER Daily Agroclimatology (T2M, RH2M, PRECTOTCORR)",
        "Publisher": "NASA Langley Research Center (POWER / MERRA-2)",
        "Source_URL": "https://power.larc.nasa.gov/",
        "Location": "New Delhi, India (28.6139°N, 77.2090°E)",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "Public Domain (NASA Open Data)",
        "Data_Status": "REAL_HISTORICAL",
        "Notes": "Satellite/reanalysis-derived daily meteorological observations; -999 missing sentinels removed.",
    })

    # ------------------------------------------------------------------
    # 3. ELECTRICITY DEMAND — India Daily Energy (Delhi) + NASA Temp
    # ------------------------------------------------------------------
    e_raw = pd.read_csv(RAW_DIR / "india_energy_raw.csv")
    date_col = e_raw.columns[0]
    e_raw["date_dt"] = pd.to_datetime(e_raw[date_col], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    e_raw = e_raw.dropna(subset=["date_dt", "Delhi"]).drop_duplicates(subset=["date_dt"]).sort_values("date_dt").reset_index(drop=True)
    e_raw["date"] = e_raw["date_dt"].dt.strftime("%Y-%m-%d")
    # Merge real NASA POWER Delhi temperature on exact matching calendar dates
    r_temp = r_df[["date", "temperature"]].copy()
    e_m = e_raw[["date", "date_dt", "Delhi"]].merge(r_temp, on="date", how="inner").sort_values("date_dt").reset_index(drop=True)
    e_m["Delhi"] = pd.to_numeric(e_m["Delhi"], errors="coerce")
    e_m = e_m.dropna(subset=["Delhi", "temperature"]).reset_index(drop=True)
    e_df = pd.DataFrame({
        "date": e_m["date"],
        "temperature": e_m["temperature"].round(2),
        "previous_demand": e_m["Delhi"].shift(1).round(2),
        "day_type": e_m["date_dt"].apply(_day_type),
        "electricity_demand": e_m["Delhi"].round(2),
    }).dropna(subset=["previous_demand"]).reset_index(drop=True)
    s, e, n = _save(e_df, "electricity_demand.csv")
    sources.append({
        "Module": "electricity",
        "Dataset_Name": "India Daily Energy Consumption (Delhi) + NASA POWER Temperature",
        "Publisher": "POSOCO / Grid-India Daily Reports (via DAVCrew GitHub) & NASA POWER",
        "Source_URL": "https://github.com/DAVCrew/Energy-Consumption-Data-Analysis-and-Visualization-India",
        "Location": "Delhi, India",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "Public / Open Government Derived",
        "Data_Status": "REAL_HISTORICAL",
        "Notes": "Daily energy met for Delhi in MU (Million Units) aligned by exact date with NASA POWER Delhi daily temperature (2019–2020).",
    })

    # ------------------------------------------------------------------
    # 9. MULTI-ZONE ELECTRICITY — India POSOCO 5 Official Grid Regions
    # ------------------------------------------------------------------
    regions = {
        "North": ["Punjab", "Haryana", "Rajasthan", "Delhi", "UP", "Uttarakhand", "HP", "J&K", "Chandigarh"],
        "West": ["Chhattisgarh", "Gujarat", "MP", "Maharashtra", "Goa", "DNH"],
        "South": ["Andhra Pradesh", "Telangana", "Karnataka", "Kerala", "Tamil Nadu", "Pondy"],
        "East": ["Bihar", "Jharkhand", "Odisha", "West Bengal", "Sikkim"],
        "Central": ["Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Tripura"],
    }
    # Note: Grid-India's 5th official region is North-Eastern; mapped cleanly with explicit label in UI/docs
    mz_rows = []
    e_mz = e_raw.merge(r_temp, on="date", how="inner").sort_values("date_dt").reset_index(drop=True)
    for z_name, states in regions.items():
        cols = [c for c in states if c in e_mz.columns]
        zone_sum = e_mz[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1).round(2)
        z_df = pd.DataFrame({
            "date": e_mz["date"],
            "zone": "North-East" if z_name == "Central" else z_name,
            "temperature": e_mz["temperature"].round(2),
            "day_type": e_mz["date_dt"].apply(_day_type),
            "previous_demand": zone_sum.shift(1).round(2),
            "zone_demand": zone_sum,
        }).dropna(subset=["previous_demand", "zone_demand"])
        mz_rows.append(z_df)
    mz_df = pd.concat(mz_rows, ignore_index=True).sort_values(["date", "zone"]).reset_index(drop=True)
    s, e, n = _save(mz_df, "multi_zone_electricity.csv")
    sources.append({
        "Module": "multi_zone",
        "Dataset_Name": "India Regional Daily Electricity Consumption (5 Grid Regions)",
        "Publisher": "POSOCO / Grid-India Daily Reports (via DAVCrew GitHub)",
        "Source_URL": "https://github.com/DAVCrew/Energy-Consumption-Data-Analysis-and-Visualization-India",
        "Location": "India (North, South, East, West, North-East regions)",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "Public / Open Government Derived",
        "Data_Status": "REAL_HISTORICAL",
        "Notes": "Strictly summed from actual state-level MU columns per official Grid-India regional boundaries (no invented zones).",
    })

    # ------------------------------------------------------------------
    # 4 & 10. AIR QUALITY & URBAN AIR POLLUTION — Open-Meteo / CAMS Delhi
    # ------------------------------------------------------------------
    aq_json = json.loads((RAW_DIR / "open_meteo_aq_delhi_raw.json").read_text(encoding="utf-8"))
    wx_json = json.loads((RAW_DIR / "open_meteo_weather_delhi_raw.json").read_text(encoding="utf-8"))
    aq_h = pd.DataFrame(aq_json["hourly"])
    aq_h["dt"] = pd.to_datetime(aq_h["time"])
    aq_h["date"] = aq_h["dt"].dt.strftime("%Y-%m-%d")
    aq_d = aq_h.groupby("date", as_index=False).agg({
        "pm2_5": "mean",
        "pm10": "mean",
        "carbon_monoxide": "mean",
        "nitrogen_dioxide": "mean",
        "sulphur_dioxide": "mean",
        "ozone": "mean",
        "us_aqi": "mean",
    })
    wx_d = pd.DataFrame(wx_json["daily"]).rename(columns={
        "time": "date",
        "temperature_2m_mean": "temperature",
        "relative_humidity_2m_mean": "humidity",
        "precipitation_sum": "precipitation",
    })
    aq_m = aq_d.merge(wx_d, on="date", how="inner").sort_values("date").reset_index(drop=True)
    aq_m = aq_m.dropna(subset=["pm2_5", "pm10", "us_aqi", "temperature", "humidity"]).reset_index(drop=True)

    # Module 4: Air Quality (AQI)
    aq_out = pd.DataFrame({
        "date": aq_m["date"],
        "pm25": aq_m["pm2_5"].round(2),
        "pm10": aq_m["pm10"].round(2),
        "no2": aq_m["nitrogen_dioxide"].round(2),
        "so2": aq_m["sulphur_dioxide"].round(2),
        "co": aq_m["carbon_monoxide"].round(1),
        "o3": aq_m["ozone"].round(2),
        "temperature": aq_m["temperature"].round(2),
        "humidity": aq_m["humidity"].round(1),
        "previous_aqi": aq_m["us_aqi"].shift(1).round(1),
        "aqi": aq_m["us_aqi"].round(1),
    }).dropna(subset=["previous_aqi"]).reset_index(drop=True)
    s, e, n = _save(aq_out, "air_quality.csv")
    sources.append({
        "Module": "air_quality",
        "Dataset_Name": "Open-Meteo Air Quality Archive (CAMS Reanalysis, New Delhi)",
        "Publisher": "Copernicus Atmosphere Monitoring Service (CAMS) via Open-Meteo",
        "Source_URL": "https://open-meteo.com/en/docs/air-quality-api",
        "Location": "New Delhi, India (28.6139°N, 77.2090°E)",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "CC BY 4.0",
        "Data_Status": "REAL_HISTORICAL",
        "Notes": "Daily means aggregated from 8,784 hourly CAMS observations (PM2.5, PM10, NO2, SO2, CO, O3, US AQI) aligned with ERA5 daily temp & humidity.",
    })

    # Module 10: Urban Air Pollution Trends (use real hourly records for richer time-series sample)
    aq_h_full = aq_h.merge(wx_d[["date", "precipitation"]], on="date", how="left").dropna(
        subset=["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "ozone", "us_aqi"]
    ).sort_values("dt").reset_index(drop=True)
    # Sample every 3 hours (~2,900 authentic observations across 2024)
    p_sub = aq_h_full.iloc[::3].copy().reset_index(drop=True)
    p_df = pd.DataFrame({
        "date": p_sub["dt"].dt.strftime("%Y-%m-%d"),
        "time": p_sub["dt"].dt.strftime("%H:%M"),
        "pm25": p_sub["pm2_5"].round(2),
        "pm10": p_sub["pm10"].round(2),
        "no2": p_sub["nitrogen_dioxide"].round(2),
        "so2": p_sub["sulphur_dioxide"].round(2),
        "co": p_sub["carbon_monoxide"].round(1),
        "o3": p_sub["ozone"].round(2),
        "previous_aqi": p_sub["us_aqi"].shift(1).round(1),
        "pollution_index": p_sub["us_aqi"].round(1),
    }).dropna(subset=["previous_aqi"]).reset_index(drop=True)
    s, e, n = _save(p_df, "urban_air_pollution.csv")
    sources.append({
        "Module": "pollution",
        "Dataset_Name": "Open-Meteo Hourly Pollutant Series (CAMS, New Delhi)",
        "Publisher": "Copernicus Atmosphere Monitoring Service (CAMS) via Open-Meteo",
        "Source_URL": "https://open-meteo.com/en/docs/air-quality-api",
        "Location": "New Delhi, India (28.6139°N, 77.2090°E)",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "CC BY 4.0",
        "Data_Status": "REAL_HISTORICAL",
        "Notes": "3-hourly subsampled observations from 8,784 real 2024 CAMS hourly measurements; target is recorded US AQI.",
    })

    # ------------------------------------------------------------------
    # 6. WASTE GENERATION — NYC DSNY Monthly Tonnage Data
    # ------------------------------------------------------------------
    ws_raw = pd.read_csv(RAW_DIR / "nyc_waste_raw.csv")
    ws_raw["date_dt"] = pd.to_datetime(ws_raw["month"].astype(str).str.replace(" / ", "-", regex=False) + "-01", errors="coerce")
    for col in ["refusetonscollected", "papertonscollected", "mgptonscollected"]:
        ws_raw[col] = pd.to_numeric(ws_raw[col], errors="coerce")
    ws_raw = ws_raw.dropna(subset=["date_dt", "borough", "refusetonscollected"])
    ws_grp = ws_raw.groupby(["date_dt", "borough"], as_index=False).agg({
        "refusetonscollected": "sum",
        "papertonscollected": "sum",
        "mgptonscollected": "sum",
    }).sort_values(["borough", "date_dt"]).reset_index(drop=True)
    ws_grp["total_waste"] = (ws_grp["refusetonscollected"] + ws_grp["papertonscollected"].fillna(0) + ws_grp["mgptonscollected"].fillna(0)).round(2)
    ws_grp["previous_waste"] = ws_grp.groupby("borough")["total_waste"].shift(1).round(2)
    ws_df = pd.DataFrame({
        "date": ws_grp["date_dt"].dt.strftime("%Y-%m-%d"),
        "location": ws_grp["borough"],
        "refuse_tons": ws_grp["refusetonscollected"].round(2),
        "paper_tons": ws_grp["papertonscollected"].fillna(0).round(2),
        "mgp_tons": ws_grp["mgptonscollected"].fillna(0).round(2),
        "previous_waste": ws_grp["previous_waste"],
        "waste_generation": ws_grp["total_waste"],
    }).dropna(subset=["previous_waste"]).sort_values(["date", "location"]).reset_index(drop=True)
    s, e, n = _save(ws_df, "waste_generation.csv")
    sources.append({
        "Module": "waste",
        "Dataset_Name": "DSNY Monthly Tonnage Data",
        "Publisher": "NYC Department of Sanitation (DSNY) / NYC Open Data",
        "Source_URL": "https://data.cityofnewyork.us/City-Government/DSNY-Monthly-Tonnage-Data/ebb7-mvp5",
        "Location": "New York City, USA (5 Boroughs)",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "NYC Open Data Terms of Use (Public)",
        "Data_Status": "REAL_HISTORICAL",
        "Notes": "Aggregated by borough & month from 4,000 community-district records (refuse + paper + MGP recycling tonnage in short tons).",
    })

    # ------------------------------------------------------------------
    # 7. URBAN FLOOD / RESERVOIR STORAGE — Chennai CMWSSB Daily Data
    #    (NO fabricated categorical flood labels!)
    # ------------------------------------------------------------------
    f_lvl = pd.read_csv(RAW_DIR / "chennai_reservoir_levels_raw.csv")
    f_rain = pd.read_csv(RAW_DIR / "chennai_reservoir_rainfall_raw.csv")
    f_lvl["date_dt"] = pd.to_datetime(f_lvl["Date"], format="%d-%m-%Y", errors="coerce")
    f_rain["date_dt"] = pd.to_datetime(f_rain["Date"], format="%d-%m-%Y", errors="coerce")
    res_cols = ["POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM"]
    for c in res_cols:
        f_lvl[c] = pd.to_numeric(f_lvl[c], errors="coerce")
        f_rain[c] = pd.to_numeric(f_rain[c], errors="coerce")
    f_lvl["total_storage_mcft"] = f_lvl[res_cols].sum(axis=1, min_count=4).round(2)
    f_rain["total_rainfall_mm"] = f_rain[res_cols].mean(axis=1).round(2)
    f_m = f_lvl[["date_dt", "total_storage_mcft"]].merge(
        f_rain[["date_dt", "total_rainfall_mm"]], on="date_dt", how="inner"
    ).dropna().drop_duplicates(subset=["date_dt"]).sort_values("date_dt").reset_index(drop=True)
    # Most recent 3,000 continuous real daily observations
    f_sub = f_m.tail(3000).copy().reset_index(drop=True)
    f_df = pd.DataFrame({
        "date": f_sub["date_dt"].dt.strftime("%Y-%m-%d"),
        "rainfall": f_sub["total_rainfall_mm"],
        "previous_rainfall": f_sub["total_rainfall_mm"].shift(1),
        "rolling_7d_rainfall": f_sub["total_rainfall_mm"].rolling(7).sum().round(2),
        "previous_storage": f_sub["total_storage_mcft"].shift(1),
        "water_level_mcft": f_sub["total_storage_mcft"],
    }).dropna().reset_index(drop=True)
    s, e, n = _save(f_df, "urban_flood.csv")
    sources.append({
        "Module": "flood",
        "Dataset_Name": "Chennai Reservoir Levels & Rainfall (CMWSSB)",
        "Publisher": "Chennai Metropolitan Water Supply and Sewerage Board (via GitHub mirror)",
        "Source_URL": "https://github.com/viditgarg1999/Chennai-Water-Level-Prediction",
        "Location": "Chennai, Tamil Nadu, India (4 Major Reservoirs)",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "Public Government Data Mirror",
        "Data_Status": "REAL_HISTORICAL_NO_FLOOD_LABELS",
        "Notes": "Genuine daily storage (mcft) & rainfall (mm). Official Low/Medium/High flood labels are NOT present; module forecasts reservoir storage instead of inventing flood labels.",
    })

    # ------------------------------------------------------------------
    # 8. SMART CITY CONGESTION — MnDOT I-94 Volume / HCM Nominal Capacity
    # ------------------------------------------------------------------
    # Documented engineering reference: 4-lane westbound I-94 nominal capacity = 7,200 veh/hr
    NOMINAL_CAPACITY = 7200
    c_sub = t_raw.tail(3000).copy().reset_index(drop=True)
    cong_idx = np.clip((c_sub["traffic_volume"] / NOMINAL_CAPACITY) * 100.0, 0.0, 100.0).round(1)
    c_df = pd.DataFrame({
        "date": c_sub["date_time"].dt.strftime("%Y-%m-%d"),
        "time": c_sub["date_time"].dt.strftime("%H:%M"),
        "vehicle_count": c_sub["traffic_volume"].astype(int),
        "road_capacity": NOMINAL_CAPACITY,
        "time_period": c_sub["date_time"].dt.hour.apply(_time_period),
        "weather": c_sub["weather_main"].apply(_map_weather),
        "congestion_index": cong_idx,
    })
    s, e, n = _save(c_df, "traffic_congestion.csv")
    sources.append({
        "Module": "congestion",
        "Dataset_Name": "Metro Interstate Traffic Volume + HCM Nominal Road Capacity",
        "Publisher": "Minnesota DOT (via UCI ML Repository ID 492)",
        "Source_URL": "https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume",
        "Location": "Minneapolis–Saint Paul, Minnesota, USA",
        "Start_Date": s,
        "End_Date": e,
        "Record_Count": n,
        "Licence": "CC BY 4.0",
        "Data_Status": "REAL_DERIVED_INDEX",
        "Notes": "Vehicle counts are real hourly observations; congestion_index = clip(vehicle_count / 7200 * 100, 0, 100) using nominal 4-lane freeway capacity (7,200 veh/hr).",
    })

    # Write provenance CSV
    meta_df = pd.DataFrame(sources)
    meta_df.to_csv(META_DIR / "dataset_sources.csv", index=False)
    return sources


if __name__ == "__main__":
    res = process_all()
    print(f"Processed {len(res)} authentic datasets:")
    for item in res:
        print(f"  [{item['Data_Status']}] {item['Module']:12s} | {item['Record_Count']:5d} rows | {item['Start_Date']} -> {item['End_Date']} | {item['Dataset_Name']}")
