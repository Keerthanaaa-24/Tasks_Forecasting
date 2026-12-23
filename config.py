"""Configuration and module registry for the Smart City Prediction & Forecasting System."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
RAW_DATASETS_DIR = DATASETS_DIR / "raw"
PROCESSED_DATASETS_DIR = DATASETS_DIR / "processed"
METADATA_DIR = DATASETS_DIR / "metadata"
DATASET_SOURCES_CSV = METADATA_DIR / "dataset_sources.csv"
MODELS_DIR = BASE_DIR / "models"
DATABASE_PATH = BASE_DIR / "database" / "smart_city.db"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

for directory in (DATASETS_DIR, RAW_DATASETS_DIR, PROCESSED_DATASETS_DIR, METADATA_DIR, MODELS_DIR, DATABASE_PATH.parent):
    directory.mkdir(parents=True, exist_ok=True)


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "smart-city-forecasting-dev-key-2026")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max CSV upload
    DATABASE_PATH = str(DATABASE_PATH)
    DATASETS_DIR = str(DATASETS_DIR)
    MODELS_DIR = str(MODELS_DIR)
    JSON_SORT_KEYS = False


# Real India POSOCO / Grid-India electrical grid regions
ZONES = ["North", "South", "East", "West", "North-East"]
BOROUGHS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]
WEATHER_OPTIONS = ["Clear", "Cloudy", "Rain", "Storm", "Fog"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_TYPES = ["Weekday", "Weekend"]
TIME_PERIODS = ["Morning Peak", "Midday", "Evening Peak", "Night"]

MODULES = {
    "traffic": {
        "id": "traffic",
        "number": 1,
        "name": "Traffic Volume Forecasting",
        "short_name": "Traffic Volume",
        "difficulty": "Low",
        "task_type": "regression",
        "route": "/modules/traffic",
        "template": "traffic.html",
        "dataset_file": "traffic_volume.csv",
        "model_file": "traffic_model.joblib",
        "unit": "vehicles/hr",
        "target_col": "traffic_volume",
        "icon": "fa-car-side",
        "accent": "cyan",
        "description": "Predict hourly I-94 westbound vehicle count using MnDOT historical traffic, weather, temperature, and previous volume.",
        "required_columns": ["date", "time", "day", "weather", "temperature", "previous_volume", "traffic_volume"],
        "date_col": "date",
    },
    "water": {
        "id": "water",
        "number": 2,
        "name": "Water Consumption Forecasting",
        "short_name": "Water Demand",
        "difficulty": "Low",
        "task_type": "regression",
        "route": "/modules/water",
        "template": "water.html",
        "dataset_file": "water_consumption.csv",
        "model_file": "water_model.joblib",
        "unit": "MLD",
        "target_col": "water_consumption",
        "icon": "fa-droplet",
        "accent": "blue",
        "description": "Forecast municipal water consumption in MLD using real NYC DEP annual records (converted from MGD; limited 64-year sample).",
        "disclaimer": "Source data (NYC DEP) is published annually (64 records, 1961–2024). Sample size is limited for ML generalization.",
        "required_columns": ["date", "year", "population", "previous_consumption", "water_consumption"],
        "date_col": "date",
    },
    "electricity": {
        "id": "electricity",
        "number": 3,
        "name": "Electricity Demand Forecasting",
        "short_name": "Electricity",
        "difficulty": "Medium",
        "task_type": "regression",
        "route": "/modules/electricity",
        "template": "electricity.html",
        "dataset_file": "electricity_demand.csv",
        "model_file": "electricity_model.joblib",
        "unit": "MU",
        "target_col": "electricity_demand",
        "icon": "fa-bolt",
        "accent": "purple",
        "description": "Forecast daily Delhi electricity consumption in Million Units (MU) using POSOCO/Grid-India data aligned with NASA POWER temperature.",
        "required_columns": ["date", "temperature", "previous_demand", "day_type", "electricity_demand"],
        "date_col": "date",
    },
    "air_quality": {
        "id": "air_quality",
        "number": 4,
        "name": "Air Quality Forecasting",
        "short_name": "Air Quality",
        "difficulty": "Medium",
        "task_type": "regression",
        "route": "/modules/air_quality",
        "template": "air_quality.html",
        "dataset_file": "air_quality.csv",
        "model_file": "air_quality_model.joblib",
        "unit": "US AQI",
        "target_col": "aqi",
        "icon": "fa-wind",
        "accent": "emerald",
        "description": "Predict daily New Delhi US AQI from real CAMS/Open-Meteo PM2.5, PM10, NO2, SO2, CO, O3, temperature, humidity, and prior AQI.",
        "required_columns": ["date", "pm25", "pm10", "no2", "so2", "co", "o3", "temperature", "humidity", "previous_aqi", "aqi"],
        "date_col": "date",
    },
    "rainfall": {
        "id": "rainfall",
        "number": 5,
        "name": "Rainfall Forecasting",
        "short_name": "Rainfall",
        "difficulty": "Medium",
        "task_type": "regression",
        "route": "/modules/rainfall",
        "template": "rainfall.html",
        "dataset_file": "rainfall.csv",
        "model_file": "rainfall_model.joblib",
        "unit": "mm/day",
        "target_col": "rainfall",
        "icon": "fa-cloud-rain",
        "accent": "cyan",
        "description": "Estimate daily precipitation (mm/day) in New Delhi using NASA POWER / MERRA-2 historical observations (2018–2024).",
        "required_columns": ["date", "humidity", "temperature", "previous_rainfall", "rainfall"],
        "date_col": "date",
    },
    "waste": {
        "id": "waste",
        "number": 6,
        "name": "Waste Generation Forecasting",
        "short_name": "Waste Gen.",
        "difficulty": "Medium",
        "task_type": "regression",
        "route": "/modules/waste",
        "template": "waste.html",
        "dataset_file": "waste_generation.csv",
        "model_file": "waste_model.joblib",
        "unit": "tons/month",
        "target_col": "waste_generation",
        "icon": "fa-recycle",
        "accent": "amber",
        "description": "Forecast monthly borough solid waste tonnage (refuse + paper + MGP) using real NYC Department of Sanitation (DSNY) records.",
        "required_columns": ["date", "location", "refuse_tons", "paper_tons", "mgp_tons", "previous_waste", "waste_generation"],
        "date_col": "date",
    },
    "flood": {
        "id": "flood",
        "number": 7,
        "name": "Urban Flood / Reservoir Forecasting",
        "short_name": "Flood / Storage",
        "difficulty": "Hard",
        "task_type": "regression",
        "route": "/modules/flood",
        "template": "flood.html",
        "dataset_file": "urban_flood.csv",
        "model_file": "flood_model.joblib",
        "unit": "mcft",
        "target_col": "water_level_mcft",
        "icon": "fa-water",
        "accent": "rose",
        "description": "Forecast total storage (mcft) across Chennai's 4 major reservoirs using real CMWSSB daily rainfall and storage records (2011–2019).",
        "disclaimer": "Official Low/Medium/High flood-event labels are NOT present in the source dataset, so this module does NOT invent flood labels. It forecasts real historical reservoir storage (mcft) from rainfall observations and is NOT an operational flood-warning service.",
        "required_columns": ["date", "rainfall", "previous_rainfall", "rolling_7d_rainfall", "previous_storage", "water_level_mcft"],
        "date_col": "date",
    },
    "congestion": {
        "id": "congestion",
        "number": 8,
        "name": "Smart City Traffic Forecasting",
        "short_name": "Congestion",
        "difficulty": "Hard",
        "task_type": "regression",
        "route": "/modules/congestion",
        "template": "congestion.html",
        "dataset_file": "traffic_congestion.csv",
        "model_file": "congestion_model.joblib",
        "unit": "Index (0-100)",
        "target_col": "congestion_index",
        "icon": "fa-traffic-light",
        "accent": "amber",
        "description": "Predict traffic congestion index (0–100) from real MnDOT I-94 hourly vehicle counts normalized by nominal 4-lane freeway capacity (7,200 veh/hr).",
        "disclaimer": "Vehicle counts are real MnDOT observations; congestion_index is derived using the Highway Capacity Manual nominal 4-lane capacity assumption (7,200 veh/hr).",
        "required_columns": ["date", "time", "vehicle_count", "road_capacity", "time_period", "weather", "congestion_index"],
        "date_col": "date",
    },
    "multi_zone": {
        "id": "multi_zone",
        "number": 9,
        "name": "Multi-zone Electricity Forecasting",
        "short_name": "Multi-Zone Grid",
        "difficulty": "Hard",
        "task_type": "regression",
        "route": "/modules/multi_zone",
        "template": "multi_zone.html",
        "dataset_file": "multi_zone_electricity.csv",
        "model_file": "multi_zone_model.joblib",
        "unit": "MU",
        "target_col": "zone_demand",
        "icon": "fa-city",
        "accent": "purple",
        "description": "Forecast daily electricity consumption (MU) across India's 5 real POSOCO grid regions (North, South, East, West, North-East).",
        "required_columns": ["date", "zone", "temperature", "day_type", "previous_demand", "zone_demand"],
        "date_col": "date",
    },
    "pollution": {
        "id": "pollution",
        "number": 10,
        "name": "Urban Air Pollution Forecasting",
        "short_name": "Air Pollution",
        "difficulty": "Hard",
        "task_type": "regression",
        "route": "/modules/pollution",
        "template": "pollution.html",
        "dataset_file": "urban_air_pollution.csv",
        "model_file": "pollution_model.joblib",
        "unit": "US AQI",
        "target_col": "pollution_index",
        "icon": "fa-smog",
        "accent": "rose",
        "description": "Forecast short-term New Delhi pollution index (US AQI) trends using 3-hourly CAMS/Open-Meteo PM2.5, PM10, NO2, SO2, CO, and O3 series.",
        "required_columns": ["date", "time", "pm25", "pm10", "no2", "so2", "co", "o3", "previous_aqi", "pollution_index"],
        "date_col": "date",
    },
}

MODULE_ORDER = list(MODULES.keys())
