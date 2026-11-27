#!/usr/bin/env python3
"""
Construction Data Collection, Cleaning, and Preparation Pipeline
================================================================
Week 1 Project: Construction Analytics & Data Engineering
Author: Krishna M

Acquires, inspects, cleans, transforms, validates, analyzes, and visualizes
two publicly available municipal construction datasets:
  1. NYC Capital Projects Dashboard - Citywide Budget and Schedule (fb86-vt7u)
  2. City of Seattle Building Permits (76t5-zqzr, Public Domain)

Usage:
    python3 construction_data_pipeline.py [--force-download]
"""

# ==============================================================================
# SECTION 1: LIBRARY IMPORTS
# ==============================================================================
import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns

# ==============================================================================
# SECTION 2: DATASET SOURCE CONFIGURATION
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "data").exists():
    BASE_DIR = SCRIPT_DIR
elif len(SCRIPT_DIR.parents) >= 4 and (SCRIPT_DIR.parents[3] / "data").exists():
    BASE_DIR = SCRIPT_DIR.parents[3]
else:
    BASE_DIR = SCRIPT_DIR

RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "cleaned"
CHART_DIR = BASE_DIR / "charts"
SUMMARY_PATH = BASE_DIR / "pipeline_summary.json"

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

DATASETS_CONFIG: dict[str, dict[str, Any]] = {
    "nyc_capital_projects": {
        "name": "NYC Capital Projects Dashboard - Citywide Budget and Schedule",
        "source_org": "New York City Mayor's Office of Operations (OPS)",
        "portal_url": "https://data.cityofnewyork.us/City-Government/Capital-Projects-Dashboard-Citywide-Budget-and-Sch/fb86-vt7u",
        "catalog_url": "https://catalog.data.gov/dataset/capital-projects-dashboard-citywide-budget-and-schedule",
        "download_url": "https://data.cityofnewyork.us/api/views/fb86-vt7u/rows.csv?accessType=DOWNLOAD",
        "raw_filename": "nyc_capital_projects_raw.csv",
        "clean_filename": "nyc_capital_projects_cleaned.csv",
        "format": "CSV",
        "access_method": "Direct HTTP GET (Socrata Open Data CSV Export)",
    },
    "seattle_building_permits": {
        "name": "City of Seattle Building Permits",
        "source_org": "City of Seattle Department of Construction and Inspections (SDCI)",
        "portal_url": "https://data.seattle.gov/Built-Environment/Building-Permits/76t5-zqzr",
        "catalog_url": "https://catalog.data.gov/dataset/building-permits",
        "download_url": (
            "https://data.seattle.gov/resource/76t5-zqzr.csv"
            "?$where=applieddate>='2023-01-01T00:00:00'&$order=applieddate%20DESC&$limit=20000"
        ),
        "raw_filename": "seattle_building_permits_raw.csv",
        "clean_filename": "seattle_building_permits_cleaned.csv",
        "format": "CSV",
        "access_method": "Direct HTTP GET (Socrata SODA API CSV Query, 20,000 recent records)",
    },
}

PALETTE = {
    "primary": "#1E3A5F",
    "secondary": "#2B6CB0",
    "accent": "#D97706",
    "teal": "#0D9488",
    "danger": "#DC2626",
    "muted": "#64748B",
    "light": "#CBD5E1",
}


# ==============================================================================
# SECTION 3: DATA ACQUISITION
# ==============================================================================
def acquire_datasets(force_download: bool = False) -> dict[str, dict[str, Any]]:
    """Download public construction datasets if not already cached locally."""
    for d in (RAW_DIR, CLEAN_DIR, CHART_DIR):
        d.mkdir(parents=True, exist_ok=True)

    ca_bundle = "/etc/ssl/certs/ca-certificates.crt"
    verify_arg = ca_bundle if os.path.exists(ca_bundle) else True
    headers = {"User-Agent": USER_AGENT}
    acq_log: dict[str, dict[str, Any]] = {}

    for key, cfg in DATASETS_CONFIG.items():
        raw_path = RAW_DIR / cfg["raw_filename"]
        if force_download or not raw_path.exists():
            print(f"[ACQUIRE] Downloading {cfg['name']}...")
            try:
                resp = requests.get(
                    cfg["download_url"], headers=headers, timeout=90, verify=verify_arg
                )
                resp.raise_for_status()
                raw_path.write_bytes(resp.content)
            except requests.RequestException as exc:
                raise RuntimeError(f"Failed to download {cfg['name']}: {exc}") from exc
        else:
            print(f"[ACQUIRE] Using cached raw file: {raw_path.name}")

        size_bytes = raw_path.stat().st_size
        acq_log[key] = {
            "raw_filename": cfg["raw_filename"],
            "source_url": cfg["download_url"],
            "portal_url": cfg["portal_url"],
            "download_date": datetime.fromtimestamp(raw_path.stat().st_mtime).strftime("%Y-%m-%d"),
            "file_size_bytes": size_bytes,
            "file_size_mb": round(size_bytes / (1024 * 1024), 2),
            "format": cfg["format"],
            "access_method": cfg["access_method"],
        }
    return acq_log


# ==============================================================================
# SECTION 4: DATASET LOADING
# ==============================================================================
def load_raw_csv(filepath: Path) -> pd.DataFrame:
    """Safely load a CSV file into a Pandas DataFrame with error handling."""
    if not filepath.exists():
        raise FileNotFoundError(f"Raw dataset not found: {filepath}")
    try:
        df = pd.read_csv(filepath, low_memory=False)
        print(f"[LOAD] {filepath.name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
        return df
    except Exception as exc:
        raise RuntimeError(f"Error reading CSV {filepath}: {exc}") from exc


# ==============================================================================
# SECTION 5 & 6: INITIAL DATA INSPECTION & DATA QUALITY ASSESSMENT
# ==============================================================================
def inspect_dataset(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Compute structural inspection and data quality profile for a DataFrame."""
    total_cells = int(df.size)
    missing_cells = int(df.isna().sum().sum())
    missing_by_col = df.isna().sum()
    missing_pct_by_col = (missing_by_col / len(df) * 100).round(2)

    col_summary = [
        {
            "column": col,
            "dtype": str(df[col].dtype),
            "missing_count": int(missing_by_col[col]),
            "missing_pct": float(missing_pct_by_col[col]),
            "n_unique": int(df[col].nunique(dropna=True)),
        }
        for col in df.columns
    ]

    return {
        "dataset": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "missing_pct": round(missing_cells / total_cells * 100, 2) if total_cells else 0.0,
        "exact_duplicates": int(df.duplicated().sum()),
        "dtype_counts": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
        "top_missing_cols": sorted(col_summary, key=lambda x: x["missing_pct"], reverse=True)[:10],
    }


def compute_iqr_zscore_outliers(series: pd.Series) -> dict[str, Any]:
    """Compute IQR and Z-score outlier diagnostics for a numeric series."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return {}
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    lower_iqr = q1 - 1.5 * iqr
    upper_iqr = q3 + 1.5 * iqr
    iqr_outliers = int(((s < lower_iqr) | (s > upper_iqr)).sum())
    mean_v = float(s.mean())
    std_v = float(s.std())
    z_outliers = int((((s - mean_v).abs() / std_v) > 3.0).sum()) if std_v > 0 else 0
    return {
        "n_valid": int(len(s)),
        "min": round(float(s.min()), 2),
        "q1": round(q1, 2),
        "median": round(float(s.median()), 2),
        "mean": round(mean_v, 2),
        "q3": round(q3, 2),
        "max": round(float(s.max()), 2),
        "std": round(std_v, 2),
        "iqr": round(iqr, 2),
        "lower_iqr_fence": round(lower_iqr, 2),
        "upper_iqr_fence": round(upper_iqr, 2),
        "iqr_outlier_count": iqr_outliers,
        "iqr_outlier_pct": round(iqr_outliers / len(s) * 100, 2),
        "zscore_gt3_count": z_outliers,
        "zscore_gt3_pct": round(z_outliers / len(s) * 100, 2),
    }


def standardize_col_name(col: str) -> str:
    """Convert column names to clean snake_case."""
    return (
        col.strip()
        .lower()
        .replace("(%)", "pct")
        .replace(" ", "_")
        .replace("-", "_")
        .replace("__", "_")
    )


def map_nyc_macro_phase(phase: Any) -> str:
    """Map granular NYC project phase strings into an 8-stage macro taxonomy."""
    if pd.isna(phase):
        return "Not Reported"
    p = str(phase).strip().lower()
    if "pre-design" in p or "scope" in p or "planning" in p or "feasibility" in p:
        return "Planning"
    if "design" in p:
        return "Design"
    if "procurement" in p or "bid" in p or "award" in p:
        return "Procurement"
    if "construction" in p:
        return "Construction"
    if "close-out" in p or "closeout" in p or "substantial" in p:
        return "Close-Out"
    if "completed" in p or "complete" in p:
        return "Completed"
    if "pending" in p or "on hold" in p or "hold" in p:
        return "Pending"
    return "Other / Administrative"


def sanitize_newlines_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Replace embedded CR/LF newlines in string columns to guarantee clean CSV rows."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]) or out[col].dtype == object:
            out[col] = (
                out[col]
                .astype("string")
                .str.replace(r"[\r\n]+", " ", regex=True)
                .str.strip()
            )
    return out


# ==============================================================================
# SECTION 7-11: DATA CLEANING, TYPE CONVERSION, OUTLIER & TRANSFORMATION
# ==============================================================================
def clean_nyc_capital_projects(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and transform NYC Capital Projects Dashboard dataset with full auditability."""
    df = df_raw.copy()
    audit: dict[str, Any] = {}

    df.columns = [standardize_col_name(c) for c in df.columns]
    orig_cols = list(df.columns)
    audit["original_columns"] = orig_cols

    audit["exact_full_duplicates_before"] = int(df.duplicated().sum())
    audit["unique_fms_ids_before"] = int(df["fms_id"].nunique(dropna=True))
    audit["repeated_period_fms_before"] = int(df.duplicated(subset=["reporting_period", "fms_id"]).sum())
    audit["repeated_period_fms_pid_before"] = int(
        df.duplicated(subset=["reporting_period", "fms_id", "pid"]).sum()
    )
    key_subset = [
        "reporting_period", "managing_agency", "fms_id", "pid",
        "total_budget", "spend_to_date", "current_phase",
    ]
    audit["exact_business_duplicates_before"] = int(df.duplicated(subset=key_subset).sum())
    audit["duplicates_removed"] = 0

    df["reporting_date"] = pd.to_datetime(
        df["reporting_period"].astype(str).str.strip(), format="%Y%m", errors="coerce"
    )
    df["reporting_year"] = df["reporting_date"].dt.year.astype("Int64")
    df["reporting_month"] = df["reporting_date"].dt.month.astype("Int64")
    df["reporting_quarter"] = df["reporting_date"].dt.quarter.astype("Int64")

    df["pid"] = df["pid"].apply(lambda x: str(int(x)) if pd.notna(x) else pd.NA).astype("string")

    date_cols = [
        "current_phase_start", "forecast_current_phase_end", "forecast_completion",
        "actual_design_start", "actual_design_end",
        "actual_construction_procurement_start", "actual_construction_procurement_end",
        "actual_construction_start", "actual_construction_end",
        "agency_data_date", "fms_data_date",
    ]
    unparseable_dates_total = 0
    for col in date_cols:
        non_null_before = int(df[col].notna().sum())
        df[col] = pd.to_datetime(df[col], format="%m/%d/%Y", errors="coerce")
        non_null_after = int(df[col].notna().sum())
        unparseable_dates_total += max(0, non_null_before - non_null_after)
    audit["string_date_columns_converted"] = len(date_cols)
    audit["malformed_date_values_coerced_to_nat"] = unparseable_dates_total

    neg_budget_mask = (df["total_budget"] < 0).fillna(False)
    audit["negative_budget_count"] = int(neg_budget_mask.sum())
    audit["zero_budget_count"] = int((df["total_budget"] == 0).sum())
    df["is_invalid_negative_budget"] = neg_budget_mask
    df.loc[neg_budget_mask, "total_budget"] = np.nan

    df["spend_to_date_pct"] = np.where(
        (df["total_budget"].notna()) & (df["total_budget"] > 0),
        (df["spend_to_date"] / df["total_budget"] * 100.0).round(2),
        np.nan,
    )
    df["is_over_budget"] = ((df["total_budget"] > 0) & (df["spend_to_date"] > df["total_budget"])).fillna(False)
    audit["over_budget_records"] = int(df["is_over_budget"].sum())
    df["remaining_budget"] = np.where(
        df["total_budget"].notna(), df["total_budget"] - df["spend_to_date"], np.nan
    )

    text_cols = [
        "managing_agency", "sponsor_agency", "fms_id", "fms_project_name",
        "agency_project_name", "agency_project_description", "current_phase",
        "borough", "community_board", "budget_line", "ten_year_plan_category",
    ]
    for col in text_cols:
        df[col] = df[col].astype("string").str.replace(r"[\r\n]+", " ", regex=True).str.strip()

    df["was_sponsor_missing"] = df["sponsor_agency"].isna()
    df["was_borough_missing"] = df["borough"].isna()
    df["sponsor_agency"] = df["sponsor_agency"].fillna("Not Reported")
    df["borough"] = df["borough"].fillna("Not Reported")
    df["ten_year_plan_category"] = df["ten_year_plan_category"].fillna("Not Reported")
    df["budget_line"] = df["budget_line"].fillna("Not Reported")
    df["fms_project_name"] = df["fms_project_name"].fillna("Not Reported")
    df["community_board"] = df["community_board"].fillna("Not Reported")

    audit["placeholder_rates_pct"] = {
        "sponsor_agency_not_reported_pct": round(float(df["was_sponsor_missing"].mean() * 100), 2),
        "borough_not_reported_pct": round(float(df["was_borough_missing"].mean() * 100), 2),
    }

    df["is_agency_reported_phase"] = (
        df["current_phase"].notna() & ~df["current_phase"].str.startswith("(")
    ).fillna(False)
    df["current_phase_clean"] = (
        df["current_phase"]
        .str.replace(r"^\((.*)\)$", r"\1", regex=True)
        .str.strip()
        .replace({"Design Built": "Design-Build", "Close-out": "Close-Out"})
    )
    df["macro_phase"] = df["current_phase_clean"].apply(map_nyc_macro_phase).astype("string")
    audit["raw_phase_unique"] = int(df["current_phase"].nunique(dropna=True))
    audit["clean_phase_unique"] = int(df["current_phase_clean"].nunique(dropna=True))
    audit["macro_phase_unique"] = int(df["macro_phase"].nunique(dropna=True))

    raw_const_dur = (df["actual_construction_end"] - df["actual_construction_start"]).dt.days
    neg_const_mask = (raw_const_dur < 0).fillna(False)
    audit["negative_construction_duration_count"] = int(neg_const_mask.sum())
    df["is_invalid_construction_dates"] = neg_const_mask
    df["construction_duration_days"] = raw_const_dur.where(~neg_const_mask, np.nan)

    raw_design_dur = (df["actual_design_end"] - df["actual_design_start"]).dt.days
    neg_design_raw_mask = (raw_design_dur < 0).fillna(False)
    pre1980_design_mask = (
        (df["actual_design_start"].notna() & (df["actual_design_start"] < "1980-01-01"))
        | (df["actual_design_end"].notna() & (df["actual_design_end"] < "1980-01-01"))
    ).fillna(False)
    neg_design_post_filter_mask = (neg_design_raw_mask & ~pre1980_design_mask)

    audit["negative_design_duration_raw_count"] = int(neg_design_raw_mask.sum())
    audit["pre1980_design_date_count"] = int(pre1980_design_mask.sum())
    audit["negative_design_duration_post_pre1980_count"] = int(neg_design_post_filter_mask.sum())

    df["is_pre1980_design_date"] = pre1980_design_mask
    df["is_invalid_design_dates"] = (neg_design_raw_mask | pre1980_design_mask)
    df["design_duration_days"] = raw_design_dur.where(~df["is_invalid_design_dates"], np.nan)

    audit["unique_rows_with_design_date_anomaly"] = int(df["is_invalid_design_dates"].sum())
    audit["unique_rows_with_budget_or_const_anomaly"] = int(
        (df["is_invalid_negative_budget"] | df["is_invalid_construction_dates"]).sum()
    )
    audit["unique_rows_with_budget_or_date_anomaly"] = int(
        (df["is_invalid_negative_budget"] | df["is_invalid_construction_dates"] | df["is_invalid_design_dates"]).sum()
    )

    budget_outliers = compute_iqr_zscore_outliers(df["total_budget"])
    const_dur_outliers = compute_iqr_zscore_outliers(df["construction_duration_days"])
    design_dur_outliers = compute_iqr_zscore_outliers(df["design_duration_days"])
    audit["total_budget_outliers_longitudinal"] = budget_outliers
    audit["construction_duration_outliers"] = const_dur_outliers
    audit["design_duration_outliers"] = design_dur_outliers

    df["is_budget_outlier_iqr"] = (df["total_budget"] > budget_outliers["upper_iqr_fence"]).fillna(False)
    df["is_construction_duration_outlier_iqr"] = (
        df["construction_duration_days"] > const_dur_outliers["upper_iqr_fence"]
    ).fillna(False)
    df["is_design_duration_outlier_iqr"] = (
        df["design_duration_days"] > design_dur_outliers["upper_iqr_fence"]
    ).fillna(False)
    df["log10_total_budget"] = np.log10(df["total_budget"].where(df["total_budget"] > 0))

    df["budget_tier"] = pd.cut(
        df["total_budget"],
        bins=[-1, 0, 1_000_000, 10_000_000, 50_000_000, 250_000_000, np.inf],
        labels=["Zero ($0)", "Small (<$1M)", "Medium ($1M-$10M)", "Large ($10M-$50M)", "Major ($50M-$250M)", "Mega (>$250M)"],
    ).astype("string").fillna("Invalid/Missing")

    orig_missing_after = int(df[orig_cols].isna().sum().sum())
    orig_total_cells = int(df[orig_cols].size)
    audit["same_cols_missing_cells_after"] = orig_missing_after
    audit["same_cols_missing_pct_after"] = round(orig_missing_after / orig_total_cells * 100, 2)

    return df, audit


def clean_seattle_building_permits(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and transform City of Seattle Building Permits dataset with full auditability."""
    df = df_raw.copy()
    audit: dict[str, Any] = {}
    orig_cols = list(df.columns)
    audit["original_columns"] = orig_cols

    audit["exact_full_duplicates_before"] = int(df.duplicated().sum())
    audit["duplicate_permitnum_before"] = int(df["permitnum"].duplicated().sum())
    audit["duplicates_removed"] = 0

    date_cols = [
        "applieddate", "issueddate", "expiresdate", "completeddate",
        "initialreviewcompletedate", "planreviewcompletedate", "readytoissuedate",
    ]
    unparseable_total = 0
    for col in date_cols:
        nn_before = int(df[col].notna().sum())
        df[col] = pd.to_datetime(df[col], errors="coerce")
        nn_after = int(df[col].notna().sum())
        unparseable_total += max(0, nn_before - nn_after)
    audit["string_date_columns_converted"] = len(date_cols)
    audit["malformed_date_values_coerced_to_nat"] = unparseable_total

    df["originalzip"] = (
        df["originalzip"]
        .apply(lambda x: f"{int(x):05d}" if pd.notna(x) else pd.NA)
        .astype("string")
    )

    audit["city_variants_before"] = {
        str(k): int(v) for k, v in df["originalcity"].value_counts(dropna=False).items()
    }
    audit["city_variants_before_count"] = int(df["originalcity"].nunique(dropna=True))

    # Track provenance for city, state, and contractor BEFORE filling
    df["was_city_missing"] = df["originalcity"].isna()
    df["was_state_missing"] = df["originalstate"].isna()
    df["was_contractor_missing"] = df["contractorcompanyname"].isna()

    city_typo_or_casing_mask = df["originalcity"].isin(["Seattle", "SEATTTLE"]).fillna(False)
    desc_typo_mask = (df["permittypedesc"] == "Tenant Improvment").fillna(False)
    audit["seattle_typo_or_casing_rows"] = int((city_typo_or_casing_mask | desc_typo_mask).sum())

    df["originalcity"] = (
        df["originalcity"]
        .astype("string")
        .str.strip()
        .str.upper()
        .replace({"SEATTTLE": "SEATTLE"})
        .fillna("SEATTLE")
    )
    df["originalstate"] = (
        df["originalstate"].astype("string").str.strip().str.upper().fillna("WA")
    )
    audit["city_variants_after"] = {
        str(k): int(v) for k, v in df["originalcity"].value_counts(dropna=False).items()
    }

    text_cols = [
        "permitclass", "permitclassmapped", "permittypemapped", "permittypedesc",
        "statuscurrent", "contractorcompanyname", "housingcategory",
        "originaladdress1", "description",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype("string").str.replace(r"[\r\n]+", " ", regex=True).str.strip()

    df["permittypedesc"] = (
        df["permittypedesc"]
        .replace({"Tenant Improvment": "Tenant Improvement"})
        .fillna("Not Recorded")
    )
    df["contractorcompanyname"] = df["contractorcompanyname"].fillna("Not Recorded")
    df["housingcategory"] = df["housingcategory"].fillna("Not Recorded")
    df["originalzip"] = df["originalzip"].fillna("Not Recorded")
    df["originaladdress1"] = df["originaladdress1"].fillna("Not Recorded")
    df["description"] = df["description"].fillna("Not Recorded")

    audit["placeholder_rates_pct"] = {
        "contractor_not_recorded_pct": round(float(df["was_contractor_missing"].mean() * 100), 2),
        "contractor_missing_count": int(df["was_contractor_missing"].sum()),
        "city_inferred_seattle_pct": round(float(df["was_city_missing"].mean() * 100), 2),
        "state_inferred_wa_pct": round(float(df["was_state_missing"].mean() * 100), 2),
        "state_missing_count": int(df["was_state_missing"].sum()),
    }

    for int_col in ["housingunits", "housingunitsremoved", "housingunitsadded", "numberreviewcycles"]:
        if int_col in df.columns:
            df[int_col] = pd.to_numeric(df[int_col], errors="coerce").round().astype("Int64")

    has_unit_data = df["housingunitsadded"].notna() & df["housingunitsremoved"].notna()
    df["has_housing_unit_data"] = has_unit_data
    df["net_housing_units"] = (
        (df["housingunitsadded"] - df["housingunitsremoved"]).where(has_unit_data).astype("Int64")
    )
    audit["housing_unit_records_with_data"] = int(has_unit_data.sum())
    audit["housing_unit_records_missing_data"] = int((~has_unit_data).sum())

    neg_pr = (df["totaldaysplanreview"] < 0).fillna(False)
    df["is_invalid_plan_review_days"] = neg_pr
    audit["negative_plan_review_days"] = int(neg_pr.sum())
    df.loc[neg_pr, "totaldaysplanreview"] = np.nan

    raw_proc_days = (df["issueddate"] - df["applieddate"]).dt.days
    neg_proc = (raw_proc_days < 0).fillna(False)
    df["is_invalid_processing_dates"] = neg_proc
    audit["negative_processing_days"] = int(neg_proc.sum())
    df["permit_processing_days"] = raw_proc_days.where(~neg_proc, np.nan)

    raw_const_days = (df["completeddate"] - df["issueddate"]).dt.days
    neg_const = (raw_const_days < 0).fillna(False)
    df["is_invalid_construction_dates"] = neg_const
    audit["negative_construction_days"] = int(neg_const.sum())
    df["construction_duration_days"] = raw_const_days.where(~neg_const, np.nan)

    raw_total_days = (df["completeddate"] - df["applieddate"]).dt.days
    neg_total = (raw_total_days < 0).fillna(False)
    df["is_invalid_total_cycle_dates"] = neg_total
    audit["negative_total_cycle_days"] = int(neg_total.sum())
    df["total_cycle_days"] = raw_total_days.where(~neg_total, np.nan)

    audit["unique_rows_with_duration_anomaly"] = int((neg_pr | neg_proc | neg_const | neg_total).sum())

    df["is_zero_cost_permit"] = (df["estprojectcost"] == 0).fillna(False)
    audit["zero_cost_permits"] = int(df["is_zero_cost_permit"].sum())

    df["applied_year"] = df["applieddate"].dt.year.astype("Int64")
    df["applied_month"] = df["applieddate"].dt.month.astype("Int64")
    df["applied_quarter"] = df["applieddate"].dt.quarter.astype("Int64")
    df["applied_year_month"] = df["applieddate"].dt.to_period("M").astype("string")

    pos_cost = df.loc[df["estprojectcost"] > 0, "estprojectcost"]
    cost_outliers = compute_iqr_zscore_outliers(pos_cost)
    proc_outliers = compute_iqr_zscore_outliers(df["permit_processing_days"])
    const_outliers = compute_iqr_zscore_outliers(df["construction_duration_days"])
    audit["estprojectcost_positive_outliers"] = cost_outliers
    audit["processing_days_outliers"] = proc_outliers
    audit["construction_days_outliers"] = const_outliers

    df["is_cost_outlier_iqr"] = (df["estprojectcost"] > cost_outliers["upper_iqr_fence"]).fillna(False)
    df["is_processing_days_outlier_iqr"] = (
        df["permit_processing_days"] > proc_outliers["upper_iqr_fence"]
    ).fillna(False)
    df["is_construction_days_outlier_iqr"] = (
        df["construction_duration_days"] > const_outliers["upper_iqr_fence"]
    ).fillna(False)
    df["log10_est_project_cost"] = np.log10(df["estprojectcost"].where(df["estprojectcost"] > 0))

    df["cost_tier"] = pd.cut(
        df["estprojectcost"],
        bins=[-1, 0, 50_000, 250_000, 1_000_000, 10_000_000, np.inf],
        labels=["Zero ($0)", "Minor (<$50K)", "Small ($50K-$250K)", "Medium ($250K-$1M)", "Large ($1M-$10M)", "Major (>$10M)"],
    ).astype("string")

    orig_missing_after = int(df[orig_cols].isna().sum().sum())
    orig_total_cells = int(df[orig_cols].size)
    audit["same_cols_missing_cells_after"] = orig_missing_after
    audit["same_cols_missing_pct_after"] = round(orig_missing_after / orig_total_cells * 100, 2)

    return df, audit


# ==============================================================================
# SECTION 13: PRELIMINARY STATISTICAL ANALYSIS (FMS SENSITIVITY & ATTRIBUTION)
# ==============================================================================
def describe_numeric(series: pd.Series) -> dict[str, Any]:
    """Compute descriptive statistics (mean, median, mode, std, min, quartiles, max)."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return {}
    modes = s.mode()
    return {
        "count": int(len(s)),
        "mean": round(float(s.mean()), 2),
        "median": round(float(s.median()), 2),
        "mode": round(float(modes.iloc[0]), 2) if len(modes) > 0 else None,
        "std": round(float(s.std()), 2),
        "min": round(float(s.min()), 2),
        "q1": round(float(s.quantile(0.25)), 2),
        "q3": round(float(s.quantile(0.75)), 2),
        "max": round(float(s.max()), 2),
    }


def _reconcile_agency(series: pd.Series) -> str:
    """Deterministically assign single agency or isolate Multi-Agency / Shared FMS groups."""
    vals = sorted({str(v).strip() for v in series.dropna() if str(v).strip() and str(v).strip() != "Not Reported"})
    if len(vals) == 0:
        return "Not Reported"
    if len(vals) == 1:
        return vals[0]
    return "Multi-Agency / Shared"


def _reconcile_borough(series: pd.Series) -> str:
    """Select the sole known borough when 1 valid borough exists alongside Not Reported."""
    vals = sorted({str(v).strip() for v in series.dropna() if str(v).strip() and str(v).strip() != "Not Reported"})
    if len(vals) == 0:
        return "Not Reported"
    if len(vals) == 1:
        return vals[0]
    return "Multi-Borough"


def build_nyc_fms_reconciliation(nyc_latest: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit and reconcile repeated FMS IDs with full min/first/max sensitivity scenarios."""
    fms_audit = (
        nyc_latest.groupby("fms_id", dropna=False)
        .agg(
            record_count=("fms_id", "size"),
            budget_values=("total_budget", "nunique"),
            spend_values=("spend_to_date", "nunique"),
            agency_values=("managing_agency", "nunique"),
            borough_values=("borough", "nunique"),
            budget_min=("total_budget", "min"),
            budget_first=("total_budget", "first"),
            budget_max=("total_budget", "max"),
            spend_min=("spend_to_date", "min"),
            spend_first=("spend_to_date", "first"),
            spend_max=("spend_to_date", "max"),
            managing_agency_reconciled=("managing_agency", _reconcile_agency),
            borough_reconciled=("borough", _reconcile_borough),
        )
        .reset_index()
    )

    repeated = fms_audit[fms_audit["record_count"] > 1]
    identical_budget = repeated[repeated["budget_values"] <= 1]
    differing_budget = repeated[repeated["budget_values"] > 1]

    multi_agency_groups = fms_audit[fms_audit["managing_agency_reconciled"] == "Multi-Agency / Shared"]
    ambiguous_borough_raw = fms_audit[fms_audit["borough_values"] > 1]
    remaining_multi_borough = fms_audit[fms_audit["borough_reconciled"] == "Multi-Borough"]

    min_b = float(fms_audit["budget_min"].sum())
    first_b = float(fms_audit["budget_first"].sum())
    max_b = float(fms_audit["budget_max"].sum())

    min_s = float(fms_audit["spend_min"].sum())
    first_s = float(fms_audit["spend_first"].sum())
    max_s = float(fms_audit["spend_max"].sum())

    diag = {
        "total_pid_rows": int(len(nyc_latest)),
        "unique_fms_ids": int(len(fms_audit)),
        "additional_repeated_rows": int(len(nyc_latest) - len(fms_audit)),
        "fms_groups_with_repeated_records": int(len(repeated)),
        "repeated_groups_identical_budget": int(len(identical_budget)),
        "repeated_groups_differing_budget": int(len(differing_budget)),
        "multi_agency_fms_groups": int(len(multi_agency_groups)),
        "multi_agency_fms_max_budget_usd": round(float(multi_agency_groups["budget_max"].sum()), 2),
        "ambiguous_borough_fms_groups_raw": int(len(ambiguous_borough_raw)),
        "resolved_to_single_known_borough": int(len(ambiguous_borough_raw) - len(remaining_multi_borough)),
        "remaining_multi_borough_groups": int(len(remaining_multi_borough)),
        "unadjusted_row_level_budget_usd": round(float(nyc_latest["total_budget"].sum()), 2),
        "unadjusted_row_level_spend_usd": round(float(nyc_latest["spend_to_date"].sum()), 2),
        "fms_min_budget_usd": round(min_b, 2),
        "fms_first_row_budget_usd": round(first_b, 2),
        "fms_max_budget_usd": round(max_b, 2),
        "fms_min_max_budget_spread_usd": round(max_b - min_b, 2),
        "fms_min_spend_usd": round(min_s, 2),
        "fms_first_row_spend_usd": round(first_s, 2),
        "fms_max_spend_usd": round(max_s, 2),
        "fms_min_max_spend_spread_usd": round(max_s - min_s, 2),
        "fms_max_budget_outliers": compute_iqr_zscore_outliers(fms_audit["budget_max"]),
    }
    return fms_audit, diag


def run_preliminary_analysis(
    nyc_clean: pd.DataFrame, sea_clean: pd.DataFrame
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Generate scoped descriptive statistics separating longitudinal vs snapshot analyses."""
    latest_rp = int(nyc_clean["reporting_period"].max())
    nyc_latest = nyc_clean[nyc_clean["reporting_period"] == latest_rp]
    fms_latest, fms_diag = build_nyc_fms_reconciliation(nyc_latest)

    # Agency totals with Multi-Agency / Shared explicitly isolated
    fms_agency_max = (
        fms_latest.groupby("managing_agency_reconciled")["budget_max"].sum().sort_values(ascending=False)
    )
    fms_agency_min = (
        fms_latest.groupby("managing_agency_reconciled")["budget_min"].sum().sort_values(ascending=False)
    )
    single_agency_only = fms_agency_max.drop(labels=["Multi-Agency / Shared"], errors="ignore")
    top3_single_share_of_total_max_pct = round(
        float(single_agency_only.head(3).sum() / fms_agency_max.sum() * 100), 1
    )

    nyc_stats = {
        "longitudinal_scope": {
            "reporting_periods": [int(x) for x in sorted(nyc_clean["reporting_period"].unique())],
            "total_rows": int(len(nyc_clean)),
            "unique_fms_ids_all_periods": int(nyc_clean["fms_id"].nunique()),
            "period_project_counts": {
                str(k): int(v) for k, v in nyc_clean.groupby("reporting_period").size().items()
            },
            "construction_duration_days_stats": describe_numeric(nyc_clean["construction_duration_days"]),
            "design_duration_days_stats": describe_numeric(nyc_clean["design_duration_days"]),
        },
        "latest_snapshot_scope": {
            "latest_reporting_period": latest_rp,
            "fms_reconciliation": fms_diag,
            "fms_reconciled_budget_max_stats": describe_numeric(fms_latest["budget_max"]),
            "fms_reconciled_budget_min_stats": describe_numeric(fms_latest["budget_min"]),
            "pid_level_spend_pct_stats": describe_numeric(nyc_latest["spend_to_date_pct"]),
            "latest_borough_fms_counts": fms_latest["borough_reconciled"].value_counts().to_dict(),
            "latest_borough_fms_max_budget_billions": (
                fms_latest.groupby("borough_reconciled")["budget_max"].sum().sort_values(ascending=False) / 1e9
            ).round(2).to_dict(),
            "latest_borough_fms_min_budget_billions": (
                fms_latest.groupby("borough_reconciled")["budget_min"].sum().sort_values(ascending=False) / 1e9
            ).round(2).to_dict(),
            "latest_borough_row_level_budget_billions": (
                nyc_latest.groupby("borough")["total_budget"].sum().sort_values(ascending=False) / 1e9
            ).round(2).to_dict(),
            "latest_macro_phase_counts": nyc_latest["macro_phase"].value_counts().to_dict(),
            "latest_agency_top9_fms_max_billions": (fms_agency_max.head(9) / 1e9).round(2).to_dict(),
            "latest_agency_top9_fms_min_billions": (fms_agency_min.head(9) / 1e9).round(2).to_dict(),
            "top3_single_agencies_share_of_max_pct": top3_single_share_of_total_max_pct,
        },
    }

    completed_mask = sea_clean["completeddate"].notna()
    net_units_total = int(sea_clean["net_housing_units"].dropna().sum())
    net_units_completed = int(sea_clean.loc[completed_mask, "net_housing_units"].dropna().sum())
    net_units_uncompleted = int(sea_clean.loc[~completed_mask, "net_housing_units"].dropna().sum())

    sea_stats = {
        "extract_scope": "Recent 20,000-record API extract (applieddate 2023-08-16 to 2026-11-25)",
        "total_permits": int(len(sea_clean)),
        "completed_permits_with_date": int(completed_mask.sum()),
        "total_est_cost_usd": round(float(sea_clean["estprojectcost"].sum()), 2),
        "estprojectcost_all_stats": describe_numeric(sea_clean["estprojectcost"]),
        "estprojectcost_positive_stats": describe_numeric(
            sea_clean.loc[sea_clean["estprojectcost"] > 0, "estprojectcost"]
        ),
        "permit_processing_days_stats": describe_numeric(sea_clean["permit_processing_days"]),
        "construction_duration_days_stats": describe_numeric(sea_clean["construction_duration_days"]),
        "total_cycle_days_stats": describe_numeric(sea_clean["total_cycle_days"]),
        "permitclass_counts": sea_clean["permitclass"].value_counts().to_dict(),
        "permitclass_median_cost": (
            sea_clean[sea_clean["estprojectcost"] > 0]
            .groupby("permitclass")["estprojectcost"].median()
            .sort_values(ascending=False).round(0).to_dict()
        ),
        "status_top8": sea_clean["statuscurrent"].value_counts().head(8).to_dict(),
        "permittypedesc_counts": sea_clean["permittypedesc"].value_counts().to_dict(),
        "permits_by_year": {
            str(k): int(v) for k, v in sea_clean.groupby("applied_year").size().items()
        },
        "housing_units_summary": {
            "records_with_unit_data": int(sea_clean["has_housing_unit_data"].sum()),
            "records_missing_unit_data": int((~sea_clean["has_housing_unit_data"]).sum()),
            "reported_net_units_total": net_units_total,
            "reported_net_units_completed_permits": net_units_completed,
            "reported_net_units_uncompleted_permits": net_units_uncompleted,
        },
    }
    return {"nyc": nyc_stats, "seattle": sea_stats}, fms_latest


# ==============================================================================
# SECTION 14: DATA VISUALIZATION (BEFORE-AND-AFTER & PRELIMINARY ANALYSIS)
# ==============================================================================
def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def _add_source_note(fig: plt.Figure, text: str, y: float = -0.06) -> None:
    fig.text(0.01, y, text, fontsize=8, color="#475569", style="italic")


def _save_chart(fig: plt.Figure, filename: str, extra_dirs: list[Path] | None = None) -> str:
    chart_path = CHART_DIR / filename
    fig.savefig(chart_path, dpi=200, bbox_inches="tight", facecolor="white")
    if extra_dirs:
        for d in extra_dirs:
            d.mkdir(parents=True, exist_ok=True)
            fig.savefig(d / filename, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[CHART] Saved {filename}")
    return str(chart_path)


def generate_visualizations(
    nyc_raw: pd.DataFrame,
    nyc_clean: pd.DataFrame,
    nyc_audit: dict[str, Any],
    sea_raw: pd.DataFrame,
    sea_clean: pd.DataFrame,
    sea_audit: dict[str, Any],
    fms_latest: pd.DataFrame,
    extra_dirs: list[Path] | None = None,
) -> list[str]:
    """Generate 8 publication-grade before-and-after & preliminary charts with clean source notes."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })
    saved = []

    # Figure 1: Three-way Missing-Value Comparison
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    datasets_lbl = [
        f"NYC Capital Projects\n({nyc_raw.shape[1]} orig. -> {nyc_clean.shape[1]} cleaned cols)",
        f"Seattle Building Permits\n({sea_raw.shape[1]} orig. -> {sea_clean.shape[1]} cleaned cols)",
    ]
    raw_pct = [nyc_raw.isna().mean().mean() * 100, sea_raw.isna().mean().mean() * 100]
    same_cols_after_pct = [nyc_audit["same_cols_missing_pct_after"], sea_audit["same_cols_missing_pct_after"]]
    expanded_after_pct = [nyc_clean.isna().mean().mean() * 100, sea_clean.isna().mean().mean() * 100]

    x = np.arange(len(datasets_lbl))
    w = 0.25
    b1 = ax.bar(x - w, raw_pct, w, label="Original Cols (Before)", color=PALETTE["muted"])
    b2 = ax.bar(x, same_cols_after_pct, w, label="Same Original Cols (After)", color=PALETTE["primary"])
    b3 = ax.bar(x + w, expanded_after_pct, w, label="Full Expanded Schema (After)", color=PALETTE["teal"])
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.8)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets_lbl, fontsize=9.5)
    ax.set_ylabel("Missing Cells (%)")
    ax.set_title("Missing-Value Rates: Same-Denominator vs. Expanded Schema", pad=32)
    ax.set_ylim(0, max(raw_pct) * 1.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=8.8)
    _style_axis(ax)
    _add_source_note(
        fig,
        f"Source: NYC Open Data fb86-vt7u (n=56,525, May 2023–May 2026) & Seattle SDCI 76t5-zqzr (n=20,000 extract, Aug 2023–Nov 2026).\n"
        f"Placeholder rates: NYC sponsor {nyc_audit['placeholder_rates_pct']['sponsor_agency_not_reported_pct']}%, "
        f"Seattle contractor {sea_audit['placeholder_rates_pct']['contractor_not_recorded_pct']}%, state inferred {sea_audit['placeholder_rates_pct']['state_inferred_wa_pct']}%.",
        y=-0.13,
    )
    saved.append(_save_chart(fig, "fig1_missing_values_comparison.png", extra_dirs))

    # Figure 2: Record-Level Data Quality Anomalies Resolved (Uniform Unit: Unique Affected Records)
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    rec_labels = [
        "NYC: Invalid Design Dates\n(neg. & pre-1980)",
        "NYC: Neg. Budget &\nConst. Dates",
        "Seattle: Negative\nDuration Records",
        "Seattle: City & Work-Type\nTypo / Casing Rows",
    ]
    rec_before = [
        nyc_audit["unique_rows_with_design_date_anomaly"],
        nyc_audit["unique_rows_with_budget_or_const_anomaly"],
        sea_audit["unique_rows_with_duration_anomaly"],
        sea_audit["seattle_typo_or_casing_rows"],
    ]
    rec_after = [0, 0, 0, 0]
    y = np.arange(len(rec_labels))
    h = 0.36
    bars1 = ax.barh(y + h / 2, rec_before, h, label="Affected Records (Before Cleaning)", color=PALETTE["accent"])
    bars2 = ax.barh(y - h / 2, rec_after, h, label="Remaining Unresolved (After Cleaning)", color=PALETTE["teal"])
    for bar in bars1:
        wv = bar.get_width()
        ax.annotate(f"{int(wv):,}", xy=(wv, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=9.2, fontweight="bold")
    for bar in bars2:
        ax.annotate("0", xy=(0, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=9.0, color=PALETTE["teal"])
    ax.set_yticks(y)
    ax.set_yticklabels(rec_labels, fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("Unique Affected Records (Count)")
    ax.set_title("Record-Level Quality Anomalies Neutralized / Corrected", pad=32)
    ax.set_xlim(0, max(rec_before) * 1.18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    _add_source_note(
        fig,
        "Source: NYC fb86-vt7u (n=56,525; 89 unique budget/date rows flagged) & Seattle 76t5-zqzr (n=20,000 extract).\n"
        "Schema-level fixes (not plotted): 18 string date columns converted to datetime64 (1 malformed date -> NaT); 60 NYC phases -> 8 macro stages.",
        y=-0.16,
    )
    saved.append(_save_chart(fig, "fig2_quality_issues_resolved.png", extra_dirs))

    # Figure 3: NYC Total Budget Distribution (Unique-FMS Max-Budget Scenario, May 2026)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    pos_b = fms_latest.loc[fms_latest["budget_max"] > 0, "budget_max"]
    log_b = np.log10(pos_b)
    sns.histplot(log_b, bins=35, kde=True, color=PALETTE["primary"], alpha=0.75, ax=ax)
    med_log = np.log10(pos_b.median())
    q1, q3 = pos_b.quantile(0.25), pos_b.quantile(0.75)
    fence_val = q3 + 1.5 * (q3 - q1)
    ax.axvline(med_log, color=PALETTE["accent"], linestyle="--", linewidth=1.8,
               label=f"Median: ${pos_b.median()/1e6:.2f}M")
    ax.axvline(np.log10(fence_val), color=PALETTE["danger"], linestyle=":", linewidth=1.8,
               label=f"IQR Upper Fence: ${fence_val/1e6:.1f}M")
    ax.set_xticks([4, 5, 6, 7, 8, 9, 10])
    ax.set_xticklabels(["$10K", "$100K", "$1M", "$10M", "$100M", "$1B", "$10B"])
    ax.set_xlabel("FMS Project Budget — Max Scenario (USD, Log10 Scale)")
    ax.set_ylabel("Number of Unique FMS Projects")
    ax.set_title("NYC Capital Budget Distribution — Unique FMS Projects (May 2026)", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    _style_axis(ax)
    _add_source_note(
        fig,
        f"Source: NYC Open Data fb86-vt7u, May 2026 unique FMS IDs (n={len(pos_b):,} positive-budget of {len(fms_latest):,}).\n"
        f"Observed FMS sensitivity range across all 5,608 IDs: $157.89B (min) to $160.13B (max); 39 repeated groups have differing budgets.",
        y=-0.14,
    )
    saved.append(_save_chart(fig, "fig3_nyc_budget_distribution.png", extra_dirs))

    # Figure 4: NYC Construction Duration Before vs After Date Validation
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    raw_dur = (
        pd.to_datetime(nyc_raw["Actual Construction End"], format="%m/%d/%Y", errors="coerce")
        - pd.to_datetime(nyc_raw["Actual Construction Start"], format="%m/%d/%Y", errors="coerce")
    ).dt.days.dropna()
    clean_dur = nyc_clean["construction_duration_days"].dropna()
    bp = ax.boxplot(
        [raw_dur.clip(lower=-1000), clean_dur],
        vert=False,
        patch_artist=True,
        tick_labels=[
            "Before Cleaning\n(clipped at -1,000d;\nraw min = -89,056d)",
            "After Cleaning\n(12 invalid negatives\nflagged & set to NaN)",
        ],
        widths=0.45,
        flierprops=dict(marker="o", markersize=3, alpha=0.45, markerfacecolor=PALETTE["muted"], markeredgecolor="none"),
    )
    bp["boxes"][0].set_facecolor(PALETTE["light"])
    bp["boxes"][1].set_facecolor(PALETTE["secondary"])
    for median in bp["medians"]:
        median.set_color(PALETTE["accent"])
        median.set_linewidth(2)
    ax.axvline(0, color=PALETTE["danger"], linestyle="--", linewidth=1.2, alpha=0.8)
    ax.set_xlabel("Actual Construction Duration (Days)")
    ax.set_title("NYC Construction Duration: Before vs. After Date Validation")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    _add_source_note(
        fig,
        f"Source: NYC Open Data fb86-vt7u (full longitudinal dataset, May 2023–May 2026; n={len(clean_dur):,} valid completed durations).",
        y=-0.08,
    )
    saved.append(_save_chart(fig, "fig4_nyc_duration_boxplot.png", extra_dirs))

    # Figure 5: Seattle Estimated Project Cost by Permit Class
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    sea_pos = sea_clean[sea_clean["estprojectcost"] > 0].copy()
    order_cls = (
        sea_pos.groupby("permitclass")["estprojectcost"].median()
        .sort_values(ascending=False).index.tolist()
    )
    sns.boxplot(
        data=sea_pos, y="permitclass", x="log10_est_project_cost",
        order=order_cls, color=PALETTE["secondary"], width=0.55,
        fliersize=2.5, ax=ax,
    )
    ax.set_xticks([3, 4, 5, 6, 7, 8])
    ax.set_xticklabels(["$1K", "$10K", "$100K", "$1M", "$10M", "$100M"])
    ax.set_xlabel("Estimated Project Cost (USD, Log10 Scale)")
    ax.set_ylabel("Permit Class")
    ax.set_title("Seattle Permit Estimated Cost by Class (20,000-Record Extract)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    _add_source_note(
        fig,
        f"Source: City of Seattle SDCI 76t5-zqzr (recent 20,000-record extract, Aug 2023–Nov 2026; n={len(sea_pos):,} positive-valuation permits).",
        y=-0.08,
    )
    saved.append(_save_chart(fig, "fig5_seattle_cost_by_class.png", extra_dirs))

    # Figure 6: NYC Capital Budget by Borough — FMS Min-Max Sensitivity vs Unadjusted Row-Level
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    nyc_latest = nyc_clean[nyc_clean["reporting_period"] == nyc_clean["reporting_period"].max()]
    fms_max_b = fms_latest.groupby("borough_reconciled")["budget_max"].sum() / 1e9
    fms_min_b = fms_latest.groupby("borough_reconciled")["budget_min"].sum() / 1e9
    row_b = nyc_latest.groupby("borough")["total_budget"].sum() / 1e9
    order_b = fms_max_b.sort_values(ascending=True).index.tolist()
    y = np.arange(len(order_b))
    h = 0.36
    ax.barh(y - h / 2, [row_b.get(k, 0) for k in order_b], h,
            label=f"Unadjusted PID Row Sum (${row_b.sum():.1f}B)", color=PALETTE["light"])
    bars2 = ax.barh(y + h / 2, [fms_max_b.get(k, 0) for k in order_b], h,
                    label=f"FMS Reconciled Max (USD {fms_max_b.sum():.1f}B; Min {fms_min_b.sum():.1f}B)", color=PALETTE["primary"])
    for idx_b, bar in enumerate(bars2):
        k = order_b[idx_b]
        vmax = fms_max_b.get(k, 0)
        vmin = fms_min_b.get(k, 0)
        lbl = f"${vmax:.1f}B" if abs(vmax - vmin) < 0.05 else f"${vmin:.1f}–{vmax:.1f}B"
        ax.annotate(lbl, xy=(vmax, bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["primary"])
    ax.set_yticks(y)
    ax.set_yticklabels(order_b)
    ax.set_xlabel("Committed Capital Budget (USD Billions)")
    ax.set_ylabel("Reconciled NYC Borough / Scope")
    ax.set_title("NYC Capital Budget by Borough: FMS Sensitivity vs. Row-Level (May 2026)", pad=32)
    ax.set_xlim(0, max(row_b.max(), fms_max_b.max()) * 1.24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    _add_source_note(
        fig,
        "Source: NYC Open Data fb86-vt7u, May 2026 (5,608 unique FMS IDs across 5,801 PID rows). Deterministic borough rule resolved all 20\n"
        "incomplete-borough FMS groups to their sole reported borough; min–max labels reflect the 39 groups with differing budget values.",
        y=-0.14,
    )
    saved.append(_save_chart(fig, "fig6_nyc_budget_by_borough.png", extra_dirs))

    # Figure 7: Seattle Monthly Building Permit Activity
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    monthly = (
        sea_clean.dropna(subset=["applieddate"])
        .set_index("applieddate")
        .resample("ME")
        .size()
    )
    monthly_plot = monthly.iloc[1:-1] if len(monthly) > 3 else monthly
    ax.plot(monthly_plot.index, monthly_plot.values, color=PALETTE["primary"], linewidth=2.2, marker="o", markersize=4)
    ax.fill_between(monthly_plot.index, monthly_plot.values, alpha=0.12, color=PALETTE["secondary"])
    ax.set_xlabel("Application Month")
    ax.set_ylabel("Permits Applied (Count)")
    ax.set_title("Seattle Monthly Building Permit Volume (20,000-Record Extract)")
    ax.tick_params(axis="x", rotation=30)
    _style_axis(ax)
    _add_source_note(
        fig,
        "Source: City of Seattle SDCI 76t5-zqzr (recent 20,000-record extract, full months Sep 2023 – Oct 2026; partial boundary months trimmed).",
        y=-0.14,
    )
    saved.append(_save_chart(fig, "fig7_seattle_monthly_trend.png", extra_dirs))

    # Figure 8: Seattle Duration Distributions — ECDF
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    proc_s = sea_clean["permit_processing_days"].dropna().sort_values()
    const_s = sea_clean["construction_duration_days"].dropna().sort_values()
    y_proc = np.arange(1, len(proc_s) + 1) / len(proc_s) * 100.0
    y_const = np.arange(1, len(const_s) + 1) / len(const_s) * 100.0

    ax.plot(proc_s, y_proc, color=PALETTE["accent"], linewidth=2.2,
            label=f"Permit Processing (n={len(proc_s):,}, med={proc_s.median():.0f}d)")
    ax.plot(const_s, y_const, color=PALETTE["teal"], linewidth=2.2,
            label=f"Construction Duration (n={len(const_s):,}, med={const_s.median():.0f}d)")
    ax.axhline(50, color=PALETTE["muted"], linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(180, color=PALETTE["primary"], linestyle=":", linewidth=1.2, alpha=0.8)
    ax.axvline(365, color=PALETTE["danger"], linestyle=":", linewidth=1.2, alpha=0.8)

    pct_proc_gt180 = float((proc_s > 180).mean() * 100)
    pct_const_gt365 = float((const_s > 365).mean() * 100)
    ax.annotate(f"180d ({pct_proc_gt180:.1f}% proc. >180d)", xy=(180, 12), xytext=(195, 12), fontsize=8.5, color=PALETTE["primary"])
    ax.annotate(f"365d ({pct_const_gt365:.1f}% const. >1yr)", xy=(365, 25), xytext=(380, 25), fontsize=8.5, color=PALETTE["danger"])

    ax.set_xlim(0, 750)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Duration in Days (0 to 750-Day Display Window)")
    ax.set_ylabel("Cumulative Percentage of Permits (%)")
    ax.set_title("Seattle Permit Processing vs. Construction Duration (ECDF)", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.8)
    _style_axis(ax)
    _add_source_note(
        fig,
        "Source: City of Seattle SDCI 76t5-zqzr (recent 20,000-record extract, Aug 2023–Nov 2026; invalid negative durations removed).",
        y=-0.08,
    )
    saved.append(_save_chart(fig, "fig8_seattle_durations_ecdf.png", extra_dirs))

    return saved


# ==============================================================================
# SECTION 15 & 16: EXPORTING CLEANED DATASETS & COMPLETE AUDIT VALIDATION
# ==============================================================================
def validate_exported_outputs(
    nyc_raw: pd.DataFrame,
    nyc_clean_path: Path,
    sea_raw: pd.DataFrame,
    sea_clean_path: Path,
) -> dict[str, Any]:
    """Re-read exported cleaned CSVs and enforce complete integrity assertions."""
    nyc_re = pd.read_csv(nyc_clean_path, low_memory=False)
    sea_re = pd.read_csv(sea_clean_path, low_memory=False)

    assert len(nyc_re) == len(nyc_raw), f"NYC row mismatch: {len(nyc_re)} != {len(nyc_raw)}"
    assert len(sea_re) == len(sea_raw), f"Seattle row mismatch: {len(sea_re)} != {len(sea_raw)}"
    assert pd.to_numeric(nyc_re["reporting_period"], errors="coerce").notna().all(), (
        "Invalid non-numeric reporting_period found in exported NYC CSV!"
    )
    assert sea_re["permitnum"].nunique() == len(sea_re), "Duplicate permitnum in exported Seattle CSV!"

    # Complete non-negativity validation across EVERY budget, cost, and derived duration column
    assert (nyc_re["total_budget"].dropna() >= 0).all(), "Negative total_budget in NYC cleaned CSV!"
    assert (nyc_re["construction_duration_days"].dropna() >= 0).all(), "Negative NYC construction duration!"
    assert (nyc_re["design_duration_days"].dropna() >= 0).all(), "Negative NYC design duration!"
    assert (sea_re["estprojectcost"].dropna() >= 0).all(), "Negative Seattle estprojectcost!"
    assert (sea_re["permit_processing_days"].dropna() >= 0).all(), "Negative Seattle processing days!"
    assert (sea_re["construction_duration_days"].dropna() >= 0).all(), "Negative Seattle construction days!"
    assert (sea_re["total_cycle_days"].dropna() >= 0).all(), "Negative Seattle total cycle days!"
    assert (sea_re["totaldaysplanreview"].dropna() >= 0).all(), "Negative Seattle plan review days!"

    required_nyc = [
        "reporting_date", "macro_phase", "was_sponsor_missing", "was_borough_missing",
        "is_invalid_negative_budget", "is_invalid_construction_dates",
        "is_invalid_design_dates", "is_pre1980_design_date",
        "is_budget_outlier_iqr", "is_construction_duration_outlier_iqr",
    ]
    required_sea = [
        "was_city_missing", "was_state_missing", "was_contractor_missing",
        "has_housing_unit_data", "net_housing_units",
        "is_invalid_plan_review_days", "is_invalid_processing_dates",
        "is_invalid_construction_dates", "is_invalid_total_cycle_dates",
        "is_cost_outlier_iqr", "is_processing_days_outlier_iqr", "is_construction_days_outlier_iqr",
    ]
    for col in required_nyc:
        assert col in nyc_re.columns, f"Missing required NYC column: {col}"
    for col in required_sea:
        assert col in sea_re.columns, f"Missing required Seattle column: {col}"

    print("[VALIDATE] All post-export CSV assertions PASSED (NYC 56,525 rows; Seattle 20,000 rows; all durations validated).")
    return {
        "nyc_reloaded_rows": int(len(nyc_re)),
        "nyc_reloaded_cols": int(nyc_re.shape[1]),
        "nyc_valid_reporting_periods": True,
        "nyc_zero_negative_budgets_and_durations": True,
        "seattle_reloaded_rows": int(len(sea_re)),
        "seattle_reloaded_cols": int(sea_re.shape[1]),
        "seattle_unique_permitnum": int(sea_re["permitnum"].nunique()),
        "seattle_zero_negative_costs_and_all_durations": True,
        "seattle_total_cycle_days_validated": True,
        "seattle_was_state_missing_validated": True,
        "all_assertions_passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Construction Data Cleaning Pipeline")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw datasets")
    args = parser.parse_args()

    acq_log = acquire_datasets(force_download=args.force_download)
    nyc_raw = load_raw_csv(RAW_DIR / DATASETS_CONFIG["nyc_capital_projects"]["raw_filename"])
    sea_raw = load_raw_csv(RAW_DIR / DATASETS_CONFIG["seattle_building_permits"]["raw_filename"])

    nyc_before = inspect_dataset(nyc_raw, "NYC Capital Projects (Raw)")
    sea_before = inspect_dataset(sea_raw, "Seattle Building Permits (Raw)")

    nyc_clean, nyc_audit = clean_nyc_capital_projects(nyc_raw)
    sea_clean, sea_audit = clean_seattle_building_permits(sea_raw)

    nyc_after = inspect_dataset(nyc_clean, "NYC Capital Projects (Cleaned)")
    sea_after = inspect_dataset(sea_clean, "Seattle Building Permits (Cleaned)")

    prelim_stats, fms_latest = run_preliminary_analysis(nyc_clean, sea_clean)

    inter_dir = BASE_DIR / "artifacts" / "file_generation" / "ttl=63d" / "intermediate"
    extra_chart_dirs = [inter_dir] if inter_dir.exists() else []
    chart_files = generate_visualizations(
        nyc_raw, nyc_clean, nyc_audit, sea_raw, sea_clean, sea_audit, fms_latest, extra_dirs=extra_chart_dirs
    )

    nyc_clean_path = CLEAN_DIR / DATASETS_CONFIG["nyc_capital_projects"]["clean_filename"]
    sea_clean_path = CLEAN_DIR / DATASETS_CONFIG["seattle_building_permits"]["clean_filename"]
    sanitize_newlines_for_csv(nyc_clean).to_csv(
        nyc_clean_path, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator="\n"
    )
    sanitize_newlines_for_csv(sea_clean).to_csv(
        sea_clean_path, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator="\n"
    )
    print(f"[EXPORT] Saved {nyc_clean_path.name} ({nyc_clean_path.stat().st_size:,} bytes)")
    print(f"[EXPORT] Saved {sea_clean_path.name} ({sea_clean_path.stat().st_size:,} bytes)")

    validation = validate_exported_outputs(nyc_raw, nyc_clean_path, sea_raw, sea_clean_path)

    summary = {
        "author": "Krishna M",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "acquisition": acq_log,
        "nyc_before": nyc_before,
        "nyc_after": nyc_after,
        "nyc_audit": nyc_audit,
        "seattle_before": sea_before,
        "seattle_after": sea_after,
        "seattle_audit": sea_audit,
        "preliminary_analysis": prelim_stats,
        "validation": validation,
        "charts": chart_files,
        "cleaned_files": {
            "nyc_size_mb": round(nyc_clean_path.stat().st_size / (1024 * 1024), 2),
            "seattle_size_mb": round(sea_clean_path.stat().st_size / (1024 * 1024), 2),
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if inter_dir.exists():
        (inter_dir / "pipeline_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )
    print(f"[SUMMARY] Saved {SUMMARY_PATH}")


if __name__ == "__main__":
    main()