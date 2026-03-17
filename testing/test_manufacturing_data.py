from pathlib import Path

import numpy as np
import pandas as pd
import pytest


DATASET_PATH = Path(__file__).resolve().parents[1] / "data" /"cleaned_manufacturing_data.csv"

VALID_DEFECT_VALUES = {"OK", "Repair", "Reject"}
VALID_SHIFTS = {"Morning", "Evening", "Night"}
VALID_LINES = {"GA-1", "GA-2"}
VALID_STATIONS = {f"STN-0{i}" for i in range(1, 8)}
PART_NO_PATTERN = r"^\d{3}-[A-Z]{3}$"
TOOL_ID_PATTERN = r"^TL-\d{3}$"


def transform_df(df: pd.DataFrame) -> pd.DataFrame:
    required_defaults = {
        "Event_ID": np.nan,
        "Line": "Unknown",
        "Station": "Unknown",
        "TS": pd.NaT,
        "Part_No": "",
        "BOM_Version": "Unknown",
        "Torque": np.nan,
        "Temp": np.nan,
        "Pressure": np.nan,
        "Cycle_Time": np.nan,
        "Defect": "Unknown",
        "Inspection_Source": "Unknown",
        "Tool_ID": "",
        "Supplier": "Unknown",
        "VIN": "",
        "WO": "",
        "Rework_Flag": False,
        "Scrap_Reason": "Unknown",
        "Calibration_Factor": np.nan,
        "Shift": "Unknown",
        "Part_Format_Valid": False,
        "Part_In_BOM": False,
        "Temp_C": np.nan,
        "Is_Duplicate": False,
        "Shift_Derived": "Unknown",
        "Torque_Nm": np.nan,
        "Pressure_Bar": np.nan,
        "Torque_Anomaly": False,
        "Temp_Anomaly": False,
        "Pressure_Anomaly": False,
        "Cycle_Anomaly": False,
        "Sensor_Anomaly": False,
        "Inspection_Source_Clean": "Unknown",
        "Tool_ID_Clean": "",
        "Tool_Number": np.nan,
        "Tool_ID_Valid": False,
        "Tool_Type": "Unknown",
        "Calibration_Status": "Unknown",
        "Tool_Master_Match": False,
        "Effective_Date": pd.NaT,
        "BOM_Valid": False,
    }

    out = df.copy()

    for col, default in required_defaults.items():
        if col not in out.columns:
            out[col] = default

    # Parse timestamps
    for col in ["TS", "Effective_Date"]:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")

    # Coerce numeric columns
    for col in [
        "Torque", "Temp", "Pressure", "Cycle_Time",
        "Calibration_Factor", "Temp_C", "Torque_Nm",
        "Pressure_Bar", "Tool_Number",
    ]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Coerce boolean columns
    for col in [
        "Rework_Flag", "Part_Format_Valid", "Part_In_BOM", "Is_Duplicate",
        "Torque_Anomaly", "Temp_Anomaly", "Pressure_Anomaly", "Cycle_Anomaly",
        "Sensor_Anomaly", "Tool_ID_Valid", "Tool_Master_Match", "BOM_Valid",
    ]:
        if col in out.columns:
            out[col] = out[col].astype(bool)

    # Derived: is_defective — any non-OK outcome
    out["is_defective"] = out["Defect"].isin(["Repair", "Reject"])

    # Derived: needs_rework — flagged for rework or defect is Repair
    out["needs_rework"] = out["Rework_Flag"] | out["Defect"].eq("Repair")

    # Derived: any_anomaly — mirrors Sensor_Anomaly logic
    out["any_anomaly"] = (
        out["Torque_Anomaly"]
        | out["Temp_Anomaly"]
        | out["Pressure_Anomaly"]
        | out["Cycle_Anomaly"]
    )

    # Derived: shift_hour_block for downstream bucketing
    out["event_date"] = out["TS"].dt.date
    out["event_hour"] = out["TS"].dt.hour

    # Derived: tool_number_extracted from Tool_ID string (e.g. TL-018 → 18)
    out["tool_number_extracted"] = (
        out["Tool_ID_Clean"]
        .str.extract(r"TL-0*(\d+)", expand=False)
        .astype(float)
    )

    return out


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def source_df():
    assert DATASET_PATH.exists(), f"Dataset not found: {DATASET_PATH}"
    df = pd.read_csv(DATASET_PATH)
    assert len(df) > 0, "Dataset is empty"
    return df


@pytest.fixture(scope="module")
def transformed(source_df):
    return transform_df(source_df)


# ---------------------------------------------------------------------------
# 1. Dataset loading & schema
# ---------------------------------------------------------------------------

def test_dataset_loads(source_df):
    assert len(source_df) > 0
    assert "Event_ID" in source_df.columns


def test_required_columns_present(source_df):
    expected = [
        "Event_ID", "Line", "Station", "TS", "Part_No", "BOM_Version",
        "Torque", "Temp", "Pressure", "Cycle_Time", "Defect",
        "Inspection_Source", "Tool_ID", "Supplier", "VIN", "WO",
        "Rework_Flag", "Shift", "Calibration_Factor", "Temp_C",
        "Torque_Nm", "Pressure_Bar", "Sensor_Anomaly", "BOM_Valid",
    ]
    missing = [c for c in expected if c not in source_df.columns]
    assert missing == [], f"Missing columns: {missing}"


def test_no_fully_empty_rows(source_df):
    fully_empty = source_df.isnull().all(axis=1).sum()
    assert fully_empty == 0, f"{fully_empty} completely empty rows found"


# ---------------------------------------------------------------------------
# 2. Type coercions
# ---------------------------------------------------------------------------

def test_timestamp_coercion(transformed):
    assert pd.api.types.is_datetime64_any_dtype(transformed["TS"])
    assert pd.api.types.is_datetime64_any_dtype(transformed["Effective_Date"])


def test_numeric_coercions(transformed):
    for col in ["Torque", "Temp", "Pressure", "Cycle_Time",
                "Calibration_Factor", "Torque_Nm", "Pressure_Bar", "Temp_C"]:
        assert pd.api.types.is_numeric_dtype(transformed[col]), f"{col} is not numeric"


def test_boolean_coercions(transformed):
    for col in [
        "Rework_Flag", "Part_Format_Valid", "Part_In_BOM", "Is_Duplicate",
        "Torque_Anomaly", "Temp_Anomaly", "Pressure_Anomaly", "Cycle_Anomaly",
        "Sensor_Anomaly", "Tool_ID_Valid", "Tool_Master_Match", "BOM_Valid",
    ]:
        assert pd.api.types.is_bool_dtype(transformed[col]), f"{col} is not boolean"


# ---------------------------------------------------------------------------
# 3. Derived columns added by transform_df
# ---------------------------------------------------------------------------

def test_derived_columns_exist(transformed):
    for col in ["is_defective", "needs_rework", "any_anomaly",
                "event_date", "event_hour", "tool_number_extracted"]:
        assert col in transformed.columns, f"Missing derived column: {col}"


def test_is_defective_matches_defect(transformed):
    expected = transformed["Defect"].isin(["Repair", "Reject"])
    assert expected.equals(transformed["is_defective"])


def test_needs_rework_is_superset_of_rework_flag(transformed):
    # Every row with Rework_Flag=True must also have needs_rework=True
    flagged = transformed["Rework_Flag"]
    assert transformed.loc[flagged, "needs_rework"].all()


def test_any_anomaly_equals_sensor_anomaly(transformed):
    # any_anomaly must align with the pre-computed Sensor_Anomaly column
    assert transformed["any_anomaly"].equals(transformed["Sensor_Anomaly"])


def test_event_date_and_hour_derived(transformed):
    valid_ts = transformed["TS"].notna()
    assert transformed.loc[valid_ts, "event_date"].notna().all()
    assert transformed.loc[valid_ts, "event_hour"].between(0, 23).all()


def test_tool_number_extracted_matches_tool_number(transformed):
    # Where both are present they should agree
    mask = transformed["Tool_Number"].notna() & transformed["tool_number_extracted"].notna()
    subset = transformed.loc[mask]
    assert np.allclose(
        subset["Tool_Number"].to_numpy(),
        subset["tool_number_extracted"].to_numpy(),
        equal_nan=True,
    ), "tool_number_extracted does not match Tool_Number"


# ---------------------------------------------------------------------------
# 4. Domain / value constraints
# ---------------------------------------------------------------------------

def test_defect_values_are_valid(source_df):
    unexpected = set(source_df["Defect"].dropna().unique()) - VALID_DEFECT_VALUES
    assert unexpected == set(), f"Unexpected Defect values: {unexpected}"


def test_shift_values_are_valid(source_df):
    unexpected = set(source_df["Shift"].dropna().unique()) - VALID_SHIFTS
    assert unexpected == set(), f"Unexpected Shift values: {unexpected}"


def test_line_values_are_valid(source_df):
    unexpected = set(source_df["Line"].dropna().unique()) - VALID_LINES
    assert unexpected == set(), f"Unexpected Line values: {unexpected}"


def test_station_values_are_valid(source_df):
    unexpected = set(source_df["Station"].dropna().unique()) - VALID_STATIONS
    assert unexpected == set(), f"Unexpected Station values: {unexpected}"


def test_part_no_format(source_df):
    valid_mask = source_df["Part_No"].str.match(PART_NO_PATTERN, na=False)
    invalid = source_df.loc[~valid_mask & source_df["Part_No"].notna(), "Part_No"]
    assert invalid.empty, f"Malformed Part_No values found: {invalid.unique()[:5]}"


def test_tool_id_format(source_df):
    valid_mask = source_df["Tool_ID"].str.match(TOOL_ID_PATTERN, na=False)
    invalid = source_df.loc[~valid_mask & source_df["Tool_ID"].notna(), "Tool_ID"]
    assert invalid.empty, f"Malformed Tool_ID values found: {invalid.unique()[:5]}"


def test_calibration_factor_range(source_df):
    cf = source_df["Calibration_Factor"].dropna()
    assert cf.between(0.9, 1.1).all(), "Calibration_Factor values outside expected [0.9, 1.1] range"


def test_cycle_time_positive(source_df):
    ct = source_df["Cycle_Time"].dropna()
    assert (ct > 0).all(), "Non-positive Cycle_Time values found"


def test_pressure_positive(source_df):
    p = source_df["Pressure"].dropna()
    assert (p > 0).all(), "Non-positive Pressure values found"


# ---------------------------------------------------------------------------
# 5. Consistency checks between related columns
# ---------------------------------------------------------------------------

def test_torque_nm_equals_torque(source_df):
    mask = source_df["Torque"].notna() & source_df["Torque_Nm"].notna()
    assert np.allclose(
        source_df.loc[mask, "Torque"].to_numpy(),
        source_df.loc[mask, "Torque_Nm"].to_numpy(),
    ), "Torque and Torque_Nm differ for rows where both are present"


def test_temp_c_equals_temp(source_df):
    mask = source_df["Temp"].notna() & source_df["Temp_C"].notna()
    assert np.allclose(
        source_df.loc[mask, "Temp"].to_numpy(),
        source_df.loc[mask, "Temp_C"].to_numpy(),
    ), "Temp and Temp_C differ for rows where both are present"


def test_sensor_anomaly_is_union_of_anomaly_flags(source_df):
    expected = (
        source_df["Torque_Anomaly"]
        | source_df["Temp_Anomaly"]
        | source_df["Pressure_Anomaly"]
        | source_df["Cycle_Anomaly"]
    )
    assert expected.equals(source_df["Sensor_Anomaly"]), (
        "Sensor_Anomaly is not the logical OR of individual anomaly flags"
    )


def test_tool_number_matches_tool_id(source_df):
    extracted = (
        source_df["Tool_ID"]
        .str.extract(r"TL-0*(\d+)", expand=False)
        .astype(float)
    )
    mask = source_df["Tool_Number"].notna() & extracted.notna()
    assert np.allclose(
        source_df.loc[mask, "Tool_Number"].to_numpy(),
        extracted[mask].to_numpy(),
    ), "Tool_Number does not match the numeric suffix in Tool_ID"


def test_shift_derived_matches_shift(source_df):
    mask = source_df["Shift"].notna() & source_df["Shift_Derived"].notna()
    mismatches = source_df.loc[mask & (source_df["Shift"] != source_df["Shift_Derived"])]
    assert mismatches.empty, (
        f"{len(mismatches)} rows where Shift != Shift_Derived"
    )


def test_inspection_source_clean_is_normalised(source_df):
    # Clean version should be title-cased ("Human", "Automated")
    valid = {"Human", "Automated"}
    unexpected = set(source_df["Inspection_Source_Clean"].dropna().unique()) - valid
    assert unexpected == set(), f"Unexpected Inspection_Source_Clean values: {unexpected}"


# ---------------------------------------------------------------------------
# 6. Duplicate detection
# ---------------------------------------------------------------------------

def test_is_duplicate_flag_present(source_df):
    assert "Is_Duplicate" in source_df.columns
    assert source_df["Is_Duplicate"].dtype == bool or source_df["Is_Duplicate"].isin([True, False]).all()


def test_event_id_unique_for_non_duplicates(source_df):
    non_dupes = source_df[~source_df["Is_Duplicate"]]
    assert non_dupes["Event_ID"].is_unique, "Duplicate Event_IDs among non-duplicate rows"


# ---------------------------------------------------------------------------
# 7. BOM / Part validity
# ---------------------------------------------------------------------------

def test_part_format_valid_flag_aligns_with_part_no(source_df):
    valid_format = source_df["Part_No"].str.match(PART_NO_PATTERN, na=False)
    # Every row the dataset marks as valid should actually match the pattern
    marked_valid = source_df["Part_Format_Valid"]
    assert (marked_valid & ~valid_format).sum() == 0, (
        "Rows flagged Part_Format_Valid=True but Part_No doesn't match expected pattern"
    )


def test_bom_valid_requires_part_in_bom(source_df):
    # BOM_Valid=True implies Part_In_BOM=True
    bom_valid_rows = source_df[source_df["BOM_Valid"]]
    assert bom_valid_rows["Part_In_BOM"].all(), (
        "Found BOM_Valid=True rows where Part_In_BOM=False"
    )



def main_test():
    import sys
    exit_code = pytest.main([__file__, "--tb=short", "-q"])
    if exit_code != 0:
        sys.exit(int(exit_code))

if __name__ == "__main__":
    main_test()