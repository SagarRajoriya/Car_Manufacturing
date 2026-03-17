import pandas as pd
import numpy as np


# ------------------------------
# 1. Load Data
# ------------------------------
def load_data(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    return df

# ------------------------------
# 2. Clean Line and Station
# ------------------------------
def clean_line_station(df):
    df['Line'] = df['Line'].astype(str).str.strip().str.upper()
    df["Station"] = df["Station"].astype(str).str.strip().str.upper()

    df['Line'] = df['Line'].str.replace(" ", "", regex=False)
    df['Station'] = df['Station'].str.replace(" ", "", regex=False)
    return df


# ------------------------------
# 3. Clean Timestamp
# ------------------------------
def clean_timestamp(df):
    df["TS"] = df["TS"].ffill()

    df["TS"] = df["TS"].str.replace(" :", ":", regex=False)

    time = df["TS"].str.split(" ").str[1]

    hour = time.str.split(":").str[0].astype(int)
    minute = time.str.split(":").str[1].astype(int)

    hour = hour + (minute // 60)
    minute = minute % 60

    df["TS"] = df["TS"].str.split(" ").str[0] + " " + hour.astype(str).str.zfill(2) + ":" + minute.astype(str).str.zfill(2)

    df["TS"] = pd.to_datetime(df["TS"], errors="coerce", format="mixed", dayfirst=True)

    shift_map = {
        "Morning": "06:00:00",
        "Evening": "14:00:00",
        "Night": "22:00:00"
    }

    mask = df["TS"].isna()

    df.loc[mask, "TS"] = pd.to_datetime(
        "2026-03-10 " + df.loc[mask, "Shift"].map(shift_map)
    )

    return df


# ------------------------------
# 4. Normalize Part Numbers and BOM Validation
# ------------------------------
def normalize_part_numbers(df):
    df["Part_No"] = df["Part_No"].astype(str).str.strip().str.upper()

    # fix missing hyphen
    df["Part_No"] = df["Part_No"].str.replace(r'^(\d{3})([A-Z]{3})$', r'\1-\2', regex=True)

    # validate format
    df["Part_Format_Valid"] = df["Part_No"].str.match(r'^\d{3}-[A-Z]{3}$')

    bom_parts = df["Part_No"].unique()
    df["Part_In_BOM"] = df["Part_No"].isin(bom_parts)

    return df


# ------------------------------
# 5. Torque Numeric Parsing to Nm
# ------------------------------
def clean_torque(df):
    # clean torque column
    df["Torque"] = df["Torque"].astype(str).str.strip().str.upper()

    # extract numeric value
    torque_val = df["Torque"].str.extract(r'(\d+\.?\d*)')[0].astype(float)

    # detect lb-ft values
    mask = df["Torque"].str.contains("LB")

    # convert lb-ft to Nm
    torque_val.loc[mask] = torque_val.loc[mask] * 1.35582

    # replace original column with cleaned Nm values
    df["Torque"] = torque_val

    return df


# ------------------------------
# 6. Temperature Unit Parsing (C/F) to Celsius
# ------------------------------
def clean_temperature(df):
    # clean temperature column
    df["Temp"] = df["Temp"].astype(str).str.strip().str.upper()

    # extract numeric value
    temp_val = df["Temp"].str.extract(r'(\d+\.?\d*)')[0].astype(float)

    # extract unit
    temp_unit = df["Temp"].str.extract(r'([CF])')[0]

    # convert to Celsius
    df["Temp"] = temp_val
    df.loc[temp_unit == "F", "Temp_C"] = (temp_val - 32) * 5 / 9

    return df


# ------------------------------
# 7. Defect Field Normalization (None/OK/Reject/Repair)
# ------------------------------
def normalize_defects(df):
    df["Defect"] = df["Defect"].astype(str).str.strip().str.upper()

    df["Defect"] = df["Defect"].replace({
        "REP": "Repair",
        "REPAIR": "Repair",
        "REJ": "Reject",
        "REJECT": "Reject",
        "NAN": "None",
        "NONE": "None"
    })

    return df


# ------------------------------
# 8. Supplier Code Normalization
# ------------------------------
def normalize_supplier(df):
    # normalize supplier code
    df["Supplier"] = df["Supplier"].astype(str).str.strip().str.upper()

    # extract numeric part
    sup_num = df["Supplier"].str.extract(r'(\d+)')[0].astype(float)

    # create standard code
    df["Supplier"] = "SUP-" + sup_num.astype("Int64").astype(str).str.zfill(2)

    return df


# ------------------------------
# 9. VIN Format Validation and Masking
# ------------------------------
def validate_vin(df):
    # clean VIN
    df["VIN"] = df["VIN"].astype(str).str.strip().str.upper()

    # keep only valid VINs (17 characters, no I O Q)
    df = df[df["VIN"].str.match(r'^[A-HJ-NPR-Z0-9]{17}$')]

    # mask VIN for export
    df["VIN"] = df["VIN"].str[:3] + "***********" + df["VIN"].str[-3:]

    return df


# ------------------------------
# 10. Duplicate Event Dedup by (VIN, Station, TS)
# ------------------------------
def remove_duplicate_events(df):
    # identify duplicates
    df["Is_Duplicate"] = df.duplicated(subset=["VIN", "Station", "TS"], keep="first")

    # remove duplicates
    df = df[~df["Is_Duplicate"]]

    return df


# ------------------------------
# 11. Pressure Cleaning (PSI -> Bar)
# ------------------------------
def clean_pressure(df):
    # Clean pressure column
    df["Pressure"] = df["Pressure"].astype(str).str.strip().str.upper()

    # Extract numeric value
    pressure_val = df["Pressure"].str.extract(r'(\d+\.?\d*)')[0].astype(float)

    # Detect PSI values
    mask = df["Pressure"].str.contains("PSI", na=False)

    # Convert psi to bar
    pressure_val.loc[mask] = pressure_val.loc[mask] / 14.5038

    # Replace original column
    df["Pressure"] = pressure_val

    return df


# ------------------------------
# 12. Sensor Calibration Factors
# ------------------------------
def apply_sensor_calibration(df):
    # Apply calibration factor
    factor = df["Calibration_Factor"].astype(float)

    df["Torque"] = df["Torque"] * factor
    df["Temp"] = df["Temp"] * factor
    df["Pressure"] = df["Pressure"] * factor

    return df


# ------------------------------
# 13. Torque Drift Detection
# ------------------------------
def detect_torque_drift(df):
    # Detect torque drift
    if "Machine_ID" not in df.columns:
        return df

    df = df.sort_values(["Machine_ID", "TS"])

    rolling_mean = df.groupby("Machine_ID")["Torque"].rolling(50).mean().reset_index(level=0, drop=True)

    drift = rolling_mean.diff().abs() > 5

    return df


# ------------------------------
# 14. Cycle Time Plausibility (TS deltas) per Station
# ------------------------------
def validate_cycle_time(df):
    # Sort events
    df = df.sort_values(["Station", "TS"])

    # Compute time difference
    cycle_time = df.groupby("Station")["TS"].diff().dt.total_seconds()

    # Detect Implausible Times
    implausible = (cycle_time <= 0) | (cycle_time > 1800)

    # removing
    df = df.loc[~implausible]
    df = df.reset_index(drop=True)

    return df


# ------------------------------
# 15. Work Order Linkage Validation (WO -> VIN)
# ------------------------------
def validate_work_order(df):
    wo_counts = df.groupby("VIN")["WO"].nunique()
    wo_counts[wo_counts > 1]

    return df


# ------------------------------
# 16. Rework Loop Identification and Tagging
# ------------------------------
def detect_rework(df):
    # Detect repeated station visits
    station_visits = df.groupby(["VIN", "Station"]).size()

    # Identify rework cases
    rework = station_visits[station_visits > 1]

    # Extract VINs with rework
    rework_vins = rework.index.get_level_values("VIN").unique()

    # Tagging rework
    df["Rework_Flag"] = df["VIN"].isin(rework_vins)

    return df


# ------------------------------
# 17. Shift Code Derivation and Validation
# ------------------------------
def derive_shift(df):
    hour = df["TS"].dt.hour
    df["Shift_Derived"] = np.select(
        [
            (hour >= 6) & (hour < 14),
            (hour >= 14) & (hour < 22)
        ],
        ["Morning", "Evening"],
        default="Night"
    )

    shift_mismatch = df["Shift"] != df["Shift_Derived"]
    df.loc[shift_mismatch, "Shift"] = df.loc[shift_mismatch, "Shift_Derived"]

    return df


# ------------------------------
# 18. Scrap Reason Code Mapping
# ------------------------------
def map_scrap_reasons(df):
    # Replace missing scrap reasons with a placeholder
    df['Scrap_Reason'] = df['Scrap_Reason'].fillna("Unknown")

    # Standardize formatting
    df['Scrap_Reason'] = (
        df['Scrap_Reason']
        .astype(str)
        .str.strip()
        .str.title()
    )

    return df


# ------------------------------
# 19. Unit Conversions for Torque/Temperature/Pressure
# ------------------------------
def convert_temp(value):
    value = str(value).strip()

    try:
        if "F" in value:
            f = float(value.replace("F", ""))
            return (f - 32) * 5 / 9
        elif "C" in value:
            return float(value.replace("C", ""))
        else:
            return float(value)
    except:
        return None


def convert_pressure(value):
    value = str(value).lower().strip()

    try:
        if "psi" in value:
            psi = float(value.replace("psi", ""))
            return psi * 0.0689476
        elif "bar" in value:
            return float(value.replace("bar", ""))
        else:
            return float(value)
    except:
        return None


def create_unit_columns(df):
    # Remove text units and convert to numeric (Torque)
    df['Torque_Nm'] = (
        df['Torque']
        .astype(str)
        .str.replace("Nm", "", regex=False)
        .str.replace("nm", "", regex=False)
        .str.strip()
    )
    df['Torque_Nm'] = pd.to_numeric(df['Torque_Nm'], errors='coerce')

    # Convert temperature to Celsius
    df['Temp_C'] = df['Temp'].apply(convert_temp)

    # Convert pressure to Bar
    df['Pressure_Bar'] = df['Pressure'].apply(convert_pressure)

    return df


# ------------------------------
# 20. Anomaly Detection for Out-of-Spec Readings
# ------------------------------
TORQUE_MIN = 20
TORQUE_MAX = 80

TEMP_MIN = 10
TEMP_MAX = 120

PRESSURE_MIN = 1
PRESSURE_MAX = 15

CYCLE_MIN = 5
CYCLE_MAX = 300


def detect_anomalies(df):
    # Torque anomaly detection
    df['Torque_Anomaly'] = (
        (df['Torque_Nm'] < TORQUE_MIN) |
        (df['Torque_Nm'] > TORQUE_MAX)
    )

    df['Temp_Anomaly'] = (
        (df['Temp_C'] < TEMP_MIN) |
        (df['Temp_C'] > TEMP_MAX)
    )

    df['Pressure_Anomaly'] = (
        (df['Pressure_Bar'] < PRESSURE_MIN) |
        (df['Pressure_Bar'] > PRESSURE_MAX)
    )

    df['Cycle_Time'] = pd.to_numeric(df['Cycle_Time'], errors='coerce')
    df['Cycle_Anomaly'] = (
        (df['Cycle_Time'] < CYCLE_MIN) |
        (df['Cycle_Time'] > CYCLE_MAX)
    )

    df['Sensor_Anomaly'] = (
        df['Torque_Anomaly'] |
        df['Temp_Anomaly'] |
        df['Pressure_Anomaly'] |
        df['Cycle_Anomaly']
    )

    return df


# ------------------------------
# 21. Human vs Automated Inspection Source Tagging
# ------------------------------
def normalize_inspection_source(df):
    df['Inspection_Source_Clean'] = (
        df['Inspection_Source']
        .astype(str)
        .str.strip()
        .str.lower()
    )

    inspection_map = {
        "human": "Human",
        "manual": "Human",

        "auto": "Automated",
        "automated": "Automated",
        "machine": "Automated"
    }

    df['Inspection_Source_Clean'] = df['Inspection_Source_Clean'].map(inspection_map)
    df['Inspection_Source_Clean'] = df['Inspection_Source_Clean'].fillna("Unknown")

    return df


# ------------------------------
# 22. Tool ID Mapping for Torque Tools
# ------------------------------
def map_tool_ids(df):
    df['Tool_ID_Clean'] = (
        df['Tool_ID']
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df['Tool_Number'] = df['Tool_ID'].str.extract(r'(\d+)').astype(int)

    df['Tool_ID_Valid'] = df['Tool_ID_Clean'].str.match(r"^TL-\d{3}$")

    tool_master = pd.DataFrame({
        "Tool_ID_Clean": [f"TL-{i:03d}" for i in range(1, 31)],
        "Tool_Type": "Torque Wrench",
        "Calibration_Status": "Valid"
    })

    df = df.merge(tool_master, on="Tool_ID_Clean", how="left")

    df['Tool_Master_Match'] = df['Tool_Type'].notna()

    return df


# ------------------------------
# 23. BOM Version Effectivity Date Checks
# ------------------------------
def validate_bom_effectivity(df):
    bom_master = pd.DataFrame({
        "BOM_Version": ["BOM-1", "BOM-2", "BOM-3"],
        "Effective_Date": [
            "2025-01-01",
            "2026-01-01",
            "2026-06-01"
        ]
    })

    bom_master["Effective_Date"] = pd.to_datetime(bom_master["Effective_Date"])

    df = df.merge(bom_master, on="BOM_Version", how="left")

    df['TS'] = pd.to_datetime(df['TS'], errors='coerce')
    df['BOM_Valid'] = df['TS'] >= df['Effective_Date']

    return df


# ------------------------------
# 24. Save Output
# ------------------------------
def save_data(df, path):
    df.to_csv(path, index=False)


# ------------------------------
# MAIN PIPELINE
# ------------------------------
def main():
    df = load_data("data\\raw_manufacturing_data_final_distribution.csv")

    df = clean_line_station(df)

    df = clean_timestamp(df)

    df = normalize_part_numbers(df)

    df = clean_torque(df)

    df = clean_temperature(df)

    df = normalize_defects(df)

    df = normalize_supplier(df)

    df = validate_vin(df)

    df = remove_duplicate_events(df)

    df = clean_pressure(df)

    df = apply_sensor_calibration(df)

    df = detect_torque_drift(df)

    df = validate_cycle_time(df)

    df = validate_work_order(df)

    df = detect_rework(df)

    df = derive_shift(df)

    df = map_scrap_reasons(df)

    df = create_unit_columns(df)

    df = detect_anomalies(df)

    df = normalize_inspection_source(df)

    df = map_tool_ids(df)

    df = validate_bom_effectivity(df)



    save_data(df, "data\\cleaned_manufacturing_data.csv")

    print("Data cleaning pipeline completed successfully.")


# ------------------------------
# Run Script
# ------------------------------
if __name__ == "__main__":
    main()
