#!/usr/bin/env python3
"""
Manufacturing Data Pipeline
===========================
16 KPI Transformation Script

Based on:
  • transform.ipynb  – 16 KPI use cases

Input  CSV:  data/cleaned_manufacturing_data.csv   (output of cleaning.py)
Output CSV:  data/transformed_manufacturing_data.csv
"""

import os
import warnings
import matplotlib
from pathlib import Path
matplotlib.use("Agg")           # non-interactive backend – no GUI required

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ─────────────────────────────────────────────────────────────────────────────
# FILE PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(BASE_DIR, "data")
RAW_FILE     = os.path.join(DATA_DIR, "raw_manufacturing_data_final_distribution.csv")
CLEANED_FILE = os.path.join(DATA_DIR, "cleaned_manufacturing_data.csv")
TRANSFORMED_FILE = os.path.join(DATA_DIR, "transformed_manufacturing_data.csv")


# ═════════════════════════════════════════════════════════════════════════════
# 16 KPI TRANSFORMATIONS  (based on transform.ipynb)
# ═════════════════════════════════════════════════════════════════════════════

def run_transformations(df: pd.DataFrame) -> pd.DataFrame:

    print("\n" + "=" * 65)
    print("  KPI TRANSFORMATIONS  (16 use cases)")
    print("=" * 65)

    # Ensure correct dtypes
    df["TS"]         = pd.to_datetime(df["TS"])
    df["Cycle_Time"] = pd.to_numeric(df["Cycle_Time"], errors="coerce")
    for col in ["Torque_Anomaly", "Temp_Anomaly", "Pressure_Anomaly", "Cycle_Anomaly"]:
        df[col] = df[col].astype(bool)


    # ─────────────────────────────────────────────────────────────────────
    # Use Case 1 – Overall Equipment Effectiveness (OEE)
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 1. Overall Equipment Effectiveness (OEE) ──────────────────")

    # Availability
    df["Availability"] = 1 - df["Cycle_Anomaly"].astype(int)

    # Performance
    ideal_cycle       = df["Cycle_Time"].quantile(0.05)
    df["Performance"] = (ideal_cycle / df["Cycle_Time"]).clip(upper=1)

    # Quality
    df["Quality"] = df["Defect"].isna().astype(int)

    # OEE
    df["OEE"] = df["Availability"] * df["Performance"] * df["Quality"]

    oee_summary = pd.DataFrame({
        "Metric": ["Availability", "Performance", "Quality", "OEE"],
        "Mean": [
            df["Availability"].mean(),
            df["Performance"].mean(),
            df["Quality"].mean(),
            df["OEE"].mean(),
        ],
    })
    oee_summary["Mean %"] = (oee_summary["Mean"] * 100).round(2).astype(str) + "%"

    print("=== Overall Equipment Effectiveness ===")
    print(oee_summary.to_string(index=False))

    oee_by_line = (
        df.groupby("Line")[["Availability", "Performance", "Quality", "OEE"]]
        .mean()
        .mul(100)
        .round(2)
        .add_suffix(" %")
        .reset_index()
    )
    print("\n=== OEE by Production Line ===")
    print(oee_by_line.to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 2 – First Pass Yield (FPY)
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 2. First Pass Yield (FPY) ──────────────────────────────────")

    df["First_Pass"] = (
        (df["Defect"].isna()) & (df["Rework_Flag"] == 0)
    ).astype(int)

    # FPY per Station
    fpy_station = (
        df.groupby("Station")["First_Pass"]
        .agg(Passed="sum", Total="count")
        .assign(FPY=lambda x: (x["Passed"] / x["Total"] * 100).round(2))
        .sort_values("FPY")
        .reset_index()
    )
    print("=== First Pass Yield by Station ===")
    print(fpy_station.to_string(index=False))

    # FPY per Line
    fpy_line = (
        df.groupby("Line")["First_Pass"]
        .agg(Passed="sum", Total="count")
        .assign(FPY=lambda x: (x["Passed"] / x["Total"] * 100).round(2))
        .sort_values("FPY")
        .reset_index()
    )
    print("\n=== First Pass Yield by Line ===")
    print(fpy_line.to_string(index=False))

    # FPY per Station × Line
    fpy_station_line = (
        df.groupby(["Line", "Station"])["First_Pass"]
        .agg(Passed="sum", Total="count")
        .assign(FPY=lambda x: (x["Passed"] / x["Total"] * 100).round(2))
        .sort_values(["Line", "FPY"])
        .reset_index()
    )
    print("\n=== First Pass Yield by Station × Line ===")
    print(fpy_station_line.to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 3 – Defects Per Unit (DPU) & Pareto
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 3. Defects Per Unit (DPU) & Pareto ─────────────────────────")

    defects       = df[df["Defect"].notna()]
    total_units   = len(df)
    total_defects = len(defects)
    dpu           = round(total_defects / total_units, 4)

    print(f"Total units  : {total_units:,}")
    print(f"Total defects: {total_defects:,}")
    print(f"DPU          : {dpu}")

    pareto = defects["Defect"].value_counts().reset_index()
    pareto.columns = ["Defect", "Count"]
    pareto["DPU"]          = (pareto["Count"] / total_units).round(4)
    pareto["Cumulative %"] = (
        pareto["Count"].cumsum() / total_defects * 100
    ).round(1)

    print("\n=== Pareto Table by Defect ===")
    print(pareto.to_string(index=False))

    # Pareto chart
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.bar(pareto["Defect"], pareto["Count"], label="Count")
    ax1.set_xlabel("Defect")
    ax1.set_ylabel("Count")
    ax1.tick_params(axis="x", rotation=30)

    ax2 = ax1.twinx()
    ax2.plot(
        pareto["Defect"], pareto["Cumulative %"],
        marker="o", linewidth=2, label="Cumulative %"
    )
    ax2.axhline(80, linestyle="--", linewidth=1)
    ax2.set_ylabel("Cumulative %")
    ax2.set_ylim(0, 110)

    plt.title("Pareto Analysis — Defects by Type")
    fig.tight_layout()
    pareto_path = os.path.join(BASE_DIR, "pareto_chart.png")
    plt.savefig(pareto_path, dpi=150)
    plt.close()
    print(f"Chart saved as {pareto_path}")

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 4 – MTBF / MTTR for Critical Stations
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 4. MTBF / MTTR for Critical Stations ───────────────────────")

    df = df.sort_values(["Station", "TS"])
    df["Failure_Event"] = (
        df["Torque_Anomaly"] | df["Temp_Anomaly"] |
        df["Pressure_Anomaly"] | df["Cycle_Anomaly"]
    ).astype(int)

    mtbf_mttr = (
        df.groupby("Station")
        .apply(
            lambda g: pd.Series({
                "Total_Events"    : len(g),
                "Failure_Events"  : g["Failure_Event"].sum(),
                "Total_Cycle_Time": g["Cycle_Time"].sum(),
                "Downtime_Est_min": g.loc[g["Failure_Event"] == 1, "Cycle_Time"].sum(),
            }),
            include_groups=False,
        )
        .reset_index()
    )
    mtbf_mttr["Uptime_min"] = (
        mtbf_mttr["Total_Cycle_Time"] - mtbf_mttr["Downtime_Est_min"]
    )
    mtbf_mttr["MTBF_min"] = np.where(
        mtbf_mttr["Failure_Events"] > 0,
        mtbf_mttr["Uptime_min"] / mtbf_mttr["Failure_Events"],
        np.nan,
    )
    mtbf_mttr["MTTR_min"] = np.where(
        mtbf_mttr["Failure_Events"] > 0,
        mtbf_mttr["Downtime_Est_min"] / mtbf_mttr["Failure_Events"],
        np.nan,
    )
    mtbf_mttr["Critical_Station"] = (
        mtbf_mttr["MTBF_min"] < mtbf_mttr["MTBF_min"].median()
    )

    print(
        mtbf_mttr[
            ["Station", "Failure_Events", "MTBF_min", "MTTR_min", "Critical_Station"]
        ]
        .sort_values("MTBF_min")
        .to_string(index=False)
    )

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 5 – Cycle Time Distribution & Bottleneck
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 5. Cycle Time Distribution & Bottleneck ────────────────────")

    cycle_stats = (
        df.groupby("Station")["Cycle_Time"]
        .agg(
            Count  ="count",
            Mean   ="mean",
            Median ="median",
            Std    ="std",
            P95    =lambda x: x.quantile(0.95),
            Min    ="min",
            Max    ="max",
        )
        .reset_index()
    )

    SHIFT_MINUTES = 480
    total_vins    = df["VIN"].nunique()
    takt_time     = SHIFT_MINUTES / total_vins

    cycle_stats["Takt_Time_min"]   = round(takt_time, 3)
    cycle_stats["Takt_Deviation_%"] = (
        (cycle_stats["Mean"] - takt_time) / takt_time * 100
    ).round(2)
    cycle_stats["Is_Bottleneck"] = (
        cycle_stats["P95"] == cycle_stats["P95"].max()
    )

    print(f"Takt Time: {takt_time:.3f} min per unit\n")
    print("=== Cycle Time Distribution by Station ===")
    print(cycle_stats.sort_values("Mean", ascending=False).to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 6 – SPC Control Charts (X-bar & R)
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 6. SPC Control Charts (X-bar & R) ──────────────────────────")

    SPC_CONSTANTS = {
        2:  {"d2": 1.128, "A2": 1.880, "D3": 0.000, "D4": 3.267},
        3:  {"d2": 1.693, "A2": 1.023, "D3": 0.000, "D4": 2.575},
        4:  {"d2": 2.059, "A2": 0.729, "D3": 0.000, "D4": 2.282},
        5:  {"d2": 2.326, "A2": 0.577, "D3": 0.000, "D4": 2.114},
        10: {"d2": 3.078, "A2": 0.308, "D3": 0.223, "D4": 1.777},
    }
    SUBGROUP_SIZE = 5
    C = SPC_CONSTANTS[SUBGROUP_SIZE]

    def xbar_r_chart(series, subgroup_size, constants):
        values    = series.dropna().values
        n_complete = (len(values) // subgroup_size) * subgroup_size
        if n_complete == 0:
            return None
        subgroups  = values[:n_complete].reshape(-1, subgroup_size)
        xbar       = subgroups.mean(axis=1)
        ranges     = subgroups.max(axis=1) - subgroups.min(axis=1)
        grand_mean = xbar.mean()
        R_bar      = ranges.mean()
        A2, D3, D4 = constants["A2"], constants["D3"], constants["D4"]
        return {
            "Grand_Mean": round(grand_mean, 4),
            "R_Bar"     : round(R_bar, 4),
            "UCL_Xbar"  : round(grand_mean + A2 * R_bar, 4),
            "LCL_Xbar"  : round(grand_mean - A2 * R_bar, 4),
            "UCL_R"     : round(D4 * R_bar, 4),
            "LCL_R"     : round(D3 * R_bar, 4),
        }

    spc_rows = []
    for station, grp in df.groupby("Station"):
        for metric in ["Torque_Nm", "Temp_C"]:
            if grp[metric].dropna().shape[0] >= SUBGROUP_SIZE * 2:
                res = xbar_r_chart(grp[metric], SUBGROUP_SIZE, C)
                if res:
                    spc_rows.append({"Station": station, "Metric": metric, **res})

    spc_df = pd.DataFrame(spc_rows)
    print("=== SPC Control Limits ===")
    print(spc_df.to_string(index=False))

    # Out-of-control detection
    ooc_all = []
    for _, row in spc_df.iterrows():
        sub = df[df["Station"] == row["Station"]][
            ["Event_ID", "Station", row["Metric"]]
        ].copy()
        sub.rename(columns={row["Metric"]: "Value"}, inplace=True)
        sub["Metric"]  = row["Metric"]
        sub["UCL_Xbar"] = row["UCL_Xbar"]
        sub["LCL_Xbar"] = row["LCL_Xbar"]
        sub["OOC_Flag"] = (sub["Value"] > row["UCL_Xbar"]) | (sub["Value"] < row["LCL_Xbar"])
        ooc_all.append(sub[sub["OOC_Flag"]])

    ooc_df = pd.concat(ooc_all, ignore_index=True)
    print(f"\nOut-of-Control points: {len(ooc_df)}")
    print(
        ooc_df[["Event_ID", "Station", "Metric", "Value", "UCL_Xbar", "LCL_Xbar"]]
        .head(10)
        .to_string(index=False)
    )

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 7 – Traceability Chain
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 7. Traceability Chain ───────────────────────────────────────")

    traceability = df[["Supplier", "Part_No", "VIN", "Defect", "Scrap_Reason"]].copy()
    traceability["Warranty_Flag"] = (
        traceability["Defect"].notna() |
        traceability["Scrap_Reason"].notna()
    ).astype(int)
    traceability = traceability.drop_duplicates()
    traceability = (
        traceability
        .groupby(["Supplier", "Part_No", "VIN"], as_index=False)["Warranty_Flag"]
        .max()
        .sort_values(["Supplier", "Part_No", "VIN"])
    )

    print("=== Traceability Chain (Supplier → Part → VIN → Warranty Proxy) ===")
    print(traceability.head(10).to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 8 – Andon Alert Response Metrics
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 8. Andon Alert Response Metrics ────────────────────────────")

    df["TS"] = pd.to_datetime(df["TS"])
    df = df.sort_values("TS")

    df["Andon_Flag"] = (
        df["Torque_Anomaly"] | df["Temp_Anomaly"] |
        df["Pressure_Anomaly"] | df["Cycle_Anomaly"]
    ).astype(int)

    andon_df = df[df["Andon_Flag"] == 1].copy()
    andon_df["Andon_Response_Minutes"] = (
        andon_df.groupby("Station")["TS"]
        .diff()
        .dt.total_seconds() / 60
    )

    andon_metrics = pd.DataFrame({
        "Metric": [
            "Avg Response Time (min)",
            "Median Response Time (min)",
            "Max Response Time (min)",
            "Min Response Time (min)",
            "Total Andon Alerts",
        ],
        "Value": [
            round(andon_df["Andon_Response_Minutes"].mean(), 2),
            round(andon_df["Andon_Response_Minutes"].median(), 2),
            round(andon_df["Andon_Response_Minutes"].max(), 2),
            round(andon_df["Andon_Response_Minutes"].min(), 2),
            andon_df.shape[0],
        ],
    })
    print("=== Andon Alert Response Metrics ===")
    print(andon_metrics.to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 9 – Cost of Poor Quality (COPQ)
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 9. Cost of Poor Quality (COPQ) ─────────────────────────────")

    SCRAP_COST_PER_PART   = 50
    REWORK_COST_PER_PART  = 30
    FAILURE_COST_PER_PART = 200    # warranty proxy

    df["Scrap_Flag"]  = df["Scrap_Reason"].notna().astype(int)
    df["Defect_Flag"] = df["Defect"].notna().astype(int)
    df["Scrap_Cost"]  = df["Scrap_Flag"]  * SCRAP_COST_PER_PART
    df["Rework_Cost"] = df["Rework_Flag"] * REWORK_COST_PER_PART
    df["Failure_Cost"]= df["Defect_Flag"] * FAILURE_COST_PER_PART
    df["COPQ"]        = df["Scrap_Cost"] + df["Rework_Cost"] + df["Failure_Cost"]

    copq_summary = pd.DataFrame({
        "Metric": [
            "Total Scrap Cost",
            "Total Rework Cost",
            "Total Failure Cost",
            "Total COPQ",
        ],
        "Value": [
            df["Scrap_Cost"].sum(),
            df["Rework_Cost"].sum(),
            df["Failure_Cost"].sum(),
            df["COPQ"].sum(),
        ],
    })
    print("=== Cost of Poor Quality (COPQ) Summary ===")
    print(copq_summary.to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 10 – Throughput vs WIP (Little's Law)
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 10. Throughput vs WIP (Little's Law) ───────────────────────")

    throughput = (
        df.groupby(["Line", "Station"])
        .agg(
            Units     =("Event_ID", "count"),
            Start_Time=("TS",        "min"),
            End_Time  =("TS",        "max"),
        )
        .reset_index()
    )
    throughput["Production_Time_min"] = (
        (throughput["End_Time"] - throughput["Start_Time"])
        .dt.total_seconds() / 60
    )
    throughput["Throughput_rate"] = (
        throughput["Units"] / throughput["Production_Time_min"]
    )

    cycle_avg = (
        df.groupby(["Line", "Station"])
        .agg(Avg_Cycle_Time=("Cycle_Time", "mean"))
        .reset_index()
    )

    little = throughput.merge(cycle_avg, on=["Line", "Station"])
    little["Estimated_WIP"] = (
        little["Throughput_rate"] * little["Avg_Cycle_Time"]
    ).round(2)
    little = little.sort_values("Estimated_WIP", ascending=False)

    print("=== Throughput vs WIP (Little's Law) ===")
    print(
        little[["Line", "Station", "Throughput_rate", "Avg_Cycle_Time", "Estimated_WIP"]]
        .to_string(index=False)
    )

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 11 – PFMEA Risk Features
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 11. PFMEA Risk Features ─────────────────────────────────────")

    df["Severity"]  = df["Defect"].notna().astype(int) * 9 + 1

    occurrence_freq  = df.groupby("Station")["Defect"].apply(
        lambda x: x.notna().mean()
    )
    df["Occurrence"] = df["Station"].map(occurrence_freq)
    df["Occurrence"] = pd.qcut(
        df["Occurrence"], 10, labels=False, duplicates="drop"
    ) + 1

    df["Detection"] = (
        df["Torque_Anomaly"] | df["Temp_Anomaly"] |
        df["Pressure_Anomaly"] | df["Cycle_Anomaly"]
    ).astype(int) * 9 + 1

    df["RPN"] = df["Severity"] * df["Occurrence"] * df["Detection"]

    pfmea_risk = df.sort_values("RPN", ascending=False)[
        ["Event_ID", "Station", "Defect", "Severity", "Occurrence", "Detection", "RPN"]
    ]
    print("=== PFMEA High Risk Events (Top 10) ===")
    print(pfmea_risk.head(10).to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 12 – Energy Consumption per Vehicle
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 12. Energy Consumption per Vehicle ─────────────────────────")

    ENERGY_PER_MIN       = 2.5    # kWh per minute of machine operation
    df["Energy_Est_kWh"] = df["Cycle_Time"] * ENERGY_PER_MIN

    energy_vehicle = (
        df.groupby("VIN")
        .agg(
            Total_Energy_kWh=("Energy_Est_kWh", "sum"),
            Operations      =("Event_ID",        "count"),
        )
        .reset_index()
    )
    print("Energy per Vehicle:")
    print(energy_vehicle.head())

    avg_energy = energy_vehicle["Total_Energy_kWh"].mean()
    print(f"\nAverage Energy per Vehicle: {round(avg_energy, 2)} kWh")

    energy_line = (
        df.groupby("Line")
        .agg(
            Total_Energy_kWh=("Energy_Est_kWh", "sum"),
            Vehicles        =("VIN",            "nunique"),
        )
        .reset_index()
    )
    energy_line["Energy_per_Vehicle_kWh"] = (
        energy_line["Total_Energy_kWh"] / energy_line["Vehicles"]
    ).round(2)

    print("\n=== Energy Consumption by Line ===")
    print(energy_line.to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 13 – Rework Loop Analytics
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 13. Rework Loop Analytics ───────────────────────────────────")

    df["Is_Rework"] = df["Rework_Flag"].astype(int)
    print(f"Rework count: {df['Is_Rework'].sum()}")

    station_rework = (
        df.groupby("Station")
        .agg(Total=("Event_ID", "count"), Rework=("Is_Rework", "sum"))
        .reset_index()
    )
    station_rework["Rework_Rate_%"] = (
        station_rework["Rework"] / station_rework["Total"] * 100
    ).round(2)

    print("\n=== Rework Rate by Station ===")
    print(station_rework.sort_values("Rework_Rate_%", ascending=False).to_string(index=False))

    rework_vins_set = df[df["Is_Rework"] == 1]["VIN"]
    df["Reinspection"] = df["VIN"].isin(rework_vins_set).astype(int)
    reinspection_rate  = (df["Reinspection"].sum() / len(df) * 100).round(2)
    print(f"\nRe-inspection Rate (%): {reinspection_rate}")

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 14 – Supplier PPM & On-Time Delivery
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 14. Supplier PPM & On-Time Delivery ────────────────────────")

    df["Is_Defective"] = (
        df["Defect"].notna() | (df["Rework_Flag"] == 1)
    ).astype(int)

    supplier_ppm = (
        df.groupby("Supplier")
        .agg(
            Total_Parts=("Event_ID",     "count"),
            Defective  =("Is_Defective", "sum"),
        )
        .reset_index()
    )
    supplier_ppm["PPM"] = (
        supplier_ppm["Defective"] / supplier_ppm["Total_Parts"] * 1_000_000
    ).round(1)
    print("=== Supplier PPM ===")
    print(supplier_ppm.sort_values("PPM", ascending=False).to_string(index=False))

    df["TS"]      = pd.to_datetime(df["TS"])
    df["On_Time"] = (df["TS"].dt.hour < 18).astype(int)

    supplier_delivery = (
        df.groupby("Supplier")
        .agg(
            Deliveries=("Event_ID", "count"),
            On_Time   =("On_Time",  "sum"),
        )
        .reset_index()
    )
    supplier_delivery["On_Time_%"] = (
        supplier_delivery["On_Time"] / supplier_delivery["Deliveries"] * 100
    ).round(2)
    print("\n=== Supplier On-Time Delivery ===")
    print(supplier_delivery.sort_values("On_Time_%", ascending=False).to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 15 – Tool Calibration Adherence
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 15. Tool Calibration Adherence ─────────────────────────────")

    df["In_Tolerance"] = df["Calibration_Factor"].between(0.95, 1.05)
    overall_adherence  = round(df["In_Tolerance"].mean() * 100, 2)
    print(f"Overall adherence: {overall_adherence} %")

    tool_cal = (
        df.groupby("Tool_ID_Clean")
        .agg(Uses=("Event_ID", "count"), InTol=("In_Tolerance", "sum"))
        .reset_index()
    )
    tool_cal["Adherence_%"] = (tool_cal["InTol"] / tool_cal["Uses"] * 100).round(2)
    print("\n=== Tool Calibration Adherence ===")
    print(tool_cal.sort_values("Adherence_%").to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Use Case 16 – Shift / Crew Performance
    # ─────────────────────────────────────────────────────────────────────
    print("\n── 16. Shift / Crew Performance ───────────────────────────────")

    df["First_Pass"]   = (
        (df["Defect"].isna()) & (df["Rework_Flag"] == 0)
    ).astype(int)
    df["Is_Defective"] = df["Defect"].notna().astype(int)

    shift = (
        df.groupby("Shift_Derived")
        .agg(
            Total         =("Event_ID",     "count"),
            Passed        =("First_Pass",   "sum"),
            Defects       =("Is_Defective", "sum"),
            Avg_Cycle_Time=("Cycle_Time",   "mean"),
        )
        .reset_index()
    )
    shift["FPY_%"]    = (shift["Passed"]  / shift["Total"] * 100).round(2)
    shift["Defect_%"] = (shift["Defects"] / shift["Total"] * 100).round(2)

    print("=== Shift Performance ===")
    print(shift.to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────
    # Final clean-up – drop intermediate / redundant columns
    # Target: 25-30 columns in the output
    # ─────────────────────────────────────────────────────────────────────
    COLUMNS_TO_KEEP = [
        # Core identifiers
        "Event_ID", "Line", "Station", "TS", "VIN", "Part_No", "BOM_Version",
        "Supplier",
        # Normalised measurements
        "Torque_Nm", "Temp_C", "Pressure_Bar", "Cycle_Time",
        # Quality / defect
        "Defect", "Rework_Flag", "Scrap_Reason",
        # Tool & calibration
        "Tool_ID_Clean", "Calibration_Factor",
        # Shift
        "Shift_Derived",
        # Anomaly flags
        "Torque_Anomaly", "Temp_Anomaly", "Pressure_Anomaly", "Cycle_Anomaly",
        # KPI outputs (added by transformations)
        "OEE", "First_Pass", "COPQ", "RPN", "Energy_Est_kWh", "Andon_Flag",
    ]

    existing = [c for c in COLUMNS_TO_KEEP if c in df.columns]
    dropped  = [c for c in df.columns if c not in existing]
    df = df[existing]

    print("\n" + "=" * 65)
    print(f"Final column count : {len(existing)}")
    print(f"Final shape        : {df.shape}")

    return df




# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main_transform():
    CleanedFile = Path(__file__).resolve().parents[1] / "data" /"cleaned_manufacturing_data.csv"
    TransformedFile=Path(__file__).resolve().parents[1] / "data" /"transformed_manufacturing_data.csv"
    # Load already-cleaned data (produced by cleaning.py)
    print(f"Loading cleaned data from: {CleanedFile}")
    df = pd.read_csv(CleanedFile)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns")

    # Run all 16 KPI transformations
    df_transformed = run_transformations(df)

    # Save transformed dataset
    os.makedirs(DATA_DIR, exist_ok=True)
    df_transformed.to_csv(TransformedFile, index=False)
    print(f"\nTransformed dataset saved -> {TransformedFile}")
    print(f"Shape: {df_transformed.shape}")


if __name__ == "__main__":
    main()
