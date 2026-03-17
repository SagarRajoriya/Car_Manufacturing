import sys
import os
import pandas as pd


sys.path.append(os.path.abspath(".."))

from cleaning.cleaning import main 
from transformations.transform import main_transform
from testing.test_manufacturing_data import main_test
import pytest


def run_pipeline():
    print("\n" + "=" * 65)
    print("  MANUFACTURING DATA PIPELINE — START")
    print("=" * 65)

    # ── Stage 1: Clean raw data ──────────────────────────────────────
    print("\n[Stage 1/3] Running data cleaning...")
    main()
    print("[Stage 1/3] Cleaning complete.")

    # ── Stage 2: Validate cleaned data ──────────────────────────────
    # main_test() calls pytest.main() internally and sys.exit(1) on
    # any failure, so the pipeline never reaches Stage 3 with bad data.
    print("\n[Stage 2/3] Running data-quality tests...")
    main_test()
    print("[Stage 2/3] All tests passed.")

    # ── Stage 3: Apply KPI transformations ──────────────────────────
    print("\n[Stage 3/3] Running KPI transformations...")
    main_transform()
    print("[Stage 3/3] Transformations complete.")

    print("\n" + "=" * 65)
    print("  PIPELINE FINISHED SUCCESSFULLY")
    print("=" * 65 + "\n")

def load_data(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    return df

df = load_data("data\\cleaned_manufacturing_data.csv")

def drop_unwanted(df):
    # FIX: was a bare drop() call with no df and no return — completely broken.
    # Now correctly calls df.drop(), guards missing columns, and returns df.
    cols_to_drop = [
        'Temp', 'Pressure', 'Torque',
        'Part_Format_Valid', 'Tool_ID', 'Tool_ID_Valid',
        'Torque_Drift', 'Tool_Number', 'Tool_Master_Match',
        'Effective_Date', 'Tool_Type', 'BOM_Valid',
        'Is_Duplicate', 'Part_In_BOM', 'Shift',
        'WO_Mismatch',
    ]
    existing = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=existing)
    return df

def save_data(df, path):
    df.to_csv(path, index=False)

df = drop_unwanted(df)

save_data(df, "data\\cleaned_manufacturing_data.csv")

if __name__ == "__main__":
    run_pipeline()