from pathlib import Path
import runpy
import streamlit as st

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "all_analysis_data.txt"
LABELS_PATH = ROOT / "labels (1).csv"

if DATA_PATH.is_file() and LABELS_PATH.is_file():
    # Run the original application locally
    runpy.run_path(
        str(ROOT / "streamlit_local.py"),
        run_name="__main__"
    )
else:
    # Run the lightweight cloud dashboard
    from cloud_dashboard import main

    main()
