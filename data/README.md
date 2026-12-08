# Input data

Not redistributed. Run `python3 -I scripts/get_data.py` from the repository root to download:

- `SN_m_tot_V2.0.txt`, `SN_ms_tot_V2.0.txt` from WDC-SILSO (https://www.sidc.be/SILSO/);
- `SW-All.csv` from CelesTrak (https://celestrak.org/SpaceData/);
- with `--pilot`, also `SN_d_tot_V2.0.txt` and `SN_y_tot_V2.0.txt` (pilot scripts only).

The script checks the rows dated before 2023 (the only rows the analyses read) against the files used for the paper,
retrieved on 2026-12-07.
