# Eedi / MathDial calibration code (Milestone 11)

1. Download the Eedi parquet files (Hugging Face, Eedi/Question-Anchored-Tutoring-Dialogues-2k, config `anchored-dialogues`, train and test) into `eedi_data/` as `anchored-dialogues_train.parquet` and `anchored-dialogues_test.parquet`.
2. `python eedi_stats.py 300 eedi_data` measures the statistics with a 300-resample dialogue bootstrap -> `eedi_stats.csv`, `eedi_boot.csv`.
3. `sim_probe.py` computes the same statistics inside the simulator (expects the M8.1 / M9 scripts in `runs_2026-12/scripts/`).
4. `python mathdial_check.py mathdial/data` runs the MathDial side check (git clone https://github.com/eth-nlped/mathdial).
