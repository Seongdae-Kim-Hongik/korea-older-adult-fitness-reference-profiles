# Functional fitness reference values and impairment profiles in older Korean adults

Analysis code for a study of chair-stand, Timed Up-and-Go and sit-and-reach reference values, latent class
profiles of functional impairment, and Oaxaca-Blinder decompositions in adults aged 65 years or older
(National Fitness 100, South Korea, 2020-2024).

No data are included. The de-identified microdata are obtained from the Statistics Korea MicroData
Integrated Service (https://mdis.kostat.go.kr).

## Run
    pip install -r requirements.txt
    NF100_SENIOR_PARQUET=/path/to/senior_merged.parquet OUT_DIR=results python analysis_2020_2024.py
    python figures.py results/results_2020_2024.json figures
