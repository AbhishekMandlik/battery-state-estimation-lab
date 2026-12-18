# Battery State Estimation Lab

![Diagram of microgrid inputs, battery state, and dispatch outputs](https://abhishekmandlik.github.io/battery-preview.png)

**What to compare:** In the hourly simulation, inspect how health-aware and energy-only dispatch rules change storage use and grid imports under the same input profiles.

[Open the Streamlit demo](https://quxuhmqepenq3apjezicdk.streamlit.app/).

Interactive extension of the 2023 IIT Gandhinagar Battery Health Parameter Estimation project (Abhinab Mondal and Abhishek Mandlik; advisor Dr. Pallavi Bharadwaj). App code is newly generated with AI assistance; it is not the original project implementation.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Create a GitHub repository, upload the contents of this folder, then sign in to https://share.streamlit.io/ and create an app from that repository with `app.py` as entry point.

## Data and scope
The original benchmark tab contains selected poster entries, not rerun experiments. The synthetic simulator uses illustrative voltage and thermal relationships and is not a physical digital twin. The ML lab fits fresh models to synthetic or user-prepared data; no original NASA dataset or trained weights are bundled. Required CSV columns: voltage, temperature, elapsed_s, soc (fraction 0–1), battery_id, cycle_id (globally unique). Do not upload private data to a public app. No SoH predictor is claimed. NASA source: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ (Bole, Kulkarni and Daigle, Randomized Battery Usage Data Set, NASA Ames).

## Microgrid dispatch extension
The app opens with DRE/DER context and includes an hourly rule-based dispatch demonstration. It balances renewable supply, demand, storage and grid imports, comparing health-aware SoC/power limits with energy-only limits. Synthetic profiles, constant capacity-based SoH and fixed efficiencies are illustrative; no lifetime improvement or original controller reproduction is claimed.
