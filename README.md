# Sisimiut OpenDrift Project (GitHub Export)

This folder is a cleaned, shareable export of your dispersion workflow based on `dispersion_tidal.ipynb`.

It includes:
- Notebook: `dispersion_tidal.ipynb`
- Core code: `config.py`, `data.py`, `simulation.py`, `plotting.py`, `downwelling.py`, `sensitivity_oat.py`
- Custom model patch: `opendrift_patch/opendrift/models/plastdriftprob2.py`
- Helper installer: `scripts/install_plastdriftprob2.py`

## What is NOT included
- Copernicus datasets (users must download themselves)
- Large generated NetCDF outputs in `derived/`
- Any personal credentials

## 1) Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 2) Configure CMEMS credentials

Create a `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Then set:

```env
CMEMS_USER=your_username
CMEMS_PASS=your_password
```

Load it before running download scripts (shell example):

```bash
set -a
source .env
set +a
```

## 3) Install custom OpenDrift model (`plastdriftprob2`)

```bash
python scripts/install_plastdriftprob2.py
```

This copies:
- `opendrift_patch/opendrift/models/plastdriftprob2.py`

to your installed OpenDrift package location.

## 4) Download data (by the end user)

Use functions in `data.py` (for example from notebook or Python):
- `download_all2(...)`
- `preprocess(...)`

The workflow writes downloaded and preprocessed files under `derived/`.

## 5) Run the workflow

Primary notebook:
- `dispersion_tidal.ipynb`

or run scripts/functions from:
- `simulation.py`
- `sensitivity_oat.py`
- `plotting.py`

## Project layout

```text
groenland-opendrift-github-ready/
├── dispersion_tidal.ipynb
├── config.py
├── data.py
├── simulation.py
├── plotting.py
├── downwelling.py
├── sensitivity_oat.py
├── requirements.txt
├── .env.example
├── opendrift_patch/
│   └── opendrift/models/plastdriftprob2.py
├── scripts/
│   ├── install_plastdriftprob2.py
│   └── nsidc-download_IDBMG4.006_2026-02-09.py
├── data/
└── derived/
```

## Notes
- Keep `config.py` paths project-relative (already set).
- Do not commit `.env`.
- If OpenDrift updates, rerun `scripts/install_plastdriftprob2.py`.
