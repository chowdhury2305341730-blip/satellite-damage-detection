# Satellite Damage Detection

An interactive Streamlit web application for building-level natural disaster damage assessment from paired pre-disaster and post-disaster satellite imagery.

## Screenshots

### Homepage & Model Selection
![Homepage](docs/screenshots/homepage.png)

### Prediction Results Dashboard
![Results Dashboard](docs/screenshots/results_dashboard.png)

## Features

- **Try Demo Mode**: Automatically loads the bundled pre-disaster and post-disaster satellite imagery and building polygon annotations for instant analysis.
- **Upload Your Own Data**: Upload paired pre-disaster and post-disaster RGB images along with a matching post-disaster annotation JSON (`features.xy` with WKT `POLYGON` geometry). A pre-disaster JSON is not required.
- **Model Selection**:
  - **Random Forest** — Higher validation accuracy (**76.50% Validation Accuracy**)
  - **XGBoost** — Higher validation macro F1 (**66.65% Validation Accuracy · 46.80% Macro F1**)
- **25-Feature Spatial & Spectral Pipeline**: Reproduces the training feature extraction using PIL polygon masks (pre/post RGB channel means & standard deviations, pre/post brightness mean & standard deviation, RGB deltas, and polygon geometric descriptors: area, perimeter, bounding-box width/height, aspect ratio, compactness). Ground-truth `subtype` labels are never read as inputs.
- **Results Dashboard**: Displays 5 summary metric cards (Total Buildings, No Damage, Minor Damage, Major Damage, Destroyed), an interactive Plotly distribution chart, a predicted building overlay image, a building-level probability table, and CSV export.

## Project Structure

```text
satellite-damage-website/
├── .streamlit/
│   └── config.toml                    # Light theme configuration
├── app.py                             # Streamlit application & feature pipeline
├── requirements.txt                   # Python dependencies
├── README.md                          # Documentation
├── .gitignore                         # Excludes .pkl models, .venv, secrets, zips
├── docs/
│   └── screenshots/                   # UI screenshots
├── models/
│   └── damage_models.pkl              # ~193 MB trained bundle (git-ignored, hosted externally)
└── satellite_website_assets/
    ├── metadata.json                  # Feature column order & class mapping
    └── demo_data/
        ├── pre_disaster.png
        ├── post_disaster.png
        ├── pre_disaster.json
        └── post_disaster.json
```

## Installation & Local Usage

```bash
git clone https://github.com/<your-username>/satellite-damage-detection.git
cd satellite-damage-detection

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

### Custom Upload Format
When using **Upload Your Own Data**, provide:
1. Pre-disaster satellite image (`PNG`, `JPG`, `JPEG`, `TIF`, `TIFF`)
2. Post-disaster satellite image with identical pixel dimensions
3. Post-disaster annotation JSON containing building polygons in xBD-style `features.xy` format with `properties.feature_type == "building"` and WKT `POLYGON ((...))` coordinates aligned to the images.

## External Model Hosting (`MODEL_URL`)

`models/damage_models.pkl` (~193 MB) exceeds GitHub's 100 MB per-file limit, so `models/*.pkl` is excluded in `.gitignore` and hosted externally (e.g., on **Hugging Face Hub**, which supports up to 50 GB per file on free repositories).

When `models/damage_models.pkl` is missing locally, `app.py` automatically downloads it on startup from `MODEL_URL` configured via:
- **Streamlit Secrets** (`.streamlit/secrets.toml` or Streamlit Community Cloud Secrets):
  ```toml
  MODEL_URL = "https://huggingface.co/Laboni36/satellite-damage-detection-models/resolve/main/damage_models.pkl"
  ```
- **Or Environment Variable**:
  ```bash
  export MODEL_URL="https://huggingface.co/Laboni36/satellite-damage-detection-models/resolve/main/damage_models.pkl"
  ```

## Dataset Attribution & Licensing

The bundled demo pair (`guatemala-volcano_00000000_pre_disaster.png` and `post_disaster.png`) originates from the **xBD (xView2) Building Damage Assessment Dataset** using optical satellite imagery from the **Maxar / DigitalGlobe Open Data Program** (June 2018 Guatemala Fuego Volcano Eruption). xBD / xView2 benchmark distributions are provided for non-commercial academic and research use under **CC BY-NC-SA 4.0** terms.
