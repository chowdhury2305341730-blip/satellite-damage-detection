# Satellite Damage Detection

An interactive Streamlit web application for **fully automatic building detection and post-disaster damage classification** using only two satellite images: a pre-disaster image and a post-disaster image. No JSON, GeoJSON, or manual polygon upload is required.

## Live Application
- **Streamlit Community Cloud:** https://satellite-damage-detection.streamlit.app/
- **External Model Repository (Hugging Face Hub):** https://huggingface.co/Laboni36/satellite-damage-detection-models

## How It Works

1. **Upload Two Satellite Images**: Upload a pre-disaster RGB image and a post-disaster RGB image (`PNG`, `JPG`, `JPEG`, `TIF`, `TIFF`). Oversized images (>2048 px on longest side) are safely downscaled for CPU execution.
2. **Spatial Validation & Image Alignment**: Validates image dimensions, format, and orientation, then aligns the post-disaster image onto the pre-disaster coordinate frame using OpenCV **ORB/SIFT + RANSAC** (`estimateAffinePartial2D`) and structural correlation checks. Incompatible or unrelated image pairs are rejected safely.
3. **Automatic Building Footprint Detection**: Runs a pretrained **UNet++ (EfficientNet-B4)** segmentation model trained on the WHU Building Dataset ([giswqs/whu-building-unetplusplus-efficientnet-b4](https://huggingface.co/giswqs/whu-building-unetplusplus-efficientnet-b4), **Apache-2.0**, converted to FP16 ONNX for CPU inference via ONNX Runtime) on the **pre-disaster** image so buildings destroyed after the disaster are still captured.
4. **Polygon Extraction & 25-Feature Pipeline**: Converts building masks into filtered WKT polygons and computes the exact 25 training features (pre/post RGB channel means & standard deviations, pre/post brightness mean & standard deviation, RGB deltas, and polygon geometry: area, perimeter, bounding-box width/height, aspect ratio, compactness).
5. **Damage Classification**: Classifies each detected building into `no-damage`, `minor-damage`, `major-damage`, or `destroyed` using either:
   - **Random Forest** (**76.50% Validation Accuracy**)
   - **XGBoost** (**66.65% Validation Accuracy · 46.80% Macro F1**)
6. **Results Dashboard**: Displays 5 summary metric cards (Total Detected, No Damage, Minor Damage, Major Damage, Destroyed), pre-disaster detected footprints, post-disaster color-coded damage overlay, pre/post aligned comparison, Plotly distribution chart, building-level prediction table, and CSV export.

> **Domain Limitation Note:** The pretrained WHU UNet++ detector was trained on **0.3 m/px** aerial imagery. Very coarse satellite resolution, heavy cloud cover, or dense tree canopy can reduce detection recall or yield zero detections, in which case the app reports an informative message.

## Project Structure

```text
satellite-damage-website/
├── .streamlit/
│   └── config.toml                            # Light theme configuration
├── app.py                                     # Streamlit app, alignment, ONNX detector & classifier
├── requirements.txt                           # Python dependencies
├── README.md                                  # Documentation
├── .gitignore                                 # Excludes .pkl, .onnx, .venv, secrets, zips
├── docs/
│   └── screenshots/                           # UI screenshots
├── models/                                    # Local model cache (git-ignored)
│   ├── damage_models.pkl                      # ~193 MB RF + XGBoost bundle (hosted on HF)
│   └── whu_building_unetpp_effnetb4_fp16.onnx # ~38.4 MB FP16 ONNX detector (hosted on HF)
└── satellite_website_assets/
    └── metadata.json                          # Feature column order & class mapping
```

## Installation & Local Usage

```bash
git clone https://github.com/chowdhury2305341730-blip/satellite-damage-detection.git
cd satellite-damage-detection

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## External Model Hosting & Secrets

Large model files (`*.pkl` and `*.onnx`) are excluded in `.gitignore` and hosted externally on **Hugging Face Hub** (`Laboni36/satellite-damage-detection-models`).

Configure via **Streamlit Secrets** (`.streamlit/secrets.toml` or Streamlit Community Cloud Secrets) or environment variables:

```toml
MODEL_URL = "https://huggingface.co/Laboni36/satellite-damage-detection-models/resolve/main/damage_models.pkl"
BUILDING_MODEL_URL = "https://huggingface.co/Laboni36/satellite-damage-detection-models/resolve/main/whu_building_unetpp_effnetb4_fp16.onnx"
```

## Licensing & Attribution

- **Building Segmentation Model:** Derived from [giswqs/whu-building-unetplusplus-efficientnet-b4](https://huggingface.co/giswqs/whu-building-unetplusplus-efficientnet-b4), licensed under the **Apache License 2.0**.
- **Sample Satellite Assets:** Bundled `guatemala-volcano` sample files originate from the **xBD (xView2) Dataset** using **Maxar / DigitalGlobe Open Data Program** imagery (non-commercial academic/research use under **CC BY-NC-SA 4.0**).
