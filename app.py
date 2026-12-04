import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Satellite Damage Detection",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "damage_models.pkl"

CLASS_ORDER = ["no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_LABELS = {
    "no-damage": "No Damage",
    "minor-damage": "Minor Damage",
    "major-damage": "Major Damage",
    "destroyed": "Destroyed",
}
CLASS_COLORS = {
    "no-damage": "#16A34A",
    "minor-damage": "#EAB308",
    "major-damage": "#F97316",
    "destroyed": "#DC2626",
}

MODEL_INFO = {
    "Random Forest": {
        "bundle_key": "random_forest",
        "badge": "Higher Validation Accuracy",
        "metrics_text": "76.50% Validation Accuracy",
        "description": "Ensemble of 300 decision trees; stronger overall classification accuracy.",
    },
    "XGBoost": {
        "bundle_key": "xgboost",
        "badge": "Higher Validation Macro F1",
        "metrics_text": "66.65% Validation Accuracy · 46.80% Macro F1",
        "description": "Gradient-boosted trees (500 estimators); higher macro F1 across damage classes.",
    },
}

SKIP_SEARCH_DIRS = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    "satellite_damage_streamlit_starter",
}

WKT_NUMBER_PAIR = re.compile(
    r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)


# ---------------------------------------------------------------------------
# Custom styling
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

          html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
          }

          .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
          }

          .block-container {
            max-width: 1200px;
            padding-top: 3.4rem;
            padding-bottom: 3.5rem;
          }

          /* Top brand header */
          .brand-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.35rem 0 1rem 0;
          }
          .brand-title {
            font-size: 0.85rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            color: #0F2942;
            text-transform: uppercase;
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
          }
          .brand-dot {
            width: 10px;
            height: 10px;
            border-radius: 999px;
            background: linear-gradient(135deg, #0D9488, #0284C7);
            display: inline-block;
          }
          .brand-pill {
            background: #E0F2FE;
            color: #0369A1;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            border: 1px solid #BAE6FD;
          }

          /* Hero banner */
          .hero-card {
            background: linear-gradient(135deg, #0B1F3A 0%, #103B5C 55%, #0D7A7E 100%);
            border-radius: 20px;
            padding: 2.3rem 2.5rem;
            color: #FFFFFF;
            box-shadow: 0 14px 36px rgba(11, 31, 58, 0.12);
            margin-bottom: 1.5rem;
          }
          .hero-eyebrow {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #5EEAD4;
            margin-bottom: 0.55rem;
          }
          .hero-card h1 {
            color: #FFFFFF;
            font-size: 2.25rem;
            font-weight: 800;
            line-height: 1.18;
            margin: 0 0 0.65rem 0;
            letter-spacing: -0.02em;
          }
          .hero-subtitle {
            color: #E2E8F0;
            font-size: 1.06rem;
            font-weight: 400;
            margin: 0 0 1.25rem 0;
            max-width: 700px;
          }
          .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
          }
          .legend-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.2);
            color: #F8FAFC;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 500;
          }
          .legend-dot {
            width: 8px;
            height: 8px;
            border-radius: 999px;
            display: inline-block;
          }

          /* Cards & sections */
          .ui-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
          }
          .section-heading {
            color: #0F2942;
            font-size: 1.18rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
          }
          .section-sub {
            color: #475569;
            font-size: 0.92rem;
            margin: 0;
          }

          /* Model info cards */
          .model-spec-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0D9488;
            border-radius: 12px;
            padding: 0.85rem 1rem;
          }
          .model-spec-title {
            color: #0F2942;
            font-weight: 700;
            font-size: 0.95rem;
            margin-bottom: 0.2rem;
          }
          .model-spec-meta {
            color: #0F766E;
            font-weight: 600;
            font-size: 0.83rem;
            margin-bottom: 0.2rem;
          }
          .model-spec-desc {
            color: #475569;
            font-size: 0.84rem;
          }

          /* Metric cards */
          .metric-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.1rem 1.15rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            border-top: 4px solid var(--accent, #0284C7);
          }
          .metric-label {
            color: #475569;
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
          }
          .metric-value {
            color: #0F2942;
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1.1;
          }
          .metric-sub {
            color: #64748B;
            font-size: 0.78rem;
            margin-top: 0.3rem;
          }

          /* Tabs styling */
          .stTabs [data-baseweb="tab-list"] {
            gap: 0.6rem;
            background: #EFF4F9;
            padding: 0.35rem;
            border-radius: 14px;
            border: 1px solid #E2E8F0;
          }
          .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 0.55rem 1.15rem;
            font-weight: 600;
            color: #334155;
          }
          .stTabs [aria-selected="true"] {
            background: #FFFFFF !important;
            color: #0F2942 !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.07);
          }

          /* Buttons */
          .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0D9488 0%, #0284C7 100%);
            border: none;
            color: #FFFFFF;
            border-radius: 12px;
            min-height: 2.9rem;
            font-weight: 700;
            font-size: 0.98rem;
            box-shadow: 0 6px 18px rgba(2, 132, 199, 0.22);
            transition: transform 0.12s ease, box-shadow 0.12s ease;
          }
          .stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 22px rgba(2, 132, 199, 0.28);
          }
          .stDownloadButton > button {
            border-radius: 12px;
            min-height: 2.8rem;
            font-weight: 600;
            border: 1px solid #CBD5E1;
          }

          .footer-note {
            text-align: center;
            color: #64748B;
            font-size: 0.84rem;
            margin-top: 2rem;
            padding-top: 1rem;
            border-top: 1px solid #E2E8F0;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Path discovery & metadata loading
# ---------------------------------------------------------------------------
def _is_skipped_path(path: Path) -> bool:
    return any(part in SKIP_SEARCH_DIRS for part in path.parts)


def find_demo_dir() -> Optional[Path]:
    """Locate demo folder containing pre/post images and post_disaster.json."""
    required_files = ("pre_disaster.png", "post_disaster.png", "post_disaster.json")
    candidates = [
        BASE_DIR / "satellite_website_assets" / "demo_data",
        BASE_DIR / "satellite_website_assets" / "demodata",
        BASE_DIR / "satalite website asset" / "demodata",
        BASE_DIR / "satalite website asset" / "demo_data",
        BASE_DIR / "satellite website asset" / "demo_data",
        BASE_DIR / "satellite website asset" / "demodata",
        BASE_DIR / "assets" / "demo_data",
        BASE_DIR / "assets" / "demodata",
    ]
    for folder in candidates:
        if folder.is_dir() and all((folder / name).is_file() for name in required_files):
            return folder

    for json_path in BASE_DIR.rglob("post_disaster.json"):
        if _is_skipped_path(json_path):
            continue
        folder = json_path.parent
        if all((folder / name).is_file() for name in required_files):
            return folder
    return None


def find_metadata_path() -> Optional[Path]:
    candidates = [
        BASE_DIR / "satellite_website_assets" / "metadata.json",
        BASE_DIR / "satalite website asset" / "metadata.json",
        BASE_DIR / "satellite website asset" / "metadata.json",
        BASE_DIR / "assets" / "metadata.json",
        BASE_DIR / "metadata.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    for path in BASE_DIR.rglob("metadata.json"):
        if not _is_skipped_path(path):
            return path
    return None


def load_metadata() -> Optional[Dict[str, Any]]:
    path = find_metadata_path()
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_model_path() -> Path:
    if DEFAULT_MODEL_PATH.is_file():
        return DEFAULT_MODEL_PATH
    for path in BASE_DIR.rglob("damage_models.pkl"):
        if not _is_skipped_path(path):
            return path
    return DEFAULT_MODEL_PATH


def _get_configured_model_url() -> Optional[str]:
    env_url = os.environ.get("MODEL_URL", "").strip()
    if env_url:
        return env_url
    try:
        secret_url = st.secrets.get("MODEL_URL", "")
        if isinstance(secret_url, str) and secret_url.strip():
            return secret_url.strip()
    except Exception:
        pass
    return None


def ensure_model_available(model_path: Path) -> Path:
    """Return local model path, or download from MODEL_URL if configured."""
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    model_url = _get_configured_model_url()
    if not model_url:
        raise FileNotFoundError(
            f"Model file not found at '{model_path.relative_to(BASE_DIR)}'. "
            "Place damage_models.pkl in the models/ directory or configure MODEL_URL "
            "via environment variables or Streamlit secrets."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = model_path.with_suffix(".pkl.tmp")
    try:
        req = urllib.request.Request(
            model_url,
            headers={"User-Agent": "SatelliteDamageDetectionApp/1.0"},
        )
        with urllib.request.urlopen(req, timeout=180) as response, open(temp_path, "wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if temp_path.stat().st_size == 0:
            raise ValueError("Downloaded model file is empty.")
        temp_path.replace(model_path)
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Failed to download the model package from the configured MODEL_URL. "
            "Verify that the hosted URL is reachable and points to damage_models.pkl."
        ) from exc

    return model_path


# ---------------------------------------------------------------------------
# Model loading with cross-version XGBoost fallback
# ---------------------------------------------------------------------------
def _load_joblib_with_xgb_compat(path: Path) -> Dict[str, Any]:
    """Load the saved joblib bundle, handling UBJSON Booster buffers across XGBoost versions."""
    orig_setstate = xgboost.Booster.__setstate__

    def compat_setstate(self: xgboost.Booster, state: Dict[str, Any]) -> None:
        try:
            orig_setstate(self, state)
        except Exception:
            handle_bytes = state.get("handle")
            if not handle_bytes:
                raise
            raw = bytes(handle_bytes)
            model_marker = raw.find(b"Model{")
            if model_marker == -1:
                raise
            model_ubj = raw[model_marker + 5 : -1]
            xgboost.Booster.__init__(self)
            self.load_model(bytearray(model_ubj))
            for key, value in state.items():
                if key != "handle":
                    setattr(self, key, value)

    xgboost.Booster.__setstate__ = compat_setstate
    try:
        return joblib.load(path)
    finally:
        xgboost.Booster.__setstate__ = orig_setstate


@st.cache_resource(show_spinner="Loading trained machine learning models...")
def load_model_bundle(model_path_str: str) -> Dict[str, Any]:
    model_path = ensure_model_available(Path(model_path_str))
    bundle = _load_joblib_with_xgb_compat(model_path)

    if not isinstance(bundle, dict):
        raise ValueError("Loaded model package must be a dictionary.")

    required = {"random_forest", "xgboost", "feature_columns", "class_names"}
    missing = required.difference(bundle.keys())
    if missing:
        raise ValueError(f"Model package is missing required keys: {sorted(missing)}")

    metadata = load_metadata()
    if metadata is not None:
        meta_features = list(metadata.get("feature_columns", []))
        bundle_features = list(bundle["feature_columns"])
        if meta_features and meta_features != bundle_features:
            raise ValueError(
                "Mismatch between metadata.json feature_columns and saved model feature_columns."
            )

    return bundle


# ---------------------------------------------------------------------------
# Image, JSON, and 25-feature extraction pipeline
# ---------------------------------------------------------------------------
def load_rgb_image(source: Any) -> np.ndarray:
    if hasattr(source, "seek"):
        source.seek(0)
    image = Image.open(source).convert("RGB")
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or array.size == 0:
        raise ValueError("Image could not be decoded as a valid non-empty RGB image.")
    return array


def validate_inputs(
    pre_image: np.ndarray,
    post_image: np.ndarray,
    post_annotation: Any,
) -> List[Dict[str, Any]]:
    if pre_image.shape != post_image.shape:
        raise ValueError(
            f"Image dimension mismatch: pre-disaster is {pre_image.shape[1]}x{pre_image.shape[0]} px, "
            f"post-disaster is {post_image.shape[1]}x{post_image.shape[0]} px. Both images must match."
        )

    if not isinstance(post_annotation, dict):
        raise ValueError("Post-disaster JSON must be a JSON object.")

    features_obj = post_annotation.get("features")
    if not isinstance(features_obj, dict):
        raise ValueError("Post-disaster JSON must contain a 'features' object.")

    xy_items = features_obj.get("xy")
    if not isinstance(xy_items, list) or len(xy_items) == 0:
        raise ValueError(
            "Post-disaster JSON must contain a non-empty 'features.xy' building polygon list."
        )

    return xy_items


def extract_building_features(
    pre_image: np.ndarray,
    post_image: np.ndarray,
    post_annotation: Dict[str, Any],
    feature_columns: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, List[List[Tuple[float, float]]], int]:
    """
    Reproduce the exact 25-feature training pipeline using PIL polygon masks
    and geometric properties from post-disaster features.xy WKT polygons.
    Never reads ground-truth subtype labels.
    """
    xy_items = validate_inputs(pre_image, post_image, post_annotation)
    height, width = post_image.shape[:2]

    rows: List[Dict[str, Any]] = []
    polygons_px: List[List[Tuple[float, float]]] = []
    skipped = 0
    building_items_seen = 0

    for index, item in enumerate(xy_items):
        if not isinstance(item, dict):
            skipped += 1
            continue

        properties = item.get("properties", {})
        if not isinstance(properties, dict) or properties.get("feature_type") != "building":
            continue

        building_items_seen += 1
        wkt = item.get("wkt", "")
        if not isinstance(wkt, str) or not wkt.strip():
            skipped += 1
            continue

        coordinate_pairs = WKT_NUMBER_PAIR.findall(wkt)
        if len(coordinate_pairs) < 4:
            skipped += 1
            continue

        coords = np.asarray(coordinate_pairs, dtype=float)
        original_x = coords[:, 0]
        original_y = coords[:, 1]

        if not (np.isfinite(original_x).all() and np.isfinite(original_y).all()):
            skipped += 1
            continue

        x0 = max(0, int(np.floor(original_x.min())))
        x1 = min(width - 1, int(np.ceil(original_x.max())))
        y0 = max(0, int(np.floor(original_y.min())))
        y1 = min(height - 1, int(np.ceil(original_y.max())))

        if x1 <= x0 or y1 <= y0:
            skipped += 1
            continue

        local_polygon = [
            (
                int(round(np.clip(x, 0, width - 1))) - x0,
                int(round(np.clip(y, 0, height - 1))) - y0,
            )
            for x, y in coords
        ]

        mask = Image.new("L", (x1 - x0 + 1, y1 - y0 + 1), 0)
        ImageDraw.Draw(mask).polygon(local_polygon, fill=1)
        mask_array = np.asarray(mask) > 0

        pre_crop = pre_image[y0 : y1 + 1, x0 : x1 + 1]
        post_crop = post_image[y0 : y1 + 1, x0 : x1 + 1]

        pre_pixels = pre_crop[mask_array].astype(np.float32)
        post_pixels = post_crop[mask_array].astype(np.float32)

        if len(pre_pixels) == 0 or len(post_pixels) == 0:
            skipped += 1
            continue

        feature: Dict[str, Any] = {}
        for phase, pixels in (("pre", pre_pixels), ("post", post_pixels)):
            means = pixels.mean(axis=0)
            stds = pixels.std(axis=0)
            for channel_idx, channel in enumerate(("r", "g", "b")):
                feature[f"{phase}_{channel}_mean"] = float(means[channel_idx])
                feature[f"{phase}_{channel}_std"] = float(stds[channel_idx])

            brightness = pixels.mean(axis=1)
            feature[f"{phase}_brightness"] = float(brightness.mean())
            feature[f"{phase}_brightness_std"] = float(brightness.std())

        for channel in ("r", "g", "b"):
            feature[f"delta_{channel}"] = (
                feature[f"post_{channel}_mean"] - feature[f"pre_{channel}_mean"]
            )

        area = 0.5 * abs(
            float(
                np.sum(
                    original_x * np.roll(original_y, -1)
                    - np.roll(original_x, -1) * original_y
                )
            )
        )
        perimeter = float(
            np.sqrt(
                np.diff(np.r_[original_x, original_x[0]]) ** 2
                + np.diff(np.r_[original_y, original_y[0]]) ** 2
            ).sum()
        )
        bbox_width = float(original_x.max() - original_x.min())
        bbox_height = float(original_y.max() - original_y.min())

        feature["polygon_area"] = area
        feature["perimeter"] = perimeter
        feature["bbox_width"] = bbox_width
        feature["bbox_height"] = bbox_height
        feature["aspect_ratio"] = float(bbox_width / (bbox_height + 1e-6))
        feature["compactness"] = float(4.0 * np.pi * area / (perimeter**2 + 1e-6))

        uid = properties.get("uid")
        feature["building_id"] = str(uid) if uid else f"building_{index + 1}"
        feature["pixel_count"] = int(len(pre_pixels))

        rows.append(feature)
        polygons_px.append([(float(x), float(y)) for x, y in coords])

    if building_items_seen == 0:
        raise ValueError(
            "No entries with properties.feature_type == 'building' were found in features.xy."
        )

    if not rows:
        raise ValueError(
            "No valid building polygons could be extracted within the image boundaries."
        )

    feature_frame = pd.DataFrame(rows)
    missing_features = [col for col in feature_columns if col not in feature_frame.columns]
    if missing_features:
        raise ValueError(
            f"Feature extraction mismatch. Missing expected columns: {missing_features}"
        )

    model_matrix = feature_frame.loc[:, feature_columns].copy()
    model_matrix = model_matrix.replace([np.inf, -np.inf], np.nan)
    if model_matrix.isna().any().any():
        bad_cols = model_matrix.columns[model_matrix.isna().any()].tolist()
        raise ValueError(f"Non-finite values encountered in extracted features: {bad_cols}")

    return feature_frame, model_matrix, polygons_px, skipped


# ---------------------------------------------------------------------------
# Prediction & probability alignment
# ---------------------------------------------------------------------------
def aligned_probabilities(
    model: Any,
    matrix: pd.DataFrame,
    class_names: List[str],
    label_to_id: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """Align model.predict_proba columns to the canonical class_names ordering."""
    raw = model.predict_proba(matrix)
    aligned = np.zeros((len(matrix), len(class_names)), dtype=float)

    id_to_label = (
        {int(idx): str(name) for name, idx in label_to_id.items()}
        if label_to_id
        else {idx: name for idx, name in enumerate(class_names)}
    )

    model_classes = getattr(model, "classes_", None)
    if model_classes is None:
        if raw.shape[1] != len(class_names):
            raise ValueError("Model probability output shape does not match class count.")
        return raw

    for col_idx, raw_class in enumerate(model_classes):
        if isinstance(raw_class, (int, np.integer)):
            class_label = id_to_label.get(int(raw_class))
        elif str(raw_class).isdigit():
            class_label = id_to_label.get(int(raw_class))
        else:
            class_label = str(raw_class)

        if class_label not in class_names:
            raise ValueError(f"Unexpected class label returned by model: {raw_class!r}")
        aligned[:, class_names.index(class_label)] = raw[:, col_idx]

    return aligned


def run_prediction(
    bundle: Dict[str, Any],
    pre_image: np.ndarray,
    post_image: np.ndarray,
    post_annotation: Dict[str, Any],
    model_choice: str,
) -> Tuple[pd.DataFrame, List[List[Tuple[float, float]]], int]:
    feature_columns = list(bundle["feature_columns"])
    class_names = list(bundle["class_names"])
    label_to_id = bundle.get("label_to_id")

    feature_frame, model_matrix, polygons_px, skipped = extract_building_features(
        pre_image, post_image, post_annotation, feature_columns
    )

    bundle_key = MODEL_INFO[model_choice]["bundle_key"]
    model = bundle[bundle_key]

    expected_n = getattr(model, "n_features_in_", len(feature_columns))
    if model_matrix.shape[1] != expected_n:
        raise ValueError(
            f"Extracted {model_matrix.shape[1]} features, but {model_choice} expects {expected_n}."
        )

    probabilities = aligned_probabilities(model, model_matrix, class_names, label_to_id)
    predicted_indices = np.argmax(probabilities, axis=1)
    predicted_labels = [class_names[i] for i in predicted_indices]
    confidence_pct = np.round(probabilities.max(axis=1) * 100.0, 2)

    results = pd.DataFrame(
        {
            "building_id": feature_frame["building_id"],
            "predicted_class": predicted_labels,
            "confidence_percent": confidence_pct,
        }
    )
    for idx, cls_name in enumerate(class_names):
        results[f"prob_{cls_name}"] = np.round(probabilities[:, idx] * 100.0, 2)

    return results, polygons_px, skipped


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------
def build_distribution_chart(results: pd.DataFrame) -> go.Figure:
    counts = (
        results["predicted_class"]
        .value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
    )
    total = max(int(counts.sum()), 1)
    labels = [CLASS_LABELS[c] for c in CLASS_ORDER]
    values = [int(counts[c]) for c in CLASS_ORDER]
    colors = [CLASS_COLORS[c] for c in CLASS_ORDER]
    text_labels = [f"{v} ({(v / total) * 100:.1f}%)" for v in values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=1.5)),
                text=text_labels,
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Buildings: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        margin=dict(l=56, r=16, t=28, b=24),
        height=340,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        yaxis=dict(
            title=dict(text="Number of Buildings", font=dict(color="#0F2942", size=12), standoff=14),
            tickfont=dict(color="#334155", size=11),
            automargin=True,
            gridcolor="#E2E8F0",
            zeroline=False,
            dtick=1 if max(values) <= 10 else None,
            range=[0, max(values) * 1.24 + 0.5],
        ),
        xaxis=dict(
            title="",
            showgrid=False,
            tickfont=dict(color="#0F2942", size=12),
        ),
        font=dict(family="Inter, sans-serif", color="#0F2942", size=12),
    )
    return fig


def render_damage_overlay(
    post_image: np.ndarray,
    polygons_px: List[List[Tuple[float, float]]],
    predicted_classes: List[str],
) -> Image.Image:
    """Draw predicted building damage polygons onto a copy of the post-disaster image."""
    base = Image.fromarray(post_image).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    for poly, cls_name in zip(polygons_px, predicted_classes):
        hex_color = CLASS_COLORS.get(cls_name, "#0284C7").lstrip("#")
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
        pts = [(int(round(x)), int(round(y))) for x, y in poly]
        if len(pts) >= 3:
            draw.polygon(pts, fill=(r, g, b, 75), outline=(r, g, b, 240))
            draw.line(pts + [pts[0]], fill=(r, g, b, 255), width=3)

    return Image.alpha_composite(base, overlay).convert("RGB")


def render_metric_card(label: str, value: int, accent: str, subtext: str) -> str:
    return (
        f"<div class='metric-card' style='--accent:{accent};'>"
        f"  <div class='metric-label'>{label}</div>"
        f"  <div class='metric-value'>{value}</div>"
        f"  <div class='metric-sub'>{subtext}</div>"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------
inject_custom_css()

st.markdown(
    """
    <div class="brand-bar">
      <div class="brand-title"><span class="brand-dot"></span> SATELLITE DAMAGE DETECTION</div>
      <div class="brand-pill">Academic ML Prototype · 25 Spatial & Spectral Features</div>
    </div>
    <div class="hero-card">
      <div class="hero-eyebrow">Post-Disaster Remote Sensing</div>
      <h1>Detect Building Damage After Natural Disasters</h1>
      <p class="hero-subtitle">
        AI-powered satellite image analysis for disaster damage assessment.
      </p>
      <div class="legend-row">
        <span class="legend-pill"><span class="legend-dot" style="background:#16A34A;"></span>No Damage</span>
        <span class="legend-pill"><span class="legend-dot" style="background:#EAB308;"></span>Minor Damage</span>
        <span class="legend-pill"><span class="legend-dot" style="background:#F97316;"></span>Major Damage</span>
        <span class="legend-pill"><span class="legend-dot" style="background:#DC2626;"></span>Destroyed</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Model selection card
st.markdown(
    """
    <div class="ui-card">
      <div class="section-heading">1. Select Prediction Model</div>
      <p class="section-sub">Choose between the two trained classifiers evaluated on the project validation split.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_sel, col_rf, col_xgb = st.columns([1.05, 1.0, 1.0], gap="medium")
with col_sel:
    model_choice = st.radio(
        "Model selection",
        options=["Random Forest", "XGBoost"],
        format_func=lambda m: f"{m} ({MODEL_INFO[m]['badge']})",
        label_visibility="collapsed",
        key="selected_model_radio",
    )
with col_rf:
    rf_info = MODEL_INFO["Random Forest"]
    st.markdown(
        f"""
        <div class="model-spec-box">
          <div class="model-spec-title">Random Forest · {rf_info['badge']}</div>
          <div class="model-spec-meta">{rf_info['metrics_text']}</div>
          <div class="model-spec-desc">{rf_info['description']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_xgb:
    xgb_info = MODEL_INFO["XGBoost"]
    st.markdown(
        f"""
        <div class="model-spec-box" style="border-left-color:#0284C7;">
          <div class="model-spec-title">XGBoost · {xgb_info['badge']}</div>
          <div class="model-spec-meta" style="color:#0369A1;">{xgb_info['metrics_text']}</div>
          <div class="model-spec-desc">{xgb_info['description']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

# Main input options
st.markdown(
    """
    <div class="ui-card">
      <div class="section-heading">2. Choose Input Source</div>
      <p class="section-sub">Run instant inference on the bundled disaster sample or upload your own paired imagery and building JSON.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_demo, tab_upload = st.tabs(["A. Try Demo", "B. Upload Your Own Data"])

# ---------------------------------------------------------------------------
# Tab A: Demo Mode
# ---------------------------------------------------------------------------
with tab_demo:
    demo_dir = find_demo_dir()
    if demo_dir is None:
        st.error(
            "Demo dataset files were not found in the workspace. Expected "
            "`pre_disaster.png`, `post_disaster.png`, and `post_disaster.json`."
        )
    else:
        demo_pre_path = demo_dir / "pre_disaster.png"
        demo_post_path = demo_dir / "post_disaster.png"
        demo_json_path = demo_dir / "post_disaster.json"

        try:
            demo_pre_img = load_rgb_image(demo_pre_path)
            demo_post_img = load_rgb_image(demo_post_path)
            with open(demo_json_path, "r", encoding="utf-8") as jf:
                demo_json_data = json.load(jf)
            demo_buildings = sum(
                1
                for item in demo_json_data.get("features", {}).get("xy", [])
                if isinstance(item, dict)
                and item.get("properties", {}).get("feature_type") == "building"
            )
            st.success(
                f"Sample disaster pair loaded ({demo_pre_img.shape[1]}×{demo_pre_img.shape[0]} px, "
                f"{demo_buildings} building polygons in post-disaster JSON). Ready to analyze."
            )

            p1, p2 = st.columns(2, gap="medium")
            with p1:
                st.image(demo_pre_img, caption="Pre-Disaster Satellite Image (Demo)", width="stretch")
            with p2:
                st.image(demo_post_img, caption="Post-Disaster Satellite Image (Demo)", width="stretch")

            if st.button("Analyze Damage", type="primary", width="stretch", key="btn_analyze_demo"):
                try:
                    with st.spinner("Extracting 25 spatial & spectral features and running damage prediction..."):
                        bundle = load_model_bundle(str(find_model_path()))
                        results, polygons_px, skipped = run_prediction(
                            bundle,
                            demo_pre_img,
                            demo_post_img,
                            demo_json_data,
                            model_choice,
                        )
                    st.session_state["analysis_output"] = {
                        "results": results,
                        "polygons_px": polygons_px,
                        "post_image": demo_post_img,
                        "skipped": skipped,
                        "model_name": model_choice,
                        "mode_label": "Demo Dataset",
                    }
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")
        except Exception as exc:
            st.error(f"Could not read demo files: {exc}")

# ---------------------------------------------------------------------------
# Tab B: Upload Your Own Data
# ---------------------------------------------------------------------------
with tab_upload:
    st.info(
        "**JSON format requirement:** Upload a post-disaster JSON containing building polygons under "
        "`features.xy` with WKT `POLYGON ((...))` coordinates aligned to the uploaded images. "
        "A pre-disaster JSON is **not** required for prediction.",
        icon="ℹ️",
    )

    u1, u2, u3 = st.columns(3, gap="medium")
    with u1:
        up_pre = st.file_uploader(
            "Pre-disaster satellite image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="upload_pre_image",
        )
    with u2:
        up_post = st.file_uploader(
            "Post-disaster satellite image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="upload_post_image",
        )
    with u3:
        up_json = st.file_uploader(
            "Post-disaster building JSON",
            type=["json"],
            key="upload_post_json",
            help="xBD-style JSON with features.xy building polygons in WKT format.",
        )

    upload_valid = False
    up_pre_img = None
    up_post_img = None
    up_json_data = None

    if up_pre is not None and up_post is not None:
        try:
            up_pre_img = load_rgb_image(up_pre)
            up_post_img = load_rgb_image(up_post)

            vp1, vp2 = st.columns(2, gap="medium")
            with vp1:
                st.image(up_pre_img, caption=f"Pre-Disaster ({up_pre_img.shape[1]}×{up_pre_img.shape[0]} px)", width="stretch")
            with vp2:
                st.image(up_post_img, caption=f"Post-Disaster ({up_post_img.shape[1]}×{up_post_img.shape[0]} px)", width="stretch")

            if up_pre_img.shape != up_post_img.shape:
                st.error(
                    f"Dimension mismatch: pre-disaster is {up_pre_img.shape[1]}×{up_pre_img.shape[0]} px "
                    f"but post-disaster is {up_post_img.shape[1]}×{up_post_img.shape[0]} px."
                )
            elif up_json is not None:
                up_json.seek(0)
                up_json_data = json.load(up_json)
                xy_items = validate_inputs(up_pre_img, up_post_img, up_json_data)
                b_count = sum(
                    1
                    for item in xy_items
                    if isinstance(item, dict)
                    and item.get("properties", {}).get("feature_type") == "building"
                )
                if b_count == 0:
                    st.error("Uploaded JSON contains features.xy, but no items have feature_type == 'building'.")
                else:
                    st.success(f"All inputs validated ({b_count} building polygon entries detected). Ready to analyze.")
                    upload_valid = True
        except Exception as exc:
            st.error(f"Uploaded file validation error: {exc}")

    if st.button(
        "Analyze Damage",
        type="primary",
        width="stretch",
        disabled=not upload_valid,
        key="btn_analyze_upload",
    ):
        try:
            with st.spinner("Extracting 25 spatial & spectral features and running damage prediction..."):
                bundle = load_model_bundle(str(find_model_path()))
                results, polygons_px, skipped = run_prediction(
                    bundle,
                    up_pre_img,
                    up_post_img,
                    up_json_data,
                    model_choice,
                )
            st.session_state["analysis_output"] = {
                "results": results,
                "polygons_px": polygons_px,
                "post_image": up_post_img,
                "skipped": skipped,
                "model_name": model_choice,
                "mode_label": "Custom Upload",
            }
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")


# ---------------------------------------------------------------------------
# Prediction Results Dashboard
# ---------------------------------------------------------------------------
if "analysis_output" in st.session_state:
    output = st.session_state["analysis_output"]
    results: pd.DataFrame = output["results"]
    polygons_px = output["polygons_px"]
    post_img_arr = output["post_image"]
    skipped = output["skipped"]
    used_model = output["model_name"]
    mode_label = output["mode_label"]

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="ui-card">
          <div class="section-heading">3. Prediction Results Dashboard</div>
          <p class="section-sub">
            Source: <b>{mode_label}</b> &nbsp;·&nbsp;
            Model: <b>{used_model}</b> ({MODEL_INFO[used_model]['metrics_text']}) &nbsp;·&nbsp;
            Buildings Analyzed: <b>{len(results)}</b>
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    counts = results["predicted_class"].value_counts()
    total_buildings = int(len(results))

    # 5 Metric cards
    m_cols = st.columns(5, gap="small")
    m_cols[0].markdown(
        render_metric_card("Total Buildings", total_buildings, "#0284C7", "Valid polygons"),
        unsafe_allow_html=True,
    )
    for idx, cls_name in enumerate(CLASS_ORDER, start=1):
        cnt = int(counts.get(cls_name, 0))
        pct = (cnt / total_buildings * 100.0) if total_buildings else 0.0
        m_cols[idx].markdown(
            render_metric_card(
                CLASS_LABELS[cls_name],
                cnt,
                CLASS_COLORS[cls_name],
                f"{pct:.1f}% of total",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    # Chart + Visual Map Overlay
    c_chart, c_map = st.columns([1.05, 0.95], gap="medium")
    with c_chart:
        st.markdown("##### Damage Class Distribution")
        fig = build_distribution_chart(results)
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})

    with c_map:
        st.markdown("##### Predicted Building Overlay (Post-Disaster)")
        overlay_img = render_damage_overlay(
            post_img_arr,
            polygons_px,
            results["predicted_class"].tolist(),
        )
        st.image(overlay_img, width="stretch")

    # Building-level prediction table
    st.markdown("##### Building-Level Predictions")
    display_df = results.copy()
    display_df = display_df.rename(
        columns={
            "building_id": "Building ID",
            "predicted_class": "Predicted Class",
            "confidence_percent": "Confidence (%)",
            "prob_no-damage": "No Damage (%)",
            "prob_minor-damage": "Minor Damage (%)",
            "prob_major-damage": "Major Damage (%)",
            "prob_destroyed": "Destroyed (%)",
        }
    )
    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Confidence (%)": st.column_config.ProgressColumn(
                "Confidence (%)",
                format="%.2f%%",
                min_value=0.0,
                max_value=100.0,
            ),
        },
    )

    csv_bytes = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Results as CSV",
        data=csv_bytes,
        file_name=f"damage_predictions_{used_model.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        width="stretch",
    )

    if skipped > 0:
        st.warning(
            f"{skipped} annotation(s) were skipped because their polygons were degenerate or outside the image bounds."
        )

st.markdown(
    """
    <div class="footer-note">
      Satellite Damage Detection · Academic Disaster Assessment Prototype ·
      Predictions reflect statistical model outputs on extracted polygon features, not verified ground truth.
    </div>
    """,
    unsafe_allow_html=True,
)
