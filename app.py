import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import onnxruntime as ort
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
DEFAULT_DAMAGE_MODEL_PATH = BASE_DIR / "models" / "damage_models.pkl"
DEFAULT_BUILDING_MODEL_PATH = BASE_DIR / "models" / "whu_building_unetpp_effnetb4_fp16.onnx"

PUBLIC_BUILDING_MODEL_URL = (
    "https://huggingface.co/Laboni36/satellite-damage-detection-models/"
    "resolve/main/whu_building_unetpp_effnetb4_fp16.onnx"
)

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

DETECTION_THRESHOLD = 0.25
MIN_POLYGON_AREA_PX = 40.0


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

          .brand-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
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

          .hero-card {
            background: linear-gradient(135deg, #0B1F3A 0%, #103B5C 55%, #0D7A7E 100%);
            border-radius: 20px;
            padding: 2.2rem 2.4rem;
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
            margin-bottom: 0.5rem;
          }
          .hero-card h1 {
            color: #FFFFFF;
            font-size: 2.2rem;
            font-weight: 800;
            line-height: 1.18;
            margin: 0 0 0.6rem 0;
            letter-spacing: -0.02em;
          }
          .hero-subtitle {
            color: #E2E8F0;
            font-size: 1.04rem;
            font-weight: 400;
            margin: 0 0 1.2rem 0;
            max-width: 760px;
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

          .ui-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.2rem 1.4rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
          }
          .section-heading {
            color: #0F2942;
            font-size: 1.16rem;
            font-weight: 700;
            margin: 0 0 0.2rem 0;
          }
          .section-sub {
            color: #475569;
            font-size: 0.92rem;
            margin: 0;
          }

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

          .metric-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.05rem 1.1rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            border-top: 4px solid var(--accent, #0284C7);
          }
          .metric-label {
            color: #475569;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.3rem;
          }
          .metric-value {
            color: #0F2942;
            font-size: 1.8rem;
            font-weight: 800;
            line-height: 1.1;
          }
          .metric-sub {
            color: #64748B;
            font-size: 0.77rem;
            margin-top: 0.28rem;
          }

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

          .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0D9488 0%, #0284C7 100%);
            border: none;
            color: #FFFFFF;
            border-radius: 12px;
            min-height: 2.95rem;
            font-weight: 700;
            font-size: 0.98rem;
            box-shadow: 0 6px 18px rgba(2, 132, 199, 0.22);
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
# Path discovery, metadata, and cached model download/loading
# ---------------------------------------------------------------------------
def _is_skipped_path(path: Path) -> bool:
    return any(part in SKIP_SEARCH_DIRS for part in path.parts)


def find_demo_dir() -> Optional[Path]:
    required_files = ("pre_disaster.png", "post_disaster.png")
    candidates = [
        BASE_DIR / "satellite_website_assets" / "demo_data",
        BASE_DIR / "satellite_website_assets" / "demodata",
        BASE_DIR / "satalite website asset" / "demodata",
        BASE_DIR / "satalite website asset" / "demo_data",
        BASE_DIR / "assets" / "demo_data",
    ]
    for folder in candidates:
        if folder.is_dir() and all((folder / name).is_file() for name in required_files):
            return folder
    for img_path in BASE_DIR.rglob("post_disaster.png"):
        if _is_skipped_path(img_path):
            continue
        folder = img_path.parent
        if all((folder / name).is_file() for name in required_files):
            return folder
    return None


def find_metadata_path() -> Optional[Path]:
    candidates = [
        BASE_DIR / "satellite_website_assets" / "metadata.json",
        BASE_DIR / "satalite website asset" / "metadata.json",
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


def _get_configured_value(key: str, default: Optional[str] = None) -> Optional[str]:
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key, "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass
    return default


def download_file_if_missing(target_path: Path, url: Optional[str], label: str) -> Path:
    if target_path.is_file() and target_path.stat().st_size > 0:
        return target_path
    if not url:
        raise FileNotFoundError(
            f"{label} not found at '{target_path}' and no download URL was configured."
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "SatelliteDamageDetectionApp/2.0"},
        )
        with urllib.request.urlopen(req, timeout=240) as resp, open(temp_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if temp_path.stat().st_size == 0:
            raise ValueError(f"Downloaded {label} file is empty.")
        temp_path.replace(target_path)
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download {label}. Verify your network connection and configured URL."
        ) from exc

    return target_path


def _load_joblib_with_xgb_compat(path: Path) -> Dict[str, Any]:
    """Load saved joblib bundle with UBJSON Booster fallback across XGBoost versions."""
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


@st.cache_resource(show_spinner="Loading damage classification models...")
def load_damage_bundle(model_path_str: str) -> Dict[str, Any]:
    url = _get_configured_value("MODEL_URL")
    path = download_file_if_missing(Path(model_path_str), url, "damage classification models")
    bundle = _load_joblib_with_xgb_compat(path)
    required = {"random_forest", "xgboost", "feature_columns", "class_names"}
    missing = required.difference(bundle.keys())
    if missing:
        raise ValueError(f"Model bundle is missing keys: {sorted(missing)}")

    metadata = load_metadata()
    if metadata is not None:
        meta_features = list(metadata.get("feature_columns", []))
        if meta_features and meta_features != list(bundle["feature_columns"]):
            raise ValueError("Feature column mismatch between metadata.json and damage_models.pkl.")
    return bundle


@st.cache_resource(show_spinner="Loading pretrained WHU building segmentation model (ONNX)...")
def load_building_detector_session(onnx_path_str: str) -> ort.InferenceSession:
    url = _get_configured_value("BUILDING_MODEL_URL", default=PUBLIC_BUILDING_MODEL_URL)
    path = download_file_if_missing(Path(onnx_path_str), url, "building segmentation ONNX model")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------------------
# Image loading, spatial validation & ORB/SIFT+RANSAC alignment
# ---------------------------------------------------------------------------
def load_rgb_image(source: Any) -> np.ndarray:
    if hasattr(source, "seek"):
        source.seek(0)
    image = Image.open(source).convert("RGB")
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or array.size == 0:
        raise ValueError("Uploaded file could not be decoded as a valid RGB image.")
    return array


def _structural_corr(a_rgb: np.ndarray, b_rgb: np.ndarray) -> Tuple[float, float]:
    ga = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ga_s = cv2.GaussianBlur(ga, (9, 9), 2.0)
    gb_s = cv2.GaussianBlur(gb, (9, 9), 2.0)
    corr_raw = (
        float(np.corrcoef(ga_s.ravel(), gb_s.ravel())[0, 1])
        if ga_s.std() > 1e-4 and gb_s.std() > 1e-4
        else 0.0
    )
    ea = np.hypot(cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3))
    eb = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
    ea_s = cv2.GaussianBlur(ea, (15, 15), 4.0)
    eb_s = cv2.GaussianBlur(eb, (15, 15), 4.0)
    corr_edge = (
        float(np.corrcoef(ea_s.ravel(), eb_s.ravel())[0, 1])
        if ea_s.std() > 1e-4 and eb_s.std() > 1e-4
        else 0.0
    )
    return corr_raw, corr_edge


def _estimate_affine_candidate(method: str, g1: np.ndarray, g2: np.ndarray) -> Optional[Dict[str, Any]]:
    if method == "ORB":
        detector = cv2.ORB_create(nfeatures=4000)
        norm = cv2.NORM_HAMMING
    else:
        detector = cv2.SIFT_create(nfeatures=2500)
        norm = cv2.NORM_L2

    kp1, des1 = detector.detectAndCompute(g1, None)
    kp2, des2 = detector.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(des1) < 6 or len(des2) < 6:
        return None

    matcher = cv2.BFMatcher(norm)
    raw = matcher.knnMatch(des2, des1, k=2)
    good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
    if len(good) < 6:
        return None

    pts2 = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts1 = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, mask = cv2.estimateAffinePartial2D(
        pts2, pts1, method=cv2.RANSAC, ransacReprojThreshold=5.0, maxIters=3000
    )
    if M is None or mask is None:
        return None

    inliers = int(mask.sum())
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    angle_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    tx, ty = float(M[0, 2]), float(M[1, 2])
    return {
        "method": method,
        "M": M,
        "inliers": inliers,
        "good": len(good),
        "scale": scale,
        "angle": angle_deg,
        "tx": tx,
        "ty": ty,
    }


def validate_and_align_images(
    pre_rgb: np.ndarray,
    post_rgb: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Validate spatial compatibility and align post-disaster imagery onto the
    pre-disaster reference frame using ORB/SIFT + RANSAC and structural checks.
    """
    h1, w1 = pre_rgb.shape[:2]
    h2, w2 = post_rgb.shape[:2]

    if min(h1, w1, h2, w2) < 128:
        raise ValueError("Both images must be at least 128×128 pixels.")

    ar1, ar2 = w1 / h1, w2 / h2
    if abs(ar1 - ar2) / max(ar1, 1e-6) > 0.20:
        raise ValueError(
            f"Aspect ratio mismatch ({w1}×{h1} vs {w2}×{h2}). "
            "Upload paired pre-disaster and post-disaster images covering the same area."
        )

    resized = False
    working_post = post_rgb
    if (h1, w1) != (h2, w2):
        working_post = cv2.resize(post_rgb, (w1, h1), interpolation=cv2.INTER_LINEAR)
        resized = True

    corr_raw_0, corr_edge_0 = _structural_corr(pre_rgb, working_post)

    # Downscale to <=1024px side for fast feature matching while preserving exact transform scale
    max_side = max(h1, w1)
    feat_scale = 1024.0 / max_side if max_side > 1024 else 1.0
    if feat_scale < 1.0:
        fw, fh = int(round(w1 * feat_scale)), int(round(h1 * feat_scale))
        g1_raw = cv2.cvtColor(cv2.resize(pre_rgb, (fw, fh)), cv2.COLOR_RGB2GRAY)
        g2_raw = cv2.cvtColor(cv2.resize(working_post, (fw, fh)), cv2.COLOR_RGB2GRAY)
    else:
        g1_raw = cv2.cvtColor(pre_rgb, cv2.COLOR_RGB2GRAY)
        g2_raw = cv2.cvtColor(working_post, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g1_clahe = clahe.apply(g1_raw)
    g2_clahe = clahe.apply(g2_raw)

    candidates: List[Dict[str, Any]] = []
    for method, img_a, img_b in (("ORB", g1_clahe, g2_clahe), ("SIFT", g1_raw, g2_raw)):
        cand = _estimate_affine_candidate(method, img_a, img_b)
        if cand is not None:
            cand["tx"] /= feat_scale
            cand["ty"] /= feat_scale
            cand["M"] = cand["M"].copy()
            cand["M"][0, 2] /= feat_scale
            cand["M"][1, 2] /= feat_scale
            candidates.append(cand)

    for cand in candidates:
        if cand["inliers"] >= 5 and abs(cand["angle"]) > 25.0 and 0.8 <= cand["scale"] <= 1.25:
            raise ValueError(
                f"Orientation mismatch detected (~{cand['angle']:.1f}° rotation between images). "
                "Please ensure both satellite images share the same north-up orientation."
            )

    valid_cands = [
        c
        for c in candidates
        if c["inliers"] >= 4
        and 0.85 <= c["scale"] <= 1.18
        and abs(c["angle"]) <= 25.0
        and np.hypot(c["tx"], c["ty"]) <= 0.30 * max(h1, w1)
    ]
    best = max(valid_cands, key=lambda c: c["inliers"], default=None)

    aligned_post = working_post
    corr_raw, corr_edge = corr_raw_0, corr_edge_0
    info: Dict[str, Any] = {
        "resized": resized,
        "warped": False,
        "method": "Direct (Already Co-Registered)",
        "inliers": best["inliers"] if best else 0,
        "shift_px": 0.0,
        "angle_deg": 0.0,
    }

    if best is not None:
        shift = float(np.hypot(best["tx"], best["ty"]))
        needs_warp = shift > 2.5 or abs(best["angle"]) > 1.0 or abs(best["scale"] - 1.0) > 0.03
        if needs_warp:
            warped = cv2.warpAffine(
                working_post,
                best["M"],
                (w1, h1),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            cw_raw, cw_edge = _structural_corr(pre_rgb, warped)
            if cw_raw > corr_raw_0 + 0.01 or (best["inliers"] >= 10 and cw_raw >= 0.25):
                aligned_post = warped
                corr_raw, corr_edge = cw_raw, cw_edge
                info.update(
                    {
                        "warped": True,
                        "method": f"{best['method']} + RANSAC",
                        "shift_px": round(shift, 2),
                        "angle_deg": round(best["angle"], 2),
                    }
                )

    info["corr_raw"] = round(corr_raw, 3)
    info["corr_edge"] = round(corr_edge, 3)

    if corr_raw < 0.25 and (info["inliers"] < 8 or corr_edge < 0.08):
        raise ValueError(
            "The uploaded pre-disaster and post-disaster images could not be reliably aligned "
            f"(structural correlation={corr_raw:.2f}, RANSAC inliers={info['inliers']}). "
            "Verify both images show the exact same geographic location and orientation."
        )

    return aligned_post, info


# ---------------------------------------------------------------------------
# Automatic building segmentation (ONNX UNet++ EfficientNet-B4) -> polygons
# ---------------------------------------------------------------------------
def _infer_single_scale_prob(
    sess: ort.InferenceSession,
    img_rgb: np.ndarray,
    window: int = 512,
    overlap: int = 256,
) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    stride = window - overlap
    xs = sorted(set(list(range(0, max(1, w - window + 1), stride)) + [max(0, w - window)]))
    ys = sorted(set(list(range(0, max(1, h - window + 1), stride)) + [max(0, h - window)]))

    prob_acc = np.zeros((h, w), dtype=np.float32)
    weight_acc = np.zeros((h, w), dtype=np.float32)
    wx = np.hanning(window + 2)[1:-1]
    win_weight = np.clip(np.outer(wx, wx).astype(np.float32), 0.05, 1.0)
    input_name = sess.get_inputs()[0].name

    for y0 in ys:
        for x0 in xs:
            crop = img_rgb[y0 : y0 + window, x0 : x0 + window]
            ch, cw = crop.shape[:2]
            if ch < window or cw < window:
                padded = np.zeros((window, window, 3), dtype=np.uint8)
                padded[:ch, :cw] = crop
                crop = padded
            tile = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            logits = sess.run(None, {input_name: tile})[0]
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob = (exp / exp.sum(axis=1, keepdims=True))[0, 1, :ch, :cw]
            wt = win_weight[:ch, :cw]
            prob_acc[y0 : y0 + ch, x0 : x0 + cw] += prob * wt
            weight_acc[y0 : y0 + ch, x0 : x0 + cw] += wt

    return prob_acc / np.maximum(weight_acc, 1e-6)


def detect_building_polygons(
    pre_rgb: np.ndarray,
    sess: ort.InferenceSession,
    threshold: float = DETECTION_THRESHOLD,
    min_area_px: float = MIN_POLYGON_AREA_PX,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, int]:
    """
    Detect building footprints from the pre-disaster image using the pretrained
    WHU UNet++ EfficientNet-B4 ONNX model, returning temporary xBD-compatible
    features.xy annotations, probability map, binary mask, and filtered-out count.
    """
    h, w = pre_rgb.shape[:2]
    p1 = _infer_single_scale_prob(sess, pre_rgb, window=512, overlap=256)

    # Multi-scale 1.5x fusion helps bridge WHU (0.3m aerial) vs satellite GSD differences
    if max(h, w) <= 1536:
        scaled = cv2.resize(
            pre_rgb,
            (int(round(w * 1.5)), int(round(h * 1.5))),
            interpolation=cv2.INTER_LINEAR,
        )
        p2_scaled = _infer_single_scale_prob(sess, scaled, window=512, overlap=128)
        p2 = cv2.resize(p2_scaled, (w, h), interpolation=cv2.INTER_LINEAR)
        prob_map = np.maximum(p1, p2)
    else:
        prob_map = p1

    raw_mask = (prob_map >= threshold).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    xy_items: List[Dict[str, Any]] = []
    filtered_mask = np.zeros((h, w), dtype=np.uint8)
    filtered_out = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            filtered_out += 1
            continue

        perim = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, max(1.0, 0.012 * perim), True)
        if len(approx) < 3 or cv2.contourArea(approx) < min_area_px:
            filtered_out += 1
            continue

        pts = approx.reshape(-1, 2)
        cv2.fillPoly(filtered_mask, [pts], 1)
        closed = np.vstack([pts, pts[0]])
        coord_str = ", ".join(f"{float(x):.2f} {float(y):.2f}" for x, y in closed)
        uid = f"building_{len(xy_items) + 1:03d}"
        xy_items.append(
            {
                "properties": {"feature_type": "building", "uid": uid},
                "wkt": f"POLYGON (({coord_str}))",
            }
        )

    annotation = {"features": {"xy": xy_items}}
    return annotation, prob_map, filtered_mask > 0, filtered_out


def evaluate_detection_against_demo(
    pred_mask: np.ndarray,
    demo_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare automatic pre-disaster detections against internal demo JSON polygons."""
    h, w = pred_mask.shape[:2]
    gt_mask_img = Image.new("L", (w, h), 0)
    gt_draw = ImageDraw.Draw(gt_mask_img)

    gt_building_masks: List[np.ndarray] = []
    for item in demo_json.get("features", {}).get("xy", []):
        if not isinstance(item, dict):
            continue
        if item.get("properties", {}).get("feature_type") != "building":
            continue
        pairs = WKT_NUMBER_PAIR.findall(item.get("wkt", ""))
        if len(pairs) < 4:
            continue
        pts = [(int(round(float(x))), int(round(float(y)))) for x, y in pairs]
        gt_draw.polygon(pts, fill=1)
        single = Image.new("L", (w, h), 0)
        ImageDraw.Draw(single).polygon(pts, fill=1)
        gt_building_masks.append(np.asarray(single) > 0)

    gt_mask = np.asarray(gt_mask_img) > 0
    inter = int(np.logical_and(pred_mask, gt_mask).sum())
    union = int(np.logical_or(pred_mask, gt_mask).sum())
    pred_px = int(pred_mask.sum())
    gt_px = int(gt_mask.sum())

    iou = inter / union if union > 0 else 0.0
    precision = inter / pred_px if pred_px > 0 else 0.0
    recall = inter / gt_px if gt_px > 0 else 0.0
    dice = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Building-level matching (count GT buildings with >=25% overlap with detected mask)
    matched_gt = sum(
        1 for gm in gt_building_masks if (gm & pred_mask).sum() / max(gm.sum(), 1) >= 0.25
    )

    num_labels, comp_labels = cv2.connectedComponents(pred_mask.astype(np.uint8))
    matched_pred = 0
    for lbl in range(1, num_labels):
        cm = comp_labels == lbl
        if (cm & gt_mask).sum() / max(cm.sum(), 1) >= 0.25:
            matched_pred += 1

    bldg_prec = matched_pred / max(num_labels - 1, 1) if num_labels > 1 else 0.0
    bldg_rec = matched_gt / max(len(gt_building_masks), 1) if gt_building_masks else 0.0

    return {
        "pixel_iou": round(iou, 4),
        "pixel_precision": round(precision, 4),
        "pixel_recall": round(recall, 4),
        "pixel_dice": round(dice, 4),
        "gt_buildings": len(gt_building_masks),
        "detected_buildings": max(num_labels - 1, 0),
        "matched_gt_buildings": matched_gt,
        "matched_pred_buildings": matched_pred,
        "building_precision": round(bldg_prec, 4),
        "building_recall": round(bldg_rec, 4),
        "gt_mask": gt_mask,
    }


# ---------------------------------------------------------------------------
# Exact 25-feature extraction & damage classification (preserved from training)
# ---------------------------------------------------------------------------
def extract_building_features(
    pre_image: np.ndarray,
    post_image: np.ndarray,
    annotation: Dict[str, Any],
    feature_columns: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, List[List[Tuple[float, float]]], int]:
    """
    Reproduce the exact 25-feature training pipeline using PIL polygon masks
    and geometric descriptors from features.xy WKT polygons.
    Never uses ground-truth subtype labels.
    """
    if pre_image.shape != post_image.shape:
        raise ValueError("Pre-disaster and aligned post-disaster images must share dimensions.")

    xy_items = annotation.get("features", {}).get("xy", [])
    if not isinstance(xy_items, list) or not xy_items:
        raise ValueError("No building polygons were detected for feature extraction.")

    height, width = post_image.shape[:2]
    rows: List[Dict[str, Any]] = []
    polygons_px: List[List[Tuple[float, float]]] = []
    skipped = 0

    for index, item in enumerate(xy_items):
        properties = item.get("properties", {})
        if not isinstance(properties, dict) or properties.get("feature_type") != "building":
            continue

        wkt = item.get("wkt", "")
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

        pre_pixels = pre_image[y0 : y1 + 1, x0 : x1 + 1][mask_array].astype(np.float32)
        post_pixels = post_image[y0 : y1 + 1, x0 : x1 + 1][mask_array].astype(np.float32)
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
        feature["building_id"] = str(properties.get("uid") or f"building_{index + 1:03d}")
        feature["pixel_count"] = int(len(pre_pixels))

        rows.append(feature)
        polygons_px.append([(float(x), float(y)) for x, y in coords])

    if not rows:
        raise ValueError("No valid building polygons remained after geometry filtering.")

    feature_frame = pd.DataFrame(rows)
    missing_features = [col for col in feature_columns if col not in feature_frame.columns]
    if missing_features:
        raise ValueError(f"Missing expected model features: {missing_features}")

    model_matrix = feature_frame.loc[:, feature_columns].copy()
    model_matrix = model_matrix.replace([np.inf, -np.inf], np.nan)
    if model_matrix.isna().any().any():
        bad_cols = model_matrix.columns[model_matrix.isna().any()].tolist()
        raise ValueError(f"Non-finite values in extracted features: {bad_cols}")

    return feature_frame, model_matrix, polygons_px, skipped


def aligned_probabilities(
    model: Any,
    matrix: pd.DataFrame,
    class_names: List[str],
    label_to_id: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    raw = model.predict_proba(matrix)
    aligned = np.zeros((len(matrix), len(class_names)), dtype=float)
    id_to_label = (
        {int(idx): str(name) for name, idx in label_to_id.items()}
        if label_to_id
        else {idx: name for idx, name in enumerate(class_names)}
    )
    model_classes = getattr(model, "classes_", None)
    if model_classes is None:
        return raw

    for col_idx, raw_class in enumerate(model_classes):
        if isinstance(raw_class, (int, np.integer)) or str(raw_class).isdigit():
            class_label = id_to_label.get(int(raw_class))
        else:
            class_label = str(raw_class)
        if class_label not in class_names:
            raise ValueError(f"Unexpected class label returned by model: {raw_class!r}")
        aligned[:, class_names.index(class_label)] = raw[:, col_idx]
    return aligned


def run_automatic_pipeline(
    pre_rgb: np.ndarray,
    post_rgb: np.ndarray,
    model_choice: str,
    demo_gt_json: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Full pipeline: align images -> detect buildings -> extract 25 features -> classify damage."""
    aligned_post, align_info = validate_and_align_images(pre_rgb, post_rgb)

    detector_sess = load_building_detector_session(str(DEFAULT_BUILDING_MODEL_PATH))
    auto_annotation, prob_map, pred_mask, filtered_out = detect_building_polygons(
        pre_rgb, detector_sess
    )

    demo_eval = (
        evaluate_detection_against_demo(pred_mask, demo_gt_json)
        if demo_gt_json is not None
        else None
    )

    xy_count = len(auto_annotation["features"]["xy"])
    if xy_count == 0:
        raise ValueError(
            "No building footprints were detected in the pre-disaster image above the confidence "
            "threshold. Note: the pretrained WHU detector was trained on 0.3 m/px aerial imagery, "
            "so very coarse satellite imagery, heavy cloud/tree cover, or scenes without buildings "
            "may yield zero detections."
        )

    damage_bundle = load_damage_bundle(str(DEFAULT_DAMAGE_MODEL_PATH))
    feature_columns = list(damage_bundle["feature_columns"])
    class_names = list(damage_bundle["class_names"])
    label_to_id = damage_bundle.get("label_to_id")

    feature_frame, model_matrix, polygons_px, skipped = extract_building_features(
        pre_rgb, aligned_post, auto_annotation, feature_columns
    )

    model = damage_bundle[MODEL_INFO[model_choice]["bundle_key"]]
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
            "area_px2": np.round(feature_frame["polygon_area"], 1),
        }
    )
    for idx, cls_name in enumerate(class_names):
        results[f"prob_{cls_name}"] = np.round(probabilities[:, idx] * 100.0, 2)

    return {
        "results": results,
        "polygons_px": polygons_px,
        "pre_image": pre_rgb,
        "aligned_post_image": aligned_post,
        "align_info": align_info,
        "filtered_out": filtered_out,
        "skipped": skipped,
        "demo_eval": demo_eval,
        "model_name": model_choice,
    }


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------
def build_distribution_chart(results: pd.DataFrame) -> go.Figure:
    counts = results["predicted_class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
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
        xaxis=dict(title="", showgrid=False, tickfont=dict(color="#0F2942", size=12)),
        font=dict(family="Inter, sans-serif", color="#0F2942", size=12),
    )
    return fig


def render_footprint_overlay(
    pre_image: np.ndarray,
    polygons_px: List[List[Tuple[float, float]]],
) -> Image.Image:
    base = Image.fromarray(pre_image).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    for poly in polygons_px:
        pts = [(int(round(x)), int(round(y))) for x, y in poly]
        if len(pts) >= 3:
            draw.polygon(pts, fill=(14, 165, 233, 65), outline=(56, 189, 248, 255))
            draw.line(pts + [pts[0]], fill=(56, 189, 248, 255), width=3)
    return Image.alpha_composite(base, overlay).convert("RGB")


def render_damage_overlay(
    post_image: np.ndarray,
    polygons_px: List[List[Tuple[float, float]]],
    predicted_classes: List[str],
) -> Image.Image:
    base = Image.fromarray(post_image).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    for poly, cls_name in zip(polygons_px, predicted_classes):
        hex_color = CLASS_COLORS.get(cls_name, "#0284C7").lstrip("#")
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
        pts = [(int(round(x)), int(round(y))) for x, y in poly]
        if len(pts) >= 3:
            draw.polygon(pts, fill=(r, g, b, 80), outline=(r, g, b, 245))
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
# UI Layout
# ---------------------------------------------------------------------------
inject_custom_css()

st.markdown(
    """
    <div class="brand-bar">
      <div class="brand-title"><span class="brand-dot"></span> SATELLITE DAMAGE DETECTION</div>
      <div class="brand-pill">Fully Automatic Building Detection + Damage Classification</div>
    </div>
    <div class="hero-card">
      <div class="hero-eyebrow">End-to-End Post-Disaster Remote Sensing</div>
      <h1>Detect Building Damage After Natural Disasters</h1>
      <p class="hero-subtitle">
        Upload only two satellite images—pre-disaster and post-disaster. AI automatically aligns
        imagery, detects building footprints, extracts 25 spatial &amp; spectral features, and
        classifies building damage.
      </p>
      <div class="legend-row">
        <span class="legend-pill"><span class="legend-dot" style="background:#38BDF8;"></span>Auto-Detected Footprints</span>
        <span class="legend-pill"><span class="legend-dot" style="background:#16A34A;"></span>No Damage</span>
        <span class="legend-pill"><span class="legend-dot" style="background:#EAB308;"></span>Minor Damage</span>
        <span class="legend-pill"><span class="legend-dot" style="background:#F97316;"></span>Major Damage</span>
        <span class="legend-pill"><span class="legend-dot" style="background:#DC2626;"></span>Destroyed</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 1. Model Selection
st.markdown(
    """
    <div class="ui-card">
      <div class="section-heading">1. Select Damage Classification Model</div>
      <p class="section-sub">
        Building footprints are detected automatically from the pre-disaster image (WHU UNet++ EfficientNet-B4 ONNX),
        then classified using your selected model.
      </p>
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

# 2. Input Source
st.markdown(
    """
    <div class="ui-card">
      <div class="section-heading">2. Choose Input Source</div>
      <p class="section-sub">Try the included disaster sample or upload any aligned pre-disaster and post-disaster satellite image pair (no JSON required).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_demo, tab_upload = st.tabs(["A. Try Demo", "B. Upload Your Own Images"])

# ---------------------------------------------------------------------------
# Tab A: Try Demo (uses internal demo JSON only for detector evaluation)
# ---------------------------------------------------------------------------
with tab_demo:
    demo_dir = find_demo_dir()
    if demo_dir is None:
        st.error("Demo sample images (`pre_disaster.png`, `post_disaster.png`) were not found.")
    else:
        try:
            demo_pre_img = load_rgb_image(demo_dir / "pre_disaster.png")
            demo_post_img = load_rgb_image(demo_dir / "post_disaster.png")

            demo_gt_json = None
            for json_name in ("pre_disaster.json", "post_disaster.json"):
                candidate_json = demo_dir / json_name
                if candidate_json.is_file():
                    with open(candidate_json, "r", encoding="utf-8") as jf:
                        demo_gt_json = json.load(jf)
                    break

            st.success(
                f"Demo satellite pair ready ({demo_pre_img.shape[1]}×{demo_pre_img.shape[0]} px). "
                "Building footprints will be detected automatically from the pre-disaster image; "
                "internal demo annotations are used only to report detection IoU, precision, and recall."
            )

            p1, p2 = st.columns(2, gap="medium")
            with p1:
                st.image(demo_pre_img, caption="Pre-Disaster Satellite Image (Demo)", width="stretch")
            with p2:
                st.image(demo_post_img, caption="Post-Disaster Satellite Image (Demo)", width="stretch")

            if st.button("Analyze Damage", type="primary", width="stretch", key="btn_analyze_demo"):
                try:
                    with st.spinner(
                        "Validating alignment, detecting buildings automatically, and classifying damage..."
                    ):
                        output = run_automatic_pipeline(
                            demo_pre_img,
                            demo_post_img,
                            model_choice,
                            demo_gt_json=demo_gt_json,
                        )
                        output["mode_label"] = "Demo Dataset (Auto-Detected)"
                        st.session_state["analysis_output"] = output
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")
        except Exception as exc:
            st.error(f"Could not load demo images: {exc}")

# ---------------------------------------------------------------------------
# Tab B: Upload Your Own Two Images (No JSON!)
# ---------------------------------------------------------------------------
with tab_upload:
    st.info(
        "**Two-Image Workflow:** Upload only your **pre-disaster** and **post-disaster** satellite images. "
        "No JSON, GeoJSON, or manual building polygons are needed. Note: the pretrained building detector "
        "was trained on 0.3 m/px WHU aerial imagery, so very coarse satellite resolution or heavy cloud/tree "
        "cover may reduce detection recall.",
        icon="ℹ️",
    )

    u1, u2 = st.columns(2, gap="medium")
    with u1:
        up_pre = st.file_uploader(
            "1. Pre-disaster satellite image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="upload_pre_image",
        )
    with u2:
        up_post = st.file_uploader(
            "2. Post-disaster satellite image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="upload_post_image",
        )

    upload_ready = False
    up_pre_img = None
    up_post_img = None

    if up_pre is not None and up_post is not None:
        try:
            up_pre_img = load_rgb_image(up_pre)
            up_post_img = load_rgb_image(up_post)

            vp1, vp2 = st.columns(2, gap="medium")
            with vp1:
                st.image(
                    up_pre_img,
                    caption=f"Pre-Disaster ({up_pre_img.shape[1]}×{up_pre_img.shape[0]} px)",
                    width="stretch",
                )
            with vp2:
                st.image(
                    up_post_img,
                    caption=f"Post-Disaster ({up_post_img.shape[1]}×{up_post_img.shape[0]} px)",
                    width="stretch",
                )
            upload_ready = True
        except Exception as exc:
            st.error(f"Could not decode uploaded images: {exc}")

    if st.button(
        "Analyze Damage",
        type="primary",
        width="stretch",
        disabled=not upload_ready,
        key="btn_analyze_upload",
    ):
        try:
            with st.spinner(
                "Validating alignment, detecting buildings automatically, and classifying damage..."
            ):
                output = run_automatic_pipeline(
                    up_pre_img,
                    up_post_img,
                    model_choice,
                    demo_gt_json=None,
                )
                output["mode_label"] = "Custom Upload (Two Images Only)"
                st.session_state["analysis_output"] = output
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")


# ---------------------------------------------------------------------------
# Prediction Results Dashboard
# ---------------------------------------------------------------------------
if "analysis_output" in st.session_state:
    out = st.session_state["analysis_output"]
    results: pd.DataFrame = out["results"]
    polygons_px = out["polygons_px"]
    pre_img_arr = out["pre_image"]
    post_img_arr = out["aligned_post_image"]
    align_info = out["align_info"]
    filtered_out = out["filtered_out"]
    skipped = out["skipped"]
    demo_eval = out.get("demo_eval")
    used_model = out["model_name"]
    mode_label = out["mode_label"]

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    align_summary = (
        f"Aligned via {align_info['method']} (shift {align_info['shift_px']} px, {align_info['angle_deg']}°)"
        if align_info["warped"]
        else f"{align_info['method']} (corr={align_info['corr_raw']})"
    )
    st.markdown(
        f"""
        <div class="ui-card">
          <div class="section-heading">3. Prediction Results Dashboard</div>
          <p class="section-sub">
            Source: <b>{mode_label}</b> &nbsp;·&nbsp;
            Model: <b>{used_model}</b> ({MODEL_INFO[used_model]['metrics_text']}) &nbsp;·&nbsp;
            Alignment: <b>{align_summary}</b>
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
        render_metric_card("Total Detected", total_buildings, "#0284C7", "Auto polygons"),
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
                f"{pct:.1f}% of detected",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    # Pre-disaster auto footprints vs Post-disaster damage overlay
    v1, v2 = st.columns(2, gap="medium")
    with v1:
        st.markdown("##### Pre-Disaster · Auto-Detected Buildings")
        st.image(
            render_footprint_overlay(pre_img_arr, polygons_px),
            caption=f"{total_buildings} building footprint(s) detected automatically from pre-disaster imagery",
            width="stretch",
        )
    with v2:
        st.markdown("##### Post-Disaster · Colour-Coded Damage Overlay")
        st.image(
            render_damage_overlay(
                post_img_arr, polygons_px, results["predicted_class"].tolist()
            ),
            caption=f"Damage predictions from {used_model} using 25 extracted features",
            width="stretch",
        )

    # Chart + Pre/Post Raw Comparison
    c_chart, c_comp = st.columns([1.0, 1.0], gap="medium")
    with c_chart:
        st.markdown("##### Damage Class Distribution")
        fig = build_distribution_chart(results)
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})

    with c_comp:
        st.markdown("##### Pre / Post Aligned Image Comparison")
        rc1, rc2 = st.columns(2, gap="small")
        with rc1:
            st.image(pre_img_arr, caption="Pre-Disaster", width="stretch")
        with rc2:
            st.image(post_img_arr, caption="Post-Disaster (Aligned)", width="stretch")

    # Demo benchmark section (only shown when Demo GT is evaluated internally)
    if demo_eval is not None:
        with st.expander("Demo Benchmark: Automatic Building Detector vs Ground-Truth Annotations", expanded=True):
            d1, d2, d3, d4, d5 = st.columns(5, gap="small")
            d1.metric("Pixel IoU", f"{demo_eval['pixel_iou']:.3f}")
            d2.metric("Pixel Precision", f"{demo_eval['pixel_precision']*100:.1f}%")
            d3.metric("Pixel Recall", f"{demo_eval['pixel_recall']*100:.1f}%")
            d4.metric("Dice / F1", f"{demo_eval['pixel_dice']*100:.1f}%")
            d5.metric(
                "Buildings Matched",
                f"{demo_eval['matched_gt_buildings']}/{demo_eval['gt_buildings']}",
            )
            st.caption(
                "Cross-domain note: The pretrained WHU UNet++ detector (Apache-2.0) was trained on "
                "0.3 m/px aerial imagery, whereas the xBD Guatemala Volcano demo pair is 1.35 m/px "
                "WorldView-3 satellite imagery with tree-occluded and edge buildings. Visible roofs "
                f"are detected with high precision ({demo_eval['pixel_precision']*100:.1f}%), while "
                "small or canopy-covered structures have lower recall."
            )

    # Building-level prediction table
    st.markdown("##### Building-Level Predictions")
    display_df = results.rename(
        columns={
            "building_id": "Building ID",
            "predicted_class": "Predicted Class",
            "confidence_percent": "Confidence (%)",
            "area_px2": "Area (px²)",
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
        file_name=f"auto_damage_predictions_{used_model.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        width="stretch",
    )

    if filtered_out > 0 or skipped > 0:
        st.caption(
            f"Filtered {filtered_out} tiny/noise contour(s) (<{int(MIN_POLYGON_AREA_PX)} px²) "
            f"and skipped {skipped} degenerate polygon(s)."
        )

st.markdown(
    """
    <div class="footer-note">
      Satellite Damage Detection · Automatic Building Segmentation (WHU UNet++ EfficientNet-B4, Apache-2.0)
      + 25-Feature Damage Classifiers (Random Forest / XGBoost) ·
      Research prototype: outputs depend on image resolution, cloud cover, and alignment quality.
    </div>
    """,
    unsafe_allow_html=True,
)
