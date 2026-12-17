"""Minimalist, mobile-friendly multilingual Streamlit diabetic retinopathy screening UI."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import List, Optional, Tuple

import streamlit as st
import torch

from src.clinical_report import (
    DIABETES_TYPE_CODES,
    LAST_EXAM_CODES,
    SMOKING_CODES,
    SYMPTOM_CODES,
    YES_NO_CODES,
    DetailedReport,
    PatientContext,
    build_detailed_report,
    build_report_pdf_bytes,
)
from src.config import BEST_MODEL_PATH, EVAL_METRICS_PATH, IMAGE_SIZE
from src.i18n import (
    SUPPORTED_LANGUAGES,
    get_language_names,
    t,
    translate_rejection_reason,
)
from src.inference import screen_uploaded_bytes
from src.model import load_checkpoint
from src.preprocess import crop_black_borders, load_rgb_image, pad_to_square

try:
    from src.lesion_model import (
        DEFAULT_LESION_MODEL_PATH,
        load_lesion_checkpoint,
        render_lesion_overlay,
    )
    from src.lesion_train import extract_flagged_lesions, infer_lesion_overlays_from_pil

    _LESION_MODULE_AVAILABLE = True
except ImportError:
    DEFAULT_LESION_MODEL_PATH = None  # type: ignore[assignment]
    _LESION_MODULE_AVAILABLE = False

_INIT_LANG = (
    st.session_state.get("ui_lang", "en")
    if st.session_state.get("ui_lang") in SUPPORTED_LANGUAGES
    else "en"
)

st.set_page_config(
    page_title=t(_INIT_LANG, "app.page_title"),
    layout="centered",
    initial_sidebar_state="collapsed",
)

MINIMAL_CSS = """
<style>
#MainMenu,
footer,
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stDeployButton"],
[data-testid="stDecoration"],
header[data-testid="stHeader"] {
    display: none !important;
    visibility: hidden !important;
}

:root {
    --accent: #2563eb;
}

.stApp {
    background-color: #ffffff;
    color: #111827;
}

.block-container {
    max-width: 580px;
    padding: 2.5rem 1.25rem 3.5rem 1.25rem;
}

[data-testid="stMarkdownContainer"] h1.app-title,
h1.app-title {
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    line-height: 1.22 !important;
    color: #111827;
    margin: 0 !important;
    padding: 0 !important;
}

.app-subtitle {
    font-size: 1rem;
    color: #6b7280;
    margin: 0.25rem 0 1.5rem 0;
}

.upload-label {
    font-size: 0.9rem;
    color: #374151;
    margin: 0 0 0.45rem 0;
    font-weight: 500;
}

/* Force light, high-contrast inputs/selects even under dark OS themes */
[data-testid="stSelectbox"] label,
[data-testid="stSelectbox"] label p,
[data-testid="stNumberInput"] label,
[data-testid="stNumberInput"] label p,
[data-testid="stMultiSelect"] label,
[data-testid="stMultiSelect"] label p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p {
    color: #374151 !important;
}

[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #111827 !important;
    border-color: #d1d5db !important;
}

[data-baseweb="popover"] ul,
[data-baseweb="menu"] {
    background-color: #ffffff !important;
    color: #111827 !important;
}

/* Primary single accent colour on uploader & download buttons; force clean light contrast */
[data-testid="stFileUploader"] section {
    background-color: #fafafa;
    border: 1px dashed #d1d5db;
    border-radius: 12px;
    padding: 1.15rem 1rem;
    color: #374151;
}

[data-testid="stFileUploader"] section small,
[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: #6b7280 !important;
}

[data-testid="stFileUploaderFile"] {
    background-color: #f3f4f6 !important;
    color: #111827 !important;
    border-radius: 8px;
}

[data-testid="stFileUploader"] section:hover,
[data-testid="stFileUploader"] section:focus-within {
    border-color: var(--accent);
}

[data-testid="stFileUploader"] button,
[data-testid="stDownloadButton"] button {
    background-color: #ffffff;
    border-color: var(--accent);
    color: var(--accent);
}

[data-testid="stFileUploader"] button:hover,
[data-testid="stDownloadButton"] button:hover {
    background-color: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
}

div[data-testid="stExpander"] code,
.rejected-card code {
    background-color: #f3f4f6 !important;
    color: #111827 !important;
    padding: 0.1rem 0.35rem;
    border-radius: 4px;
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p {
    color: #111827 !important;
}

.result-card {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-left-width: 4px;
    border-left-style: solid;
    border-radius: 10px;
    padding: 1.25rem 1.35rem;
    margin: 1.5rem 0 0.6rem 0;
}

.accent-refer {
    border-left-color: #dc2626;
}

.accent-clear {
    border-left-color: #16a34a;
}

.accent-unsure {
    border-left-color: #d97706;
}

.result-decision {
    font-size: 1.65rem;
    font-weight: 700;
    line-height: 1.2;
    color: #111827;
    margin: 0 0 0.35rem 0;
}

.result-score {
    font-size: 0.875rem;
    color: #6b7280;
    margin: 0;
}

.rejected-card {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-left: 4px solid #dc2626;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 1.25rem 0 0.75rem 0;
    color: #374151;
    font-size: 0.95rem;
}

.urgent-card {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-left: 4px solid #dc2626;
    border-radius: 10px;
    padding: 0.95rem 1.15rem;
    margin: 0.75rem 0 1.25rem 0;
    color: #111827;
    font-size: 0.9rem;
    line-height: 1.45;
}

.disclaimer-note {
    font-size: 0.8125rem;
    color: #6b7280;
    margin: 0.35rem 0 1.5rem 0;
    line-height: 1.45;
}

/* Keep horizontal blocks side by side cleanly on mobile screens */
[data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap !important;
    gap: 0.75rem !important;
}

/* Header bar: flexible left title + compact top-right language picker */
[data-testid="stHorizontalBlock"]:has(.app-title) {
    align-items: center !important;
}

[data-testid="stHorizontalBlock"]:has(.app-title) > [data-testid="stColumn"]:first-child {
    flex: 1 1 auto !important;
    min-width: 0 !important;
}

[data-testid="stHorizontalBlock"]:has(.app-title) > [data-testid="stColumn"]:last-child {
    flex: 0 0 148px !important;
    width: 148px !important;
    min-width: 136px !important;
}

/* Paired content (Photo / Model attention, lesion toggles): stay 50/50 side by side */
[data-testid="stHorizontalBlock"]:not(:has(.app-title)) > [data-testid="stColumn"] {
    min-width: 0 !important;
    flex: 1 1 50% !important;
}

[data-testid="stImageCaption"] {
    text-align: center;
    color: #6b7280;
    font-size: 0.8125rem;
}

div[data-testid="stExpander"] {
    margin-top: 1.1rem;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    background-color: #ffffff;
}

@media (max-width: 640px) {
    .block-container {
        padding: 1.35rem 1rem 2.5rem 1rem;
    }
    [data-testid="stMarkdownContainer"] h1.app-title,
    h1.app-title {
        font-size: 1.2rem !important;
        line-height: 1.25 !important;
    }
    [data-testid="stHorizontalBlock"]:has(.app-title) > [data-testid="stColumn"]:last-child {
        flex: 0 0 126px !important;
        width: 126px !important;
        min-width: 118px !important;
    }
    [data-testid="stCheckbox"] p {
        font-size: 0.85rem;
    }
    .result-decision {
        font-size: 1.35rem;
    }
}
</style>
"""

DECISION_ACCENTS = {
    "refer": "accent-refer",
    "no_referral": "accent-clear",
    "unsure": "accent-unsure",
}

DECISION_HEADINGS = {
    "refer": (t("en", "decisions.refer"), "accent-refer"),
    "no_referral": (t("en", "decisions.no_referral"), "accent-clear"),
    "unsure": (t("en", "decisions.unsure"), "accent-unsure"),
}

RESULT_NOTE = t("en", "app.disclaimer_line")


@st.cache_resource
def get_loaded_model(model_path_str: str) -> Optional[Tuple[torch.nn.Module, dict]]:
    """Load the trained checkpoint once into memory."""
    path = Path(model_path_str)
    if not path.exists():
        return None
    return load_checkpoint(path, device="cpu")


@st.cache_resource
def get_loaded_lesion_model(model_path_str: str) -> Optional[Tuple[torch.nn.Module, dict]]:
    """Optionally load experimental lesion U-Net; returns None if module or file is missing."""
    if not _LESION_MODULE_AVAILABLE:
        return None
    path = Path(model_path_str)
    if not path.exists():
        return None
    try:
        return load_lesion_checkpoint(path, device="cpu")
    except Exception:  # noqa: BLE001 - main referral app must continue working
        return None


def _render_language_selector(current_lang: str) -> str:
    """Render top-right header with title on the left and native-script language picker on the right."""
    lang_names = get_language_names()
    col_title, col_lang = st.columns([2.2, 1.25], vertical_alignment="center")
    with col_title:
        st.markdown(
            f'<h1 class="app-title">{html.escape(t(current_lang, "app.title"))}</h1>',
            unsafe_allow_html=True,
        )
    with col_lang:
        selected = st.selectbox(
            t(current_lang, "app.language_label"),
            options=list(SUPPORTED_LANGUAGES),
            index=list(SUPPORTED_LANGUAGES).index(current_lang)
            if current_lang in SUPPORTED_LANGUAGES
            else 0,
            format_func=lambda code: lang_names.get(code, code),
            key="ui_lang",
        )
    return str(selected)


def _init_and_sync_saved_widgets(lang_switched: bool) -> None:
    """Initialize defaults and re-push canonical codes on language switches.

    When format_func changes on a language switch, Streamlit only re-serializes
    selected options/chips to the React frontend if the widget value in
    session_state is marked dirty (value_changed). Restoring canonical codes
    from _saved_inputs ensures selectbox, multiselect, and toggle states never
    drop when cycling through multiple languages.
    """
    defaults = {
        "ctx_age": None,
        "ctx_dm_type": DIABETES_TYPE_CODES[0],
        "ctx_dm_duration": None,
        "ctx_hba1c": None,
        "ctx_sbp": None,
        "ctx_dbp": None,
        "ctx_ldl": None,
        "ctx_tg": None,
        "ctx_kidney": YES_NO_CODES[0],
        "ctx_pregnancy": YES_NO_CODES[0],
        "ctx_smoking": SMOKING_CODES[0],
        "ctx_symptoms": [],
        "ctx_last_exam": LAST_EXAM_CODES[0],
        "toggle_haemorrhages": True,
        "toggle_hard_exudates": True,
    }
    saved = st.session_state.get("_saved_inputs")
    if not isinstance(saved, dict):
        saved = dict(defaults)
        st.session_state["_saved_inputs"] = saved

    for key, default_val in defaults.items():
        if lang_switched and key in saved:
            val = saved[key]
            st.session_state[key] = list(val) if isinstance(val, list) else val
        elif key not in st.session_state:
            st.session_state[key] = (
                list(default_val) if isinstance(default_val, list) else default_val
            )


def _save_widget_state(key: str, val: object) -> None:
    saved = st.session_state.setdefault("_saved_inputs", {})
    saved[key] = list(val) if isinstance(val, list) else val


def _render_optional_context(lang: str) -> PatientContext:
    """Render collapsed optional patient risk-factor inputs using stable widget keys."""
    not_provided_ph = t(lang, "form.not_provided")
    with st.expander(t(lang, "app.expander_context"), expanded=False):
        st.caption(t(lang, "app.context_note"))
        age_val = st.number_input(
            t(lang, "form.age_label"),
            min_value=1,
            max_value=120,
            step=1,
            placeholder=not_provided_ph,
            key="ctx_age",
        )
        diabetes_type = st.selectbox(
            t(lang, "form.diabetes_type_label"),
            DIABETES_TYPE_CODES,
            format_func=lambda c: t(lang, f"options.diabetes_type.{c}"),
            key="ctx_dm_type",
        )
        duration_val = st.number_input(
            t(lang, "form.diabetes_duration_label"),
            min_value=0.0,
            max_value=90.0,
            step=0.5,
            placeholder=not_provided_ph,
            key="ctx_dm_duration",
        )
        hba1c_val = st.number_input(
            t(lang, "form.hba1c_label"),
            min_value=3.0,
            max_value=20.0,
            step=0.1,
            placeholder=not_provided_ph,
            key="ctx_hba1c",
        )
        sbp_val = st.number_input(
            t(lang, "form.sbp_label"),
            min_value=50,
            max_value=280,
            step=1,
            placeholder=not_provided_ph,
            key="ctx_sbp",
        )
        dbp_val = st.number_input(
            t(lang, "form.dbp_label"),
            min_value=30,
            max_value=180,
            step=1,
            placeholder=not_provided_ph,
            key="ctx_dbp",
        )
        ldl_val = st.number_input(
            t(lang, "form.ldl_label"),
            min_value=10.0,
            max_value=500.0,
            step=1.0,
            placeholder=not_provided_ph,
            key="ctx_ldl",
        )
        tg_val = st.number_input(
            t(lang, "form.tg_label"),
            min_value=10.0,
            max_value=3000.0,
            step=5.0,
            placeholder=not_provided_ph,
            key="ctx_tg",
        )
        kidney_disease = st.selectbox(
            t(lang, "form.kidney_label"),
            YES_NO_CODES,
            format_func=lambda c: t(lang, f"options.yes_no.{c}"),
            key="ctx_kidney",
        )
        pregnancy = st.selectbox(
            t(lang, "form.pregnancy_label"),
            YES_NO_CODES,
            format_func=lambda c: t(lang, f"options.yes_no.{c}"),
            key="ctx_pregnancy",
        )
        smoking = st.selectbox(
            t(lang, "form.smoking_label"),
            SMOKING_CODES,
            format_func=lambda c: t(lang, f"options.smoking.{c}"),
            key="ctx_smoking",
        )
        visual_symptoms = st.multiselect(
            t(lang, "form.symptoms_label"),
            SYMPTOM_CODES,
            placeholder=not_provided_ph,
            format_func=lambda c: t(lang, f"options.symptoms.{c}"),
            key="ctx_symptoms",
        )
        last_eye_exam = st.selectbox(
            t(lang, "form.last_exam_label"),
            LAST_EXAM_CODES,
            format_func=lambda c: t(lang, f"options.last_exam.{c}"),
            key="ctx_last_exam",
        )

    for k, v in (
        ("ctx_age", age_val),
        ("ctx_dm_type", diabetes_type),
        ("ctx_dm_duration", duration_val),
        ("ctx_hba1c", hba1c_val),
        ("ctx_sbp", sbp_val),
        ("ctx_dbp", dbp_val),
        ("ctx_ldl", ldl_val),
        ("ctx_tg", tg_val),
        ("ctx_kidney", kidney_disease),
        ("ctx_pregnancy", pregnancy),
        ("ctx_smoking", smoking),
        ("ctx_symptoms", list(visual_symptoms)),
        ("ctx_last_exam", last_eye_exam),
    ):
        _save_widget_state(k, v)

    return PatientContext(
        age_years=int(age_val) if age_val is not None else None,
        diabetes_type=diabetes_type,
        diabetes_duration_years=float(duration_val) if duration_val is not None else None,
        hba1c_pct=float(hba1c_val) if hba1c_val is not None else None,
        systolic_bp=int(sbp_val) if sbp_val is not None else None,
        diastolic_bp=int(dbp_val) if dbp_val is not None else None,
        ldl_mg_dl=float(ldl_val) if ldl_val is not None else None,
        triglycerides_mg_dl=float(tg_val) if tg_val is not None else None,
        kidney_disease=kidney_disease,
        pregnancy=pregnancy,
        smoking=smoking,
        visual_symptoms=tuple(visual_symptoms),
        last_eye_exam=last_eye_exam,
    )


def _render_detailed_report(
    report: DetailedReport,
    photo,
    heatmap_overlay,
    lang: str,
) -> None:
    """Render structured report expander and in-memory multilingual PDF download button."""
    with st.expander(t(lang, "app.expander_report"), expanded=False):
        st.markdown(
            f"**{t(lang, 'report.sec_ai_ui')}**\n"
            f"- {report.ai_result_label} (`{report.score_text}`)\n"
            f"- {report.score_note}\n\n"
            f"**{t(lang, 'report.sec_quality_ui')}**\n"
            f"- {report.image_quality_text}\n\n"
            f"**{t(lang, 'report.sec_heatmap_ui')}**\n"
            f"- {report.heatmap_text}"
        )

        if report.lesion_findings:
            lesion_lines = "\n".join(f"- {line}" for line in report.lesion_findings)
            st.markdown(f"**{t(lang, 'report.sec_lesions')}**\n{lesion_lines}")

        rf_lines = []
        for rf in report.risk_factors:
            rf_lines.append(
                f"- **{rf.factor}:** `{rf.value}` — {rf.assessment} ({rf.guideline})"
            )
        st.markdown(f"**{t(lang, 'report.sec_risk_ui')}**\n" + "\n".join(rf_lines))

        st.markdown(
            f"**{t(lang, 'report.sec_rec_ui')}**\n"
            f"- **{report.recommendation_title}:** {report.recommendation_text}"
        )

        lim_lines = "\n".join(f"- {item}" for item in report.limitations_items)
        st.markdown(f"**{t(lang, 'report.sec_limits_ui')}**\n{lim_lines}")

    pdf_bytes = build_report_pdf_bytes(
        report=report,
        photo=photo,
        heatmap_overlay=heatmap_overlay,
        lang=lang,
    )
    st.download_button(
        label=t(lang, "app.download_pdf"),
        data=pdf_bytes,
        file_name=t(lang, "app.pdf_filename"),
        mime="application/pdf",
        key="download_report_pdf",
    )


def _render_details(threshold_refer: float, threshold_low: float, lang: str) -> None:
    """Render collapsed Details section with thresholds, model info, and limitations."""
    with st.expander(t(lang, "app.expander_details"), expanded=False):
        thresh_refer_line = t(lang, "app.details_thresh_refer", refer=f"{threshold_refer:.4f}")
        thresh_unsure_line = t(
            lang,
            "app.details_thresh_unsure",
            low=f"{threshold_low:.4f}",
            refer=f"{threshold_refer:.4f}",
        )
        thresh_clear_line = t(lang, "app.details_thresh_clear", low=f"{threshold_low:.4f}")
        st.markdown(
            f"**{t(lang, 'app.details_thresholds_title')}**\n"
            f"- {thresh_refer_line}\n"
            f"- {thresh_unsure_line}\n"
            f"- {thresh_clear_line}\n\n"
            f"**{t(lang, 'app.details_model_title')}**\n"
            f"- {t(lang, 'app.details_model_line1')}\n"
            f"- {t(lang, 'app.details_model_line2')}\n\n"
            f"**{t(lang, 'app.details_limits_title')}**\n"
            f"- {t(lang, 'app.details_limit_1')}\n"
            f"- {t(lang, 'app.details_limit_2')}\n"
            f"- {t(lang, 'app.details_limit_3')}"
        )
        if EVAL_METRICS_PATH.exists():
            metrics = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
            tm = metrics.get("test_metrics")
            if isinstance(tm, dict):
                stats_line = t(
                    lang,
                    "app.details_test_stats",
                    sensitivity=tm.get("sensitivity"),
                    specificity=tm.get("specificity"),
                    precision=tm.get("precision"),
                    roc_auc=tm.get("roc_auc"),
                )
                st.markdown(f"**{t(lang, 'app.details_test_title')}**\n- {stats_line}")


def main() -> None:
    st.markdown(MINIMAL_CSS, unsafe_allow_html=True)

    current_lang = st.session_state.get("ui_lang", "en")
    if current_lang not in SUPPORTED_LANGUAGES:
        current_lang = "en"
    lang = _render_language_selector(current_lang)

    prev_lang = st.session_state.get("_active_ui_lang", lang)
    lang_switched = lang != prev_lang
    st.session_state["_active_ui_lang"] = lang
    _init_and_sync_saved_widgets(lang_switched=lang_switched)

    st.markdown(
        f'<p class="app-subtitle">{html.escape(t(lang, "app.subtitle"))}</p>',
        unsafe_allow_html=True,
    )

    loaded = get_loaded_model(str(BEST_MODEL_PATH))
    if loaded is None:
        msg = html.escape(t(lang, "app.model_unavailable", folder=BEST_MODEL_PATH.parent.name))
        st.markdown(
            f'<div class="rejected-card">{msg}</div>',
            unsafe_allow_html=True,
        )
        return

    model, payload = loaded
    threshold_refer = float(payload.get("threshold_refer", 0.50))
    threshold_low = float(payload.get("threshold_low", 0.35))
    image_size = int(payload.get("image_size", IMAGE_SIZE))

    st.markdown(
        f'<p class="upload-label">{html.escape(t(lang, "app.upload_prompt"))}</p>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "fundus_photo_uploader",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        label_visibility="collapsed",
        key="fundus_uploader",
    )
    patient_ctx = _render_optional_context(lang)

    if uploaded is None:
        st.session_state.pop("_active_screen_cache", None)
    else:
        raw_bytes = uploaded.getvalue()
        cache_key = (uploaded.file_id, uploaded.name, len(raw_bytes))
        cached = st.session_state.get("_active_screen_cache")
        if cached is not None and cached.get("key") == cache_key:
            res = cached["res"]
            lesion_probs = cached["lesion_probs"]
            flagged_lesions: List[Tuple[str, float, float]] = cached["flagged_lesions"]
            lesion_pix_thresh = cached["lesion_pix_thresh"]
        else:
            with st.spinner(t(lang, "app.spinner_screening")):
                res = screen_uploaded_bytes(
                    raw_bytes=raw_bytes,
                    model=model,
                    threshold_refer=threshold_refer,
                    threshold_low=threshold_low,
                    image_size=image_size,
                    device="cpu",
                )

            lesion_probs = None
            flagged_lesions = []
            lesion_pix_thresh = None
            if res.accepted:
                lesion_bundle = (
                    get_loaded_lesion_model(str(DEFAULT_LESION_MODEL_PATH))
                    if DEFAULT_LESION_MODEL_PATH is not None
                    else None
                )
                if lesion_bundle is not None:
                    lesion_model, lesion_payload = lesion_bundle
                    lesion_pix_thresh = lesion_payload.get(
                        "pixel_thresholds", {"Haemorrhages": 0.5, "Hard Exudates": 0.5}
                    )
                    lesion_area_thresh = lesion_payload.get(
                        "area_thresholds", {"Haemorrhages": 0.0005, "Hard Exudates": 0.0005}
                    )
                    highres_cropped = pad_to_square(crop_black_borders(load_rgb_image(raw_bytes)))
                    with st.spinner(t(lang, "app.spinner_lesions")):
                        lesion_probs, _ = infer_lesion_overlays_from_pil(
                            model=lesion_model,
                            image=highres_cropped,
                            pixel_thresholds=lesion_pix_thresh,
                            area_thresholds=lesion_area_thresh,
                            patch_size=int(lesion_payload.get("patch_size", 512)),
                            max_long_edge=int(lesion_payload.get("max_long_edge", 1536)),
                            device="cpu",
                        )
                        flagged_lesions = extract_flagged_lesions(
                            prob_map=lesion_probs,
                            pixel_thresholds=lesion_pix_thresh,
                            area_thresholds=lesion_area_thresh,
                        )

            st.session_state["_active_screen_cache"] = {
                "key": cache_key,
                "res": res,
                "lesion_probs": lesion_probs,
                "flagged_lesions": flagged_lesions,
                "lesion_pix_thresh": lesion_pix_thresh,
            }

        disclaimer_html = html.escape(t(lang, "app.disclaimer_line"))
        if not res.accepted:
            err_prefix = html.escape(t(lang, "errors.prefix"))
            err_body = html.escape(
                translate_rejection_reason(lang, res.error_message or "", res.quality)
            )
            st.markdown(
                f'<div class="rejected-card">'
                f"<strong>{err_prefix}</strong> {err_body}"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<p class="disclaimer-note">{disclaimer_html}</p>',
                unsafe_allow_html=True,
            )
        else:
            assert res.probability is not None
            heading = html.escape(t(lang, f"decisions.{res.risk_band}"))
            accent_cls = DECISION_ACCENTS.get(res.risk_band, "accent-unsure")
            score_line = html.escape(t(lang, "app.score_line", score=f"{res.probability:.3f}"))
            st.markdown(
                f'<div class="result-card {accent_cls}">'
                f'<div class="result-decision">{heading}</div>'
                f'<p class="result-score">{score_line}</p>'
                f"</div>"
                f'<p class="disclaimer-note">{disclaimer_html}</p>',
                unsafe_allow_html=True,
            )

            lesion_findings = [
                t(
                    lang,
                    "report.lesion_flagged",
                    lesion=t(lang, f"report.lesion_name_{lesion_key}"),
                    area_pct=f"{area_pct:.2f}",
                    peak=f"{peak:.2f}",
                )
                for lesion_key, area_pct, peak in flagged_lesions
            ]

            report = build_detailed_report(
                res,
                patient_ctx,
                lesion_findings=lesion_findings,
                lang=lang,
            )

            if report.urgent_red_flags:
                st.markdown(
                    f'<div class="urgent-card">'
                    f"<strong>{html.escape(report.recommendation_title)}:</strong> "
                    f"{html.escape(report.recommendation_text)}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            col1, col2 = st.columns(2)
            with col1:
                st.image(
                    res.processed_image,
                    caption=t(lang, "app.caption_photo"),
                    width="stretch",
                )
            with col2:
                st.image(
                    res.gradcam_overlay,
                    caption=t(lang, "app.caption_attention"),
                    width="stretch",
                )

            if lesion_probs is not None and res.processed_image is not None:
                st.markdown(f"**{t(lang, 'app.lesions_heading')}**")
                tog_col1, tog_col2 = st.columns(2)
                with tog_col1:
                    show_he = st.toggle(
                        t(lang, "app.toggle_haemorrhages"),
                        key="toggle_haemorrhages",
                    )
                with tog_col2:
                    show_ex = st.toggle(
                        t(lang, "app.toggle_hard_exudates"),
                        key="toggle_hard_exudates",
                    )
                _save_widget_state("toggle_haemorrhages", show_he)
                _save_widget_state("toggle_hard_exudates", show_ex)
                if show_he or show_ex:
                    lesion_overlay = render_lesion_overlay(
                        base_rgb=res.processed_image,
                        prob_map=lesion_probs,
                        show_haemorrhages=show_he,
                        show_hard_exudates=show_ex,
                        pixel_thresholds=lesion_pix_thresh,
                    )
                    st.image(
                        lesion_overlay,
                        caption=t(lang, "app.caption_lesions"),
                        width="stretch",
                    )

            _render_detailed_report(
                report=report,
                photo=res.processed_image,
                heatmap_overlay=res.gradcam_overlay,
                lang=lang,
            )

    _render_details(threshold_refer=threshold_refer, threshold_low=threshold_low, lang=lang)


if __name__ == "__main__":
    main()
