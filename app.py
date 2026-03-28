"""Heart Disease dashboard: UCI dataset (ID 45), insights, and Random Forest risk estimate."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fpdf import FPDF
from sklearn.ensemble import RandomForestClassifier
from ucimlrepo import fetch_ucirepo

FEATURE_COLS = ["age", "sex", "cp", "chol"]
DB_PATH = Path(__file__).resolve().parent / "patient_records.db"

ACCENT = "#0d7377"
ACCENT_MUTED = "#e8f4f5"
NEGATIVE = "#2d6a4f"
POSITIVE = "#9d0208"
PATIENT_LINE = "#7c3aed"


@st.cache_data(ttl=3600, show_spinner="Loading UCI Heart Disease dataset…")
def load_clean_data() -> pd.DataFrame:
    heart = fetch_ucirepo(id=45)
    X = heart.data.features.copy()
    y = heart.data.targets.copy()

    X.columns = X.columns.str.strip().str.lower()
    y.columns = y.columns.str.strip().str.lower()

    target_name = y.columns[0]
    df = X.copy()
    df[target_name] = y[target_name].values

    df = df.replace("?", np.nan)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)
    df["num_binary"] = (df["num"] > 0).astype(int)
    return df


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS patient_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                age REAL NOT NULL,
                sex INTEGER NOT NULL,
                cp REAL NOT NULL,
                chol REAL NOT NULL,
                pred INTEGER NOT NULL,
                p_disease REAL NOT NULL
            )
            """
        )
        conn.commit()


def save_patient_record(
    age: float,
    sex: int,
    cp: float,
    chol: float,
    pred: int,
    p_disease: float,
) -> int:
    init_db()
    created = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO patient_records (created_at, age, sex, cp, chol, pred, p_disease)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (created, age, sex, cp, chol, pred, p_disease),
        )
        conn.commit()
        return int(cur.lastrowid)


def build_pdf_summary(
    record_id: int,
    created_iso: str,
    age: int,
    sex: int,
    cp: int,
    chol: int,
    pred: int,
    p_disease: float,
    cohort_n: int,
) -> bytes:
    sex_lbl = "Male (1)" if sex == 1 else "Female (0)"
    pred_lbl = "Disease (1)" if pred == 1 else "No disease (0)"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Clinical Decision Support", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "Patient summary (educational demo only)", ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 6, f"Record ID: {record_id}", ln=True)
    pdf.cell(0, 6, f"Generated (UTC): {created_iso}", ln=True)
    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Inputs", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 6, f"Age: {age} years", ln=True)
    pdf.cell(0, 6, f"Sex: {sex_lbl}", ln=True)
    pdf.cell(0, 6, f"Chest pain type (cp): {cp}", ln=True)
    pdf.cell(0, 6, f"Cholesterol: {chol} mg/dL", ln=True)
    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Model output (Random Forest)", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 6, f"Predicted class: {pred_lbl}", ln=True)
    pdf.cell(0, 6, f"Estimated P(disease): {p_disease:.1%}", ln=True)
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0,
        5,
        f"Cohort reference: UCI Heart Disease cleaned set (n={cohort_n}). "
        "This document is not for clinical use.",
    )
    out = pdf.output(dest="S")
    return bytes(out) if not isinstance(out, bytes) else out


def build_age_histogram_figure(
    df: pd.DataFrame,
    *,
    compare: bool,
    patient_age: float,
    patient_chol: float,
    patient_sex: int,
    patient_cp: float,
) -> go.Figure:
    fig = px.histogram(
        df,
        x="age",
        color="num_binary",
        barmode="overlay",
        opacity=0.62,
        nbins=20,
        color_discrete_map={0: NEGATIVE, 1: POSITIVE},
        labels={
            "age": "Age (years)",
            "num_binary": "Heart disease",
        },
        title="Age distribution by heart disease status",
    )
    fig.update_layout(
        legend_title_text="Disease (0 = no, 1 = yes)",
        bargap=0.05,
        plot_bgcolor="#fafafa",
        paper_bgcolor="white",
        font=dict(family="DM Sans, sans-serif", size=13, color="#334155"),
        title_font=dict(size=16, color="#0f172a"),
    )

    if compare:
        med_age = float(df["age"].median())
        fig.add_vline(
            x=med_age,
            line_width=2,
            line_dash="dash",
            line_color="#64748b",
            annotation_text=f"Cohort median age ({med_age:.0f})",
            annotation_position="bottom left",
        )
        fig.add_vline(
            x=patient_age,
            line_width=3,
            line_color=PATIENT_LINE,
            annotation_text=f"Patient age ({patient_age:.0f})",
            annotation_position="top right",
        )
        age_pct = 100.0 * (df["age"] <= patient_age).mean()
        chol_pct = 100.0 * (df["chol"] <= patient_chol).mean()
        sex_lbl = "Male" if patient_sex == 1 else "Female"
        note = (
            f"<b>Current patient</b><br>"
            f"{sex_lbl} · cp {int(patient_cp)} · chol {int(patient_chol)} mg/dL<br>"
            f"Age cohort percentile: {age_pct:.0f}% &nbsp;|&nbsp; "
            f"Chol cohort percentile: {chol_pct:.0f}%"
        )
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            text=note,
            showarrow=False,
            align="left",
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font=dict(size=11, color="#0f172a"),
        )
        fig.update_layout(title=dict(text="Age distribution (patient vs cohort)"))

    return fig


def inject_clinical_theme() -> None:
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,600;0,9..40,700;1,9..40,400&display=swap');
            html, body, [class*="css"] {{
                font-family: "DM Sans", "Segoe UI", sans-serif;
            }}
            .block-container {{
                padding-top: 1.25rem;
                padding-bottom: 2rem;
                max-width: 1200px;
            }}
            .cds-hero {{
                display: flex;
                align-items: center;
                gap: 1.25rem;
                background: linear-gradient(135deg, {ACCENT_MUTED} 0%, #ffffff 55%, #f1f5f9 100%);
                border: 1px solid #cbd5e1;
                border-radius: 14px;
                padding: 1.35rem 1.5rem;
                margin-bottom: 1.5rem;
                box-shadow: 0 2px 12px rgba(13, 115, 119, 0.08);
            }}
            .cds-hero-icon {{
                font-size: 2.75rem;
                line-height: 1;
                filter: drop-shadow(0 1px 2px rgba(0,0,0,0.12));
            }}
            .cds-hero h1 {{
                margin: 0;
                font-size: 1.75rem;
                font-weight: 700;
                color: #0f172a;
                letter-spacing: -0.02em;
            }}
            .cds-hero-sub {{
                margin: 0.35rem 0 0 0;
                font-size: 0.95rem;
                color: #475569;
                font-weight: 400;
            }}
            .cds-badge {{
                display: inline-block;
                margin-top: 0.65rem;
                font-size: 0.72rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {ACCENT};
                background: rgba(13, 115, 119, 0.12);
                padding: 0.25rem 0.6rem;
                border-radius: 6px;
            }}
            .cds-section-label {{
                font-size: 0.8rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #64748b;
                margin: 1.75rem 0 0.75rem 0;
            }}
            .cds-disclaimer {{
                background: #fef3c7;
                border: 1px solid #f59e0b;
                border-radius: 10px;
                padding: 1rem 1.15rem;
                margin-top: 2.5rem;
                font-size: 0.9rem;
                color: #78350f;
                line-height: 1.55;
            }}
            .cds-disclaimer strong {{
                color: #92400e;
            }}
            div[data-testid="stSidebarNav"] + section [data-testid="stSidebar"] {{
                border-right: 1px solid #e2e8f0;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="cds-hero">
            <div class="cds-hero-icon" aria-hidden="true">❤️</div>
            <div>
                <h1>Clinical Decision Support</h1>
                <p class="cds-hero-sub">
                    Prototype analytics workspace · UCI Heart Disease (ID 45) · Binary risk stratification
                </p>
                <span class="cds-badge">Medical hackathon demo</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Clinical Decision Support",
        page_icon="❤️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_clinical_theme()

    df = load_clean_data()

    st.markdown('<p class="cds-section-label">Cohort summary</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    disease_rate = 100.0 * df["num_binary"].mean()
    with c1:
        with st.container(border=True):
            st.metric("Mean age", f"{df['age'].mean():.1f}", help="Average age in cleaned cohort (years)")
    with c2:
        with st.container(border=True):
            st.metric("Max cholesterol", f"{int(df['chol'].max())} mg/dL", help="Maximum serum cholesterol in cohort")
    with c3:
        with st.container(border=True):
            st.metric("Cohort size", f"{len(df):,}", help="Records after removing missing values")
    with c4:
        with st.container(border=True):
            st.metric("Disease prevalence", f"{disease_rate:.1f}%", help="Share with any heart disease (binary)")

    st.markdown('<p class="cds-section-label">Data overview</p>', unsafe_allow_html=True)
    st.caption(f"Model features: **{', '.join(FEATURE_COLS)}** · Target: **num** simplified to 0 (no disease) / 1 (disease)")
    with st.expander("Preview cleaned data & statistics"):
        st.dataframe(df.head(20), use_container_width=True)
        st.dataframe(df.describe(), use_container_width=True)

    st.sidebar.markdown("### Patient inputs")
    st.sidebar.caption("Values used for the exploratory risk model below.")
    age_min = int(df["age"].min())
    age_max = int(df["age"].max())
    chol_min = int(df["chol"].min())
    chol_max = int(df["chol"].max())

    age = st.sidebar.slider("Age (years)", min_value=age_min, max_value=age_max, value=int(df["age"].median()))
    sex = st.sidebar.selectbox(
        "Sex",
        options=[0, 1],
        format_func=lambda x: "Male (1)" if x == 1 else "Female (0)",
    )
    cp_values = sorted(df["cp"].dropna().unique().astype(int).tolist())
    cp = st.sidebar.selectbox("Chest pain type (cp)", options=cp_values)
    chol = st.sidebar.number_input(
        "Serum cholesterol (chol)",
        min_value=chol_min,
        max_value=max(chol_max, 600),
        value=int(np.clip(df["chol"].median(), chol_min, chol_max)),
    )

    st.sidebar.markdown("---")
    st.sidebar.caption("Random Forest trained on the fly from cohort features (age, sex, cp, chol).")

    X = df[FEATURE_COLS].to_numpy()
    y = df["num_binary"].to_numpy()
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        random_state=42,
        class_weight="balanced",
    )
    clf.fit(X, y)

    user_x = np.array([[age, sex, cp, chol]], dtype=float)
    proba_row = clf.predict_proba(user_x)[0]
    pred = int(clf.predict(user_x)[0])
    class_to_p = dict(zip(clf.classes_, proba_row))
    p_disease = float(class_to_p[1]) if 1 in class_to_p else 0.0

    st.markdown('<p class="cds-section-label">Data insights</p>', unsafe_allow_html=True)
    compare = st.toggle(
        "Compare to cohort",
        value=False,
        help="Overlay patient age on the age distribution and show cohort percentiles for age and cholesterol.",
    )
    fig = build_age_histogram_figure(
        df,
        compare=compare,
        patient_age=float(age),
        patient_chol=float(chol),
        patient_sex=int(sex),
        patient_cp=float(cp),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<p class="cds-section-label">Model output</p>', unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        with st.container(border=True):
            st.metric(
                "Predicted class (binary num)",
                "Disease (1)" if pred == 1 else "No disease (0)",
            )
    with m2:
        with st.container(border=True):
            st.metric("Estimated P(disease)", f"{p_disease:.1%}")
    st.progress(min(max(p_disease, 0.0), 1.0), text="Calibrated display · not a clinical score")

    st.markdown('<p class="cds-section-label">Documentation</p>', unsafe_allow_html=True)
    doc_a, doc_b = st.columns([1, 1])
    with doc_a:
        save_clicked = st.button("Save patient record", type="primary", help="Persist inputs and model output to local SQLite.")
    pdf_bytes: bytes | None = st.session_state.get("cds_pdf_bytes")
    pdf_name: str = st.session_state.get("cds_pdf_name", "cds_patient_summary.pdf")
    with doc_b:
        st.download_button(
            label="Download PDF summary",
            data=pdf_bytes or b"",
            file_name=pdf_name,
            mime="application/pdf",
            disabled=pdf_bytes is None,
            help="Available after you save a patient record (generates clinician PDF).",
        )

    if save_clicked:
        try:
            rid = save_patient_record(
                float(age),
                int(sex),
                float(cp),
                float(chol),
                int(pred),
                float(p_disease),
            )
            created_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            pdf_raw = build_pdf_summary(
                rid,
                created_iso,
                int(age),
                int(sex),
                int(cp),
                int(chol),
                int(pred),
                float(p_disease),
                len(df),
            )
            st.session_state["cds_pdf_bytes"] = pdf_raw
            st.session_state["cds_pdf_name"] = f"cds_patient_summary_{rid}.pdf"
            st.success(
                f"Record **#{rid}** saved to `{DB_PATH.name}`. Use **Download PDF summary** for a clinician copy."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save record: {exc}")

    st.markdown(
        """
        <div class="cds-disclaimer">
            <strong>Disclaimer:</strong> This application is intended for <strong>educational and hackathon
            demonstration purposes only</strong>. It is not a medical device, does not provide a diagnosis,
            and must not be used for real clinical decision-making, triage, or patient care.
            Always consult qualified healthcare professionals for health concerns.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
