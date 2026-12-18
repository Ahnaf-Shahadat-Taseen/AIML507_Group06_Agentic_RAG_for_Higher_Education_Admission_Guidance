"""Maintainable dark-navy & teal theme tokens and WCAG-AA-compliant CSS for Streamlit."""

from __future__ import annotations

THEME_TOKENS = {
    "bg_main": "#0B1220",
    "bg_sidebar": "#101E35",
    "bg_card": "#15233B",
    "bg_card_elevated": "#1D2D47",
    "text_primary": "#F8FAFC",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
    "accent_teal": "#14B8A6",
    "accent_cyan": "#22D3EE",
    "input_bg": "#FFFFFF",
    "input_text": "#111827",
    "placeholder": "#64748B",
    "primary_btn_bg": "#14B8A6",
    "primary_btn_text": "#062B2A",
    "primary_btn_hover": "#2DD4BF",
    "primary_btn_disabled_bg": "#475569",
    "primary_btn_disabled_text": "#E2E8F0",
    "light_btn_bg": "#EAF2FF",
    "light_btn_text": "#14213D",
    "light_btn_border": "#C9D8EB",
    "light_btn_hover_bg": "#D5E7FF",
    "light_btn_hover_text": "#0B1630",
    "border": "#334155",
    "error": "#FCA5A5",
    "success": "#5EEAD4",
    "warning": "#FDE68A",
}


def get_theme_css() -> str:
    """Return scoped, high-contrast CSS for the Streamlit application."""
    return """
<style>
    /* =======================================================================
       1. Global App & Header Surfaces
       ======================================================================= */
    .stApp {
        background-color: #0B1220;
        color: #F8FAFC;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(11, 18, 32, 0.92);
        border-bottom: 1px solid #1E293B;
    }
    .stApp p, .stApp li, .stApp span, .stApp div {
        color: inherit;
    }
    .stApp a {
        color: #22D3EE;
        text-decoration: underline;
    }
    .stApp a:hover {
        color: #5EEAD4;
    }

    /* =======================================================================
       2. Sidebar Surface & Typography (#101E35 bg, #F8FAFC/#E2E8F0 text)
       ======================================================================= */
    section[data-testid="stSidebar"] {
        background-color: #101E35;
        border-right: 1px solid #334155;
        color: #CBD5E1;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {
        color: #F8FAFC !important;
        font-weight: 700;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] small {
        color: #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        margin-bottom: 0.25rem !important;
    }

    /* =======================================================================
       3. Main Area Widget Labels & Radio Buttons
       ======================================================================= */
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p {
        color: #F1F5F9 !important;
        font-weight: 600 !important;
        font-size: 0.96rem !important;
        margin-bottom: 0.3rem !important;
    }

    div[data-testid="stRadio"] label,
    div[data-testid="stRadio"] p,
    div[data-testid="stRadio"] span {
        color: #F1F5F9 !important;
        font-weight: 500;
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label {
        background-color: #15233B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.45rem 0.7rem;
        margin-bottom: 0.35rem;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label:hover {
        border-color: #14B8A6;
        background-color: #1D2D47;
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
        border-color: #14B8A6;
        background-color: #1D2D47;
        box-shadow: 0 0 0 1px #14B8A6;
    }

    /* =======================================================================
       4. Inputs, Textareas, and Selectboxes (#FFFFFF bg, #111827 text)
       ======================================================================= */
    .stTextArea textarea,
    .stTextInput input {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        caret-color: #111827 !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 8px !important;
        font-size: 0.95rem !important;
    }
    .stTextArea textarea::placeholder,
    .stTextInput input::placeholder {
        color: #64748B !important;
        opacity: 1 !important;
    }
    .stTextArea textarea:focus,
    .stTextInput input:focus {
        border-color: #14B8A6 !important;
        box-shadow: 0 0 0 2px rgba(20, 184, 166, 0.35) !important;
        outline: none !important;
    }
    .stTextArea [data-baseweb="textarea"],
    .stTextInput [data-baseweb="input"] {
        background-color: #FFFFFF !important;
        border-color: #CBD5E1 !important;
        border-radius: 8px !important;
    }

    /* Selectbox closed state */
    .stSelectbox [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 8px !important;
    }
    .stSelectbox [data-baseweb="select"] span,
    .stSelectbox [data-baseweb="select"] div,
    .stSelectbox [data-baseweb="select"] svg {
        color: #111827 !important;
        fill: #111827 !important;
    }
    /* Selectbox dropdown menu */
    ul[data-baseweb="menu"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
    }
    ul[data-baseweb="menu"] li {
        color: #111827 !important;
        background-color: #FFFFFF !important;
    }
    ul[data-baseweb="menu"] li:hover,
    ul[data-baseweb="menu"] li[aria-selected="true"] {
        background-color: #EAF2FF !important;
        color: #0B1630 !important;
    }

    /* =======================================================================
       5. Buttons: Secondary (Example Questions) & Primary (Submit)
       ======================================================================= */
    button[kind="secondary"],
    [data-testid="stBaseButton-secondary"] {
        background-color: #EAF2FF !important;
        color: #14213D !important;
        border: 1px solid #C9D8EB !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        min-height: 2.65rem;
        transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
    }
    button[kind="secondary"] p,
    button[kind="secondary"] span,
    [data-testid="stBaseButton-secondary"] p,
    [data-testid="stBaseButton-secondary"] span {
        color: #14213D !important;
    }
    button[kind="secondary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover {
        background-color: #D5E7FF !important;
        color: #0B1630 !important;
        border-color: #93C5FD !important;
    }
    button[kind="secondary"]:hover p,
    [data-testid="stBaseButton-secondary"]:hover p {
        color: #0B1630 !important;
    }
    button[kind="secondary"]:focus-visible,
    [data-testid="stBaseButton-secondary"]:focus-visible {
        outline: 2px solid #22D3EE !important;
        outline-offset: 2px !important;
    }

    button[kind="primary"],
    [data-testid="stBaseButton-primary"] {
        background-color: #14B8A6 !important;
        color: #062B2A !important;
        border: 1px solid #0D9488 !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        min-height: 2.85rem;
        transition: background-color 0.15s ease;
    }
    button[kind="primary"] p,
    button[kind="primary"] span,
    [data-testid="stBaseButton-primary"] p,
    [data-testid="stBaseButton-primary"] span {
        color: #062B2A !important;
        font-weight: 700 !important;
    }
    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {
        background-color: #2DD4BF !important;
        color: #062B2A !important;
    }
    button[kind="primary"]:focus-visible,
    [data-testid="stBaseButton-primary"]:focus-visible {
        outline: 2px solid #F8FAFC !important;
        outline-offset: 2px !important;
    }
    button[kind="primary"]:disabled,
    [data-testid="stBaseButton-primary"]:disabled {
        background-color: #475569 !important;
        color: #E2E8F0 !important;
        border-color: #64748B !important;
        opacity: 1 !important;
    }
    button[kind="primary"]:disabled p,
    [data-testid="stBaseButton-primary"]:disabled p {
        color: #E2E8F0 !important;
    }

    /* =======================================================================
       6. Hero, Section Cards, Notice Box, Alerts, Expanders, Tabs, Tables
       ======================================================================= */
    .hero-card {
        background: linear-gradient(135deg, #15233B 0%, #1D2D47 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #5EEAD4;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    .kb-badge {
        display: inline-block;
        background-color: rgba(20, 184, 166, 0.18);
        color: #5EEAD4;
        border: 1px solid #14B8A6;
        border-radius: 999px;
        padding: 0.28rem 0.85rem;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .section-card {
        background-color: #15233B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        color: #F8FAFC;
    }
    .section-heading {
        font-size: 1.14rem;
        font-weight: 700;
        color: #22D3EE;
        margin-bottom: 0.65rem;
    }
    .notice-box {
        background-color: #15233B;
        border: 1px solid #334155;
        border-left: 4px solid #14B8A6;
        padding: 0.8rem 1rem;
        border-radius: 8px;
        font-size: 0.86rem;
        color: #CBD5E1;
        line-height: 1.45;
    }
    .notice-box strong {
        color: #F8FAFC;
    }

    /* Checklist Table */
    .checklist-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.92rem;
    }
    .checklist-table th {
        text-align: left;
        background-color: #1D2D47;
        color: #F8FAFC;
        padding: 0.7rem 0.8rem;
        border-bottom: 1px solid #334155;
        font-weight: 600;
    }
    .checklist-table td {
        padding: 0.75rem 0.8rem;
        border-bottom: 1px solid #334155;
        vertical-align: top;
        color: #F8FAFC;
    }
    .checklist-next {
        color: #CBD5E1;
        font-size: 0.84rem;
        display: block;
        margin-top: 0.25rem;
    }

    /* Accessible Status Pills (dark text on high-contrast pastel/bright fills or vice versa) */
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .status-MET { background-color: #134E4A; color: #5EEAD4; border: 1px solid #14B8A6; }
    .status-NOT_MET { background-color: #450A0A; color: #FCA5A5; border: 1px solid #EF4444; }
    .status-ACTION_NEEDED { background-color: #451A03; color: #FDE68A; border: 1px solid #F59E0B; }
    .status-UNKNOWN { background-color: #1E293B; color: #E2E8F0; border: 1px solid #64748B; }
    .status-NOT_APPLICABLE { background-color: #1E293B; color: #CBD5E1; border: 1px solid #475569; }

    /* Expanders, Tabs, Metrics, Alerts */
    [data-testid="stExpander"] {
        background-color: #15233B;
        border: 1px solid #334155;
        border-radius: 10px;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: #F8FAFC !important;
        font-weight: 600;
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: #CBD5E1 !important;
        font-weight: 600;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #22D3EE !important;
        border-bottom-color: #14B8A6 !important;
    }
    [data-testid="stMetric"] {
        background-color: #1D2D47;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
    }
    [data-testid="stMetricLabel"] p {
        color: #CBD5E1 !important;
    }
    [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
    }
    [data-testid="stAlert"] {
        background-color: #15233B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
    }
    [data-testid="stAlert"] p {
        color: #F8FAFC !important;
    }
</style>
"""
