from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from preprocessing import preprocess_disaster_data


st.set_page_config(
    page_title="Intelijen Bencana Global (1900–2021)",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Palet warna modern & cerah dengan kontras tinggi
THEMES = {
    "Modern Slate Blue (Terang-Sejuk)": {
        "bg_main": "#16263E",
        "bg_sidebar": "#1D3252",
        "card_bg": "#233C61",
        "card_bg_alt": "#2B4873",
        "border": "#4A70A6",
        "grid": "#385987",
        "blue_primary": "#3B82F6",
        "cyan_accent": "#38BDF8",
        "orange_accent": "#FB923C",
        "red_accent": "#F87171",
        "emerald_accent": "#34D399",
        "text_main": "#FFFFFF",
        "text_muted": "#E2E8F0",
        "plotly_template": "plotly_dark",
    },
    "Clean Daylight (Latar Putih Cerah)": {
        "bg_main": "#F1F5F9",
        "bg_sidebar": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "card_bg_alt": "#F8FAFC",
        "border": "#CBD5E1",
        "grid": "#E2E8F0",
        "blue_primary": "#2563EB",
        "cyan_accent": "#0284C7",
        "orange_accent": "#EA580C",
        "red_accent": "#DC2626",
        "emerald_accent": "#059669",
        "text_main": "#0F172A",
        "text_muted": "#334155",
        "plotly_template": "plotly_white",
    },
}

DISASTER_COLOR_MAP = {
    "Banjir": "#38BDF8",
    "Badai": "#818CF8",
    "Gempa Bumi": "#F87171",
    "Kekeringan": "#FB923C",
    "Wabah / Epidemi": "#F472B6",
    "Suhu Ekstrem": "#FBBF24",
    "Tanah Longsor": "#2DD4BF",
    "Kebakaran Hutan": "#FB7185",
    "Aktivitas Vulkanik": "#EF4444",
    "Pergerakan Tanah Kering": "#C084FC",
    "Luapan Danau Glasial": "#22D3EE",
    "Serangan Hama Serangga": "#A3E635",
    "Kabut Tebal": "#CBD5E1",
    "Tumbukan Benda Antariksa": "#E879F9",
    "Insiden Satwa": "#FDBA74",
    "Flood": "#38BDF8",
    "Storm": "#818CF8",
    "Earthquake": "#F87171",
    "Drought": "#FB923C",
    "Epidemic": "#F472B6",
    "Extreme temperature": "#FBBF24",
    "Landslide": "#2DD4BF",
    "Wildfire": "#FB7185",
    "Volcanic activity": "#EF4444",
    "Mass movement (dry)": "#C084FC",
    "Glacial lake outburst": "#22D3EE",
    "Fog": "#CBD5E1",
}


def get_theme() -> Dict[str, str]:
    choice = st.session_state.get("ui_theme", "Modern Slate Blue (Terang-Sejuk)")
    return THEMES.get(choice, THEMES["Modern Slate Blue (Terang-Sejuk)"])


def inject_custom_css(t: Dict[str, str]) -> None:
    st.markdown(
        f"""
        <style>
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
                background-color: {t['bg_main']} !important;
                color: {t['text_main']} !important;
            }}
            [data-testid="stHeader"] {{
                background: transparent !important;
            }}

            /* --- MODERN SIDEBAR --- */
            section[data-testid="stSidebar"] {{
                background: linear-gradient(180deg, {t['bg_sidebar']} 0%, {t['bg_main']} 100%) !important;
                border-right: 1px solid {t['border']} !important;
            }}
            section[data-testid="stSidebar"] .block-container {{
                padding: 1.15rem 1rem 1.8rem 1rem !important;
            }}

            .sb-brand {{
                background: linear-gradient(135deg, {t['card_bg']} 0%, {t['card_bg_alt']} 100%);
                border: 1px solid {t['border']};
                border-left: 4px solid {t['cyan_accent']};
                border-radius: 12px;
                padding: 12px 14px;
                margin-bottom: 12px;
                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.14);
            }}
            .sb-brand-title {{
                font-size: 1.02rem;
                font-weight: 800;
                color: {t['text_main']} !important;
                letter-spacing: -0.01em;
                margin: 0;
                line-height: 1.25;
            }}
            .sb-brand-sub {{
                font-size: 0.75rem;
                color: {t['text_muted']} !important;
                margin-top: 4px;
                line-height: 1.35;
            }}
            .sb-section-label {{
                font-size: 0.69rem;
                font-weight: 800;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: {t['cyan_accent']} !important;
                margin: 12px 0 6px 2px;
            }}

            /* Radio navigasi bergaya pill modern */
            section[data-testid="stSidebar"] [role="radiogroup"] {{
                gap: 5px !important;
            }}
            section[data-testid="stSidebar"] [role="radiogroup"] > label {{
                background-color: transparent !important;
                border: 1px solid transparent !important;
                border-radius: 10px !important;
                padding: 7px 11px !important;
                margin: 0 !important;
                cursor: pointer !important;
                transition: all 0.16s ease !important;
            }}
            section[data-testid="stSidebar"] [role="radiogroup"] > label:hover {{
                background-color: {t['card_bg']} !important;
                border-color: {t['border']} !important;
                transform: translateX(2px);
            }}
            section[data-testid="stSidebar"] [role="radiogroup"] > label[data-checked="true"] {{
                background: linear-gradient(90deg, {t['card_bg_alt']} 0%, {t['card_bg']} 100%) !important;
                border: 1px solid {t['cyan_accent']} !important;
                box-shadow: 0 2px 8px rgba(56, 189, 248, 0.15);
            }}
            section[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child {{
                display: none !important;
            }}
            section[data-testid="stSidebar"] [role="radiogroup"] label p {{
                font-size: 0.84rem !important;
                font-weight: 600 !important;
                color: {t['text_main']} !important;
            }}

            /* Tombol di sidebar */
            section[data-testid="stSidebar"] .stButton > button {{
                background-color: {t['card_bg']} !important;
                color: {t['text_main']} !important;
                border: 1px solid {t['border']} !important;
                border-radius: 8px !important;
                font-size: 0.76rem !important;
                font-weight: 700 !important;
                padding: 0.36rem 0.5rem !important;
                white-space: nowrap !important;
                overflow: hidden !important;
                text-overflow: ellipsis !important;
                transition: all 0.15s ease !important;
            }}
            section[data-testid="stSidebar"] .stButton > button:hover {{
                background-color: {t['card_bg_alt']} !important;
                border-color: {t['cyan_accent']} !important;
                color: {t['cyan_accent']} !important;
            }}

            /* Tombol download CSV utama di sidebar */
            section[data-testid="stSidebar"] .stDownloadButton > button {{
                background: linear-gradient(135deg, {t['blue_primary']} 0%, {t['cyan_accent']} 100%) !important;
                color: #FFFFFF !important;
                border: none !important;
                border-radius: 10px !important;
                font-size: 0.80rem !important;
                font-weight: 700 !important;
                padding: 0.5rem 0.75rem !important;
                box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
                transition: all 0.15s ease !important;
            }}
            section[data-testid="stSidebar"] .stDownloadButton > button p {{
                color: #FFFFFF !important;
            }}
            section[data-testid="stSidebar"] .stDownloadButton > button:hover {{
                filter: brightness(1.07);
                transform: translateY(-1px);
            }}

            /* Slider di sidebar */
            section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"] {{
                color: {t['cyan_accent']} !important;
                font-weight: 700 !important;
                font-size: 0.78rem !important;
            }}
            section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {{
                background-color: {t['cyan_accent']} !important;
                border: 2px solid {t['text_main']} !important;
                width: 16px !important;
                height: 16px !important;
            }}

            /* Expander & divider di sidebar */
            section[data-testid="stSidebar"] [data-testid="stExpander"] {{
                background-color: {t['card_bg']} !important;
                border: 1px solid {t['border']} !important;
                border-radius: 10px !important;
            }}
            section[data-testid="stSidebar"] hr {{
                margin: 0.75rem 0 !important;
                border-color: {t['grid']} !important;
                opacity: 0.7;
            }}

            /* --- GLOBAL & KONTEN UTAMA --- */
            .stApp p, .stApp span, .stApp label, .stApp div, .stApp li,
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] span,
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] div,
            [data-testid="stMarkdownContainer"] p,
            [data-testid="stMarkdownContainer"] li,
            [data-testid="stWidgetLabel"] label,
            [data-testid="stWidgetLabel"] p {{
                color: {t['text_main']} !important;
            }}

            .stCaption, [data-testid="stCaptionContainer"] {{
                color: {t['text_muted']} !important;
            }}

            [role="radiogroup"] label p,
            [data-testid="stCheckbox"] label p {{
                color: {t['text_main']} !important;
                font-weight: 500 !important;
            }}

            .stButton > button, .stDownloadButton > button {{
                background-color: {t['card_bg_alt']} !important;
                color: {t['text_main']} !important;
                border: 1px solid {t['border']} !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
                padding: 0.35rem 0.6rem !important;
                white-space: nowrap !important;
            }}
            .stButton > button:hover, .stDownloadButton > button:hover {{
                border-color: {t['cyan_accent']} !important;
                color: {t['cyan_accent']} !important;
            }}

            [data-baseweb="select"] > div {{
                background-color: {t['card_bg']} !important;
                border-color: {t['border']} !important;
                border-radius: 8px !important;
            }}
            [data-baseweb="select"] span,
            [data-baseweb="select"] div,
            [data-baseweb="select"] input {{
                color: {t['text_main']} !important;
            }}
            [data-baseweb="tag"] {{
                background-color: {t['blue_primary']} !important;
                color: #FFFFFF !important;
                border-radius: 6px !important;
            }}
            [data-baseweb="tag"] span {{
                color: #FFFFFF !important;
            }}

            .kpi-card {{
                background: linear-gradient(145deg, {t['card_bg']} 0%, {t['card_bg_alt']} 100%);
                border: 1px solid {t['border']};
                border-top: 4px solid {t['cyan_accent']};
                border-radius: 14px;
                padding: 16px 18px;
                margin-bottom: 12px;
                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.16);
            }}
            .kpi-card.accent-orange {{
                border-top-color: {t['orange_accent']};
            }}
            .kpi-card.accent-red {{
                border-top-color: {t['red_accent']};
            }}
            .kpi-card.accent-emerald {{
                border-top-color: {t['emerald_accent']};
            }}
            .kpi-title {{
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {t['text_muted']} !important;
                margin-bottom: 6px;
                font-weight: 700;
            }}
            .kpi-value {{
                font-size: 1.6rem;
                font-weight: 800;
                color: {t['text_main']} !important;
                line-height: 1.2;
            }}
            .kpi-sub {{
                font-size: 0.80rem;
                color: {t['text_muted']} !important;
                margin-top: 6px;
            }}

            .insight-box {{
                background-color: {t['card_bg']};
                border: 1px solid {t['border']};
                border-left: 4px solid {t['cyan_accent']};
                border-radius: 12px;
                padding: 16px 20px;
                margin-top: 6px;
                margin-bottom: 14px;
            }}
            .banner-filter {{
                background-color: {t['card_bg']};
                border: 1px solid {t['border']};
                border-radius: 10px;
                padding: 10px 16px;
                margin-bottom: 14px;
                font-size: 0.90rem;
                color: {t['text_main']} !important;
            }}
            .section-note {{
                color: {t['text_muted']} !important;
                font-size: 0.92rem;
                margin-top: -6px;
                margin-bottom: 14px;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_number(val: float, decimals: int = 0) -> str:
    if pd.isna(val):
        return "N/A"
    if decimals == 0:
        return f"{val:,.0f}"
    return f"{val:,.{decimals}f}"


def format_million_usd(val_million: float) -> str:
    if pd.isna(val_million):
        return "N/A"
    if abs(val_million) >= 1_000_000:
        return f"${val_million / 1_000_000:,.2f} Triliun USD"
    if abs(val_million) >= 1_000:
        return f"${val_million / 1_000:,.2f} Miliar USD"
    return f"${val_million:,.2f} Juta USD"


def render_kpi_card(title: str, value: str, subtitle: str = "", accent: str = "blue") -> None:
    accent_class = ""
    if accent == "orange":
        accent_class = "accent-orange"
    elif accent == "red":
        accent_class = "accent-red"
    elif accent == "emerald":
        accent_class = "accent-emerald"

    st.markdown(
        f"""
        <div class="kpi-card {accent_class}">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, height: int = 410, title: str = "") -> go.Figure:
    t = get_theme()
    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor=t["card_bg"],
        plot_bgcolor=t["card_bg"],
        font=dict(color=t["text_main"], size=12),
        title=dict(text=title, font=dict(size=15, color=t["text_main"]), x=0.015),
        height=height,
        margin=dict(l=24, r=24, t=52 if title else 30, b=30),
        hoverlabel=dict(bgcolor=t["card_bg_alt"], font_color=t["text_main"], bordercolor=t["cyan_accent"]),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=t["text_main"])),
    )
    fig.update_xaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], tickfont=dict(color=t["text_muted"]))
    fig.update_yaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], tickfont=dict(color=t["text_muted"]))
    return fig


@st.cache_data(show_spinner="Memuat dan memproses dataset bencana 1900–2021...")
def load_cached_data() -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    return preprocess_disaster_data(uploaded_file=None, save_processed=True)


def init_filter_state(min_yr: int, max_yr: int) -> None:
    if "year_range" not in st.session_state:
        st.session_state.year_range = (min_yr, max_yr)
    if "selected_types" not in st.session_state:
        st.session_state.selected_types = []
    if "selected_countries" not in st.session_state:
        st.session_state.selected_countries = []
    if "selected_regions" not in st.session_state:
        st.session_state.selected_regions = []
    if "ui_theme" not in st.session_state:
        st.session_state.ui_theme = "Modern Slate Blue (Terang-Sejuk)"


def reset_filters(min_yr: int, max_yr: int) -> None:
    st.session_state.year_range = (min_yr, max_yr)
    st.session_state.selected_types = []
    st.session_state.selected_countries = []
    st.session_state.selected_regions = []


def render_active_filter_banner(df_filtered: pd.DataFrame, total_raw_clean: int) -> None:
    y_min, y_max = st.session_state.year_range
    types_txt = ", ".join(st.session_state.selected_types) if st.session_state.selected_types else "Semua Jenis"
    regions_txt = ", ".join(st.session_state.selected_regions) if st.session_state.selected_regions else "Semua Wilayah"
    countries_txt = ", ".join(st.session_state.selected_countries) if st.session_state.selected_countries else "Semua Negara"
    pct_rows = (len(df_filtered) / total_raw_clean * 100) if total_raw_clean > 0 else 0.0

    st.markdown(
        f"""
        <div class="banner-filter">
            <strong>📌 Cakupan Analisis Aktif:</strong>
            Periode <b>{y_min}–{y_max}</b> &nbsp;|&nbsp;
            Jenis: <b>{types_txt}</b> &nbsp;|&nbsp;
            Wilayah: <b>{regions_txt}</b> &nbsp;|&nbsp;
            Negara: <b>{countries_txt}</b> &nbsp;|&nbsp;
            Data Ditampilkan: <b>{len(df_filtered):,} dari {total_raw_clean:,} kejadian ({pct_rows:.1f}%)</b>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(
    df: pd.DataFrame,
    raw_audit: Dict[str, Any],
    clean_audit: Dict[str, Any],
) -> Tuple[str, pd.DataFrame]:
    min_yr = int(df["Year"].min()) if not df.empty else 1900
    max_yr = int(df["Year"].max()) if not df.empty else 2021
    init_filter_state(min_yr, max_yr)

    cur_start, cur_end = st.session_state.year_range
    clamped_start = max(min_yr, min(int(cur_start), max_yr))
    clamped_end = max(clamped_start, min(int(cur_end), max_yr))
    st.session_state.year_range = (clamped_start, clamped_end)

    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <div class="sb-brand-title">🌍 Intelijen Bencana Global</div>
                <div class="sb-brand-sub">Dashboard Interaktif Bencana Dunia (1900–2021)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sb-section-label">Navigasi Halaman</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigasi Halaman",
            options=[
                "1. Ringkasan Utama",
                "2. Peta Bencana Global",
                "3. Analisis Tren Bencana",
                "4. Analisis Jenis Bencana",
                "5. Analisis Dampak Manusia",
                "6. Analisis Kerugian Ekonomi",
                "7. Peringkat Negara",
            ],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown('<div class="sb-section-label">🎨 Tema Tampilan</div>', unsafe_allow_html=True)
        st.selectbox(
            "Tema Tampilan",
            options=list(THEMES.keys()),
            key="ui_theme",
            label_visibility="collapsed",
        )

        st.markdown('<div class="sb-section-label">🎛️ Filter Interaktif</div>', unsafe_allow_html=True)

        p_col1, p_col2, p_col3 = st.columns(3)
        if p_col1.button("Semua", use_container_width=True):
            st.session_state.year_range = (min_yr, max_yr)
        if p_col2.button("1900–69", use_container_width=True):
            st.session_state.year_range = (min_yr, min(1969, max_yr))
        if p_col3.button("1970–21", use_container_width=True):
            st.session_state.year_range = (max(1970, min_yr), max_yr)

        st.slider(
            "Rentang Tahun",
            min_value=min_yr,
            max_value=max_yr,
            key="year_range",
        )

        all_types = sorted(df["Disaster_Type_Clean"].dropna().unique().tolist())
        st.multiselect(
            "Jenis Bencana",
            options=all_types,
            key="selected_types",
            placeholder="Pilih jenis bencana...",
        )

        all_regions = sorted(df["Region_Clean"].dropna().unique().tolist())
        st.multiselect(
            "Wilayah Geografis",
            options=all_regions,
            key="selected_regions",
            placeholder="Pilih wilayah...",
        )

        if st.session_state.selected_regions:
            country_pool = df[df["Region_Clean"].isin(st.session_state.selected_regions)]["Country_Clean"]
        else:
            country_pool = df["Country_Clean"]
        all_countries = sorted(country_pool.dropna().unique().tolist())

        st.session_state.selected_countries = [
            c for c in st.session_state.selected_countries if c in all_countries
        ]

        st.multiselect(
            "Negara",
            options=all_countries,
            key="selected_countries",
            placeholder="Pilih negara...",
        )

        st.button(
            "🔄 Atur Ulang Semua Filter",
            use_container_width=True,
            on_click=reset_filters,
            args=(min_yr, max_yr),
        )

        y_min, y_max = st.session_state.year_range
        filtered = df[(df["Year"] >= y_min) & (df["Year"] <= y_max)].copy()

        if st.session_state.selected_types:
            filtered = filtered[filtered["Disaster_Type_Clean"].isin(st.session_state.selected_types)]

        if st.session_state.selected_regions:
            filtered = filtered[filtered["Region_Clean"].isin(st.session_state.selected_regions)]

        if st.session_state.selected_countries:
            filtered = filtered[filtered["Country_Clean"].isin(st.session_state.selected_countries)]

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Data Terfilter (CSV)",
            data=csv_bytes,
            file_name=f"data_bencana_terfilter_{y_min}_{y_max}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.markdown("---")
        with st.expander("📁 Informasi & Audit Dataset", expanded=False):
            st.write(f"**Sumber Data:** `{clean_audit.get('source_file', 'EM-DAT')}`")
            st.write(f"**Baris Mentah:** {raw_audit['rows']:,} | **Kolom:** {raw_audit['columns_count']}")
            st.write(f"**Baris Bersih:** {clean_audit.get('rows', 0):,}")
            st.write(f"**Duplikat Dihapus:** {clean_audit.get('removed_duplicates', 0):,}")
            st.write(f"**Koordinat Valid:** {clean_audit.get('valid_coordinate_rows', 0):,}")
            st.write(f"**Kolom Kerugian:** `{clean_audit.get('damage_column_detected', '-')}`")
            st.caption("Nilai kosong (NaN) dipertahankan apa adanya tanpa diubah menjadi 0.")

    return page, filtered


def page_overview(df_filtered: pd.DataFrame, clean_audit: Dict[str, Any]) -> None:
    t = get_theme()
    st.markdown("## 📊 Halaman 1: Ringkasan Utama")
    st.markdown(
        '<p class="section-note">Ringkasan interaktif frekuensi bencana global, korban jiwa, penduduk terdampak, kerugian ekonomi, serta sorotan temuan utama.</p>',
        unsafe_allow_html=True,
    )

    total_events = len(df_filtered)
    total_deaths = df_filtered["Deaths_Clean"].sum(min_count=1)
    total_affected = df_filtered["Affected_Clean"].sum(min_count=1)
    total_damage_m = df_filtered["Damage_Million_USD"].sum(min_count=1)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        n_countries = df_filtered["Country_Clean"].nunique() if not df_filtered.empty else 0
        render_kpi_card("Total Kejadian Bencana", format_number(total_events), f"Tersebar di {n_countries:,} negara", "blue")
    with c2:
        avail_d = int(df_filtered["Deaths_Clean"].notna().sum())
        render_kpi_card("Total Korban Meninggal", format_number(total_deaths), f"Tercatat pada {avail_d:,} kejadian", "red")
    with c3:
        avail_a = int(df_filtered["Affected_Clean"].notna().sum())
        render_kpi_card("Total Penduduk Terdampak", format_number(total_affected), f"Tercatat pada {avail_a:,} kejadian", "orange")
    with c4:
        avail_e = int(df_filtered["Damage_Million_USD"].notna().sum())
        render_kpi_card("Total Kerugian Ekonomi", format_million_usd(total_damage_m), f"Tercatat pada {avail_e:,} kejadian", "emerald")

    if df_filtered.empty:
        st.warning("Tidak ada data yang sesuai dengan kombinasi filter saat ini.")
        return

    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        yearly_counts = df_filtered.groupby("Year", as_index=False).size().rename(columns={"size": "Jumlah Kejadian"})
        yearly_counts["Rata2_5Tahun"] = yearly_counts["Jumlah Kejadian"].rolling(5, min_periods=1).mean()
        peak_row = yearly_counts.sort_values("Jumlah Kejadian", ascending=False).iloc[0]

        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=yearly_counts["Year"],
                y=yearly_counts["Jumlah Kejadian"],
                mode="lines",
                name="Kejadian Tahunan",
                line=dict(color=t["cyan_accent"], width=2.5),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.16)",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=yearly_counts["Year"],
                y=yearly_counts["Rata2_5Tahun"],
                mode="lines",
                name="Rata-rata Bergerak 5 Tahun",
                line=dict(color=t["orange_accent"], width=2.3, dash="dash"),
            )
        )
        fig_trend.add_annotation(
            x=int(peak_row["Year"]),
            y=int(peak_row["Jumlah Kejadian"]),
            text=f"Puncak: {int(peak_row['Year'])} ({int(peak_row['Jumlah Kejadian']):,})",
            showarrow=True,
            arrowhead=2,
            bgcolor=t["card_bg_alt"],
            bordercolor=t["orange_accent"],
            font=dict(color=t["text_main"], size=11),
        )
        style_plotly_fig(fig_trend, height=390, title="Tren Kejadian Bencana per Tahun & Rata-Rata 5 Tahun")
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_right:
        type_counts = (
            df_filtered.groupby("Disaster_Type_Clean", as_index=False)
            .size()
            .rename(columns={"size": "Jumlah Kejadian"})
            .sort_values("Jumlah Kejadian", ascending=True)
        )
        type_counts["Persen"] = (type_counts["Jumlah Kejadian"] / total_events * 100).round(1)
        fig_types = px.bar(
            type_counts,
            x="Jumlah Kejadian",
            y="Disaster_Type_Clean",
            orientation="h",
            text=type_counts.apply(lambda r: f"{int(r['Jumlah Kejadian']):,} ({r['Persen']:.1f}%)", axis=1),
            color="Disaster_Type_Clean",
            color_discrete_map=DISASTER_COLOR_MAP,
        )
        fig_types.update_traces(textposition="outside", cliponaxis=False)
        fig_types.update_layout(showlegend=False)
        style_plotly_fig(fig_types, height=390, title="Distribusi Kejadian Berdasarkan Jenis Bencana")
        st.plotly_chart(fig_types, use_container_width=True)

    col_bot_l, col_bot_r = st.columns([1.2, 1])

    with col_bot_l:
        top_countries = (
            df_filtered.groupby("Country_Clean", as_index=False)
            .size()
            .rename(columns={"size": "Jumlah Kejadian"})
            .sort_values("Jumlah Kejadian", ascending=False)
            .head(10)
            .sort_values("Jumlah Kejadian", ascending=True)
        )
        fig_top_c = px.bar(
            top_countries,
            x="Jumlah Kejadian",
            y="Country_Clean",
            orientation="h",
            text="Jumlah Kejadian",
            color_discrete_sequence=[t["orange_accent"]],
        )
        fig_top_c.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_top_c, height=390, title="Top 10 Negara dengan Kejadian Bencana Terbanyak")
        st.plotly_chart(fig_top_c, use_container_width=True)

    with col_bot_r:
        top_type = df_filtered["Disaster_Type_Clean"].value_counts().index[0]
        top_type_n = int(df_filtered["Disaster_Type_Clean"].value_counts().iloc[0])
        top_type_pct = top_type_n / total_events * 100

        top_country = df_filtered["Country_Clean"].value_counts().index[0]
        top_country_n = int(df_filtered["Country_Clean"].value_counts().iloc[0])

        deadliest_type_s = df_filtered.groupby("Disaster_Type_Clean")["Deaths_Clean"].sum(min_count=1).dropna()
        deadliest_txt = (
            f"**{deadliest_type_s.idxmax()}** ({deadliest_type_s.max():,.0f} jiwa)"
            if not deadliest_type_s.empty else "Tidak tercatat"
        )

        costliest_type_s = df_filtered.groupby("Disaster_Type_Clean")["Damage_Million_USD"].sum(min_count=1).dropna()
        costliest_txt = (
            f"**{costliest_type_s.idxmax()}** ({format_million_usd(costliest_type_s.max())})"
            if not costliest_type_s.empty else "Tidak tercatat"
        )

        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("#### 💡 Ringkasan Temuan Utama (Data Terfilter)")
        st.markdown(f"- **Bencana Paling Sering:** **{top_type}** ({top_type_n:,} kejadian / **{top_type_pct:.1f}%**).")
        st.markdown(f"- **Negara Paling Sering Terdampak:** **{top_country}** ({top_country_n:,} kejadian).")
        st.markdown(f"- **Tahun Puncak Kejadian:** **{int(peak_row['Year'])}** ({int(peak_row['Jumlah Kejadian']):,} kejadian).")
        st.markdown(f"- **Dampak Jiwa Terbesar:** {deadliest_txt}.")
        st.markdown(f"- **Kerugian Ekonomi Terbesar:** {costliest_txt}.")
        st.caption(
            f"Cakupan penuh dataset bersih: {clean_audit.get('year_range')} "
            f"({clean_audit.get('rows', 0):,} kejadian di {clean_audit.get('unique_countries', 0):,} negara)."
        )
        st.markdown("</div>", unsafe_allow_html=True)


def page_map(df_filtered: pd.DataFrame) -> None:
    t = get_theme()
    st.markdown("## 🗺️ Halaman 2: Peta Bencana Global")
    st.markdown(
        '<p class="section-note">Eksplorasi spasial persebaran bencana dunia menggunakan koordinat Latitude & Longitude valid atau agregasi negara/tahun.</p>',
        unsafe_allow_html=True,
    )

    if df_filtered.empty:
        st.info("Tidak ada data pada filter saat ini.")
        return

    col_opt1, col_opt2, col_opt3, col_opt4 = st.columns([1.3, 1, 1, 1])
    with col_opt1:
        map_mode = st.selectbox(
            "Mode Peta",
            options=[
                "Agregasi Negara & Jenis Bencana (Cepat)",
                "Titik Koordinat Kejadian (Maks. 3.000 Titik)",
            ],
        )
    with col_opt2:
        size_metric = st.selectbox(
            "Ukuran Penanda",
            options=["Jumlah Kejadian", "Korban Meninggal", "Kerugian Ekonomi (Juta USD)"],
        )
    with col_opt3:
        map_year_filter = st.selectbox(
            "Filter Tahun Peta",
            options=["Semua Tahun Terfilter"] + sorted(df_filtered["Year"].unique().tolist(), reverse=True),
        )
    with col_opt4:
        proj_type = st.selectbox(
            "Proyeksi Peta",
            options=["natural earth", "equirectangular", "orthographic"],
        )

    work_df = (
        df_filtered
        if map_year_filter == "Semua Tahun Terfilter"
        else df_filtered[df_filtered["Year"] == map_year_filter]
    )
    work_geo = work_df.dropna(subset=["Lat_Clean", "Lon_Clean"]).copy()

    m1, m2, m3 = st.columns(3)
    with m1:
        render_kpi_card("Kejadian pada Peta", format_number(len(work_df)), "Sesuai filter aktif", "blue")
    with m2:
        render_kpi_card("Koordinat Valid", format_number(len(work_geo)), "Latitude & Longitude tersedia", "emerald")
    with m3:
        render_kpi_card("Negara Tercakup", format_number(work_geo["Country_Clean"].nunique()), "Dengan koordinat valid", "orange")

    if work_geo.empty:
        st.warning("Tidak ada koordinat Latitude/Longitude valid pada data yang dipilih.")
        return

    if map_mode.startswith("Agregasi"):
        agg_map = (
            work_geo.groupby(["Country_Clean", "ISO_Clean", "Disaster_Type_Clean"], as_index=False)
            .agg(
                Jumlah_Kejadian=("Year", "count"),
                Tahun_Min=("Year", "min"),
                Tahun_Max=("Year", "max"),
                Lat=("Lat_Clean", "mean"),
                Lon=("Lon_Clean", "mean"),
                Korban_Meninggal=("Deaths_Clean", lambda s: s.sum(min_count=1)),
                Kerugian_Juta_USD=("Damage_Million_USD", lambda s: s.sum(min_count=1)),
            )
        )

        if size_metric == "Korban Meninggal":
            agg_map["Marker_Size"] = agg_map["Korban_Meninggal"].fillna(0).clip(lower=0)
        elif size_metric == "Kerugian Ekonomi (Juta USD)":
            agg_map["Marker_Size"] = agg_map["Kerugian_Juta_USD"].fillna(0).clip(lower=0)
        else:
            agg_map["Marker_Size"] = agg_map["Jumlah_Kejadian"]

        if agg_map["Marker_Size"].max() <= 0:
            agg_map["Marker_Size"] = agg_map["Jumlah_Kejadian"]
        agg_map["Marker_Size_Plot"] = np.sqrt(agg_map["Marker_Size"].clip(lower=1)) * 4.5

        agg_map["Rentang_Tahun"] = np.where(
            agg_map["Tahun_Min"] == agg_map["Tahun_Max"],
            agg_map["Tahun_Min"].astype(str),
            agg_map["Tahun_Min"].astype(str) + "–" + agg_map["Tahun_Max"].astype(str),
        )

        fig_map = px.scatter_geo(
            agg_map,
            lat="Lat",
            lon="Lon",
            color="Disaster_Type_Clean",
            size="Marker_Size_Plot",
            color_discrete_map=DISASTER_COLOR_MAP,
            hover_name="Country_Clean",
            custom_data=["Rentang_Tahun", "Disaster_Type_Clean", "Jumlah_Kejadian", "Korban_Meninggal", "Kerugian_Juta_USD"],
            projection=proj_type,
        )
        fig_map.update_traces(
            marker=dict(opacity=0.88, line=dict(width=0.6, color="#FFFFFF")),
            hovertemplate=(
                "<b>%{hovertext}</b><br>"
                "Tahun/Periode: %{customdata[0]}<br>"
                "Jenis Bencana: %{customdata[1]}<br>"
                "Jumlah Kejadian: %{customdata[2]:,}<br>"
                "Korban Meninggal: %{customdata[3]:,.0f}<br>"
                "Kerugian Ekonomi: $%{customdata[4]:,.2f} Juta USD<extra></extra>"
            ),
        )
        style_plotly_fig(fig_map, height=550, title="Peta Persebaran Bencana (Teragregasi per Negara & Jenis)")
    else:
        if len(work_geo) > 3000:
            st.info(f"Menampilkan 3.000 kejadian terbesar/terbaru dari {len(work_geo):,} koordinat agar peta tetap responsif.")
            plot_pts = work_geo.sort_values(["Deaths_Clean", "Year"], ascending=[False, False]).head(3000).copy()
        else:
            plot_pts = work_geo.copy()

        if size_metric == "Korban Meninggal":
            plot_pts["Marker_Size"] = np.sqrt(plot_pts["Deaths_Clean"].fillna(1).clip(lower=1)) * 3.0
        elif size_metric == "Kerugian Ekonomi (Juta USD)":
            plot_pts["Marker_Size"] = np.sqrt(plot_pts["Damage_Million_USD"].fillna(1).clip(lower=1)) * 3.0
        else:
            plot_pts["Marker_Size"] = 7.5

        fig_map = px.scatter_geo(
            plot_pts,
            lat="Lat_Clean",
            lon="Lon_Clean",
            color="Disaster_Type_Clean",
            size="Marker_Size",
            color_discrete_map=DISASTER_COLOR_MAP,
            hover_name="Country_Clean",
            custom_data=["Year", "Disaster_Type_Clean", "Deaths_Clean", "Damage_Million_USD"],
            projection=proj_type,
        )
        fig_map.update_traces(
            marker=dict(opacity=0.85, line=dict(width=0.5, color="#FFFFFF")),
            hovertemplate=(
                "<b>%{hovertext}</b><br>"
                "Tahun: %{customdata[0]}<br>"
                "Jenis Bencana: %{customdata[1]}<br>"
                "Korban Meninggal: %{customdata[2]:,.0f}<br>"
                "Kerugian Ekonomi: $%{customdata[3]:,.2f} Juta USD<extra></extra>"
            ),
        )
        style_plotly_fig(fig_map, height=550, title="Peta Titik Lokasi Kejadian Bencana")

    is_light = t["plotly_template"] == "plotly_white"
    fig_map.update_geos(
        bgcolor=t["card_bg"],
        landcolor="#CBD5E1" if is_light else "#385A8A",
        oceancolor="#E0F2FE" if is_light else "#14243B",
        lakecolor="#E0F2FE" if is_light else "#14243B",
        showcountries=True,
        countrycolor="#64748B" if is_light else "#7DA2D4",
    )
    st.plotly_chart(fig_map, use_container_width=True)


def page_trends(df_filtered: pd.DataFrame) -> None:
    t = get_theme()
    st.markdown("## 📈 Halaman 3: Analisis Tren Bencana")
    st.markdown(
        '<p class="section-note">Analisis perkembangan kejadian bencana per tahun, per jenis bencana, per dekade, pola bulanan, dan komparasi 1900–1969 vs 1970–2021.</p>',
        unsafe_allow_html=True,
    )

    if df_filtered.empty:
        st.info("Tidak ada data pada filter saat ini.")
        return

    trend_metric = st.radio(
        "Pilih Metrik Tren Tahunan:",
        options=["Jumlah Kejadian", "Korban Meninggal", "Kerugian Ekonomi (Juta USD)"],
        horizontal=True,
    )

    if trend_metric == "Jumlah Kejadian":
        yearly = df_filtered.groupby("Year", as_index=False).size().rename(columns={"size": "Nilai"})
    elif trend_metric == "Korban Meninggal":
        yearly = df_filtered.groupby("Year", as_index=False)["Deaths_Clean"].sum(min_count=1).rename(columns={"Deaths_Clean": "Nilai"})
    else:
        yearly = df_filtered.groupby("Year", as_index=False)["Damage_Million_USD"].sum(min_count=1).rename(columns={"Damage_Million_USD": "Nilai"})

    fig_y = px.line(yearly, x="Year", y="Nilai", color_discrete_sequence=[t["cyan_accent"]], labels={"Nilai": trend_metric})
    fig_y.update_traces(line=dict(width=2.6))
    style_plotly_fig(fig_y, height=370, title=f"Tren {trend_metric} per Tahun")
    st.plotly_chart(fig_y, use_container_width=True)
    st.caption(
        "Interpretasi: Jumlah kejadian bencana yang tercatat meningkat tajam pada beberapa dekade terakhir seiring perluasan pelaporan global "
        "serta dinamika kejadian hidrometeorologis."
    )

    avail_types = df_filtered["Disaster_Type_Clean"].value_counts().index.tolist()
    chosen_compare = st.multiselect(
        "Pilih Jenis Bencana untuk Dibandingkan Trennya:",
        options=avail_types,
        default=avail_types[:5],
    )
    if chosen_compare:
        trend_type_df = (
            df_filtered[df_filtered["Disaster_Type_Clean"].isin(chosen_compare)]
            .groupby(["Year", "Disaster_Type_Clean"], as_index=False)
            .size()
            .rename(columns={"size": "Jumlah Kejadian"})
        )
        fig_tt = px.line(
            trend_type_df,
            x="Year",
            y="Jumlah Kejadian",
            color="Disaster_Type_Clean",
            color_discrete_map=DISASTER_COLOR_MAP,
        )
        fig_tt.update_traces(line=dict(width=2.2))
        style_plotly_fig(fig_tt, height=390, title="Perbandingan Tren Tahunan Berdasarkan Jenis Bencana")
        st.plotly_chart(fig_tt, use_container_width=True)

    col_d, col_m = st.columns(2)

    with col_d:
        decade_df = (
            df_filtered.groupby(["Decade_Start", "Decade"], as_index=False)
            .size()
            .rename(columns={"size": "Jumlah Kejadian"})
            .sort_values("Decade_Start")
        )
        fig_dec = px.bar(
            decade_df,
            x="Decade",
            y="Jumlah Kejadian",
            text="Jumlah Kejadian",
            color="Jumlah Kejadian",
            color_continuous_scale=["#3B82F6", "#38BDF8", "#FB923C"],
        )
        fig_dec.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        fig_dec.update_layout(coloraxis_showscale=False)
        style_plotly_fig(fig_dec, height=380, title="Jumlah Kejadian Bencana per Dekade")
        st.plotly_chart(fig_dec, use_container_width=True)

    with col_m:
        month_valid = df_filtered.dropna(subset=["Start_Month_Num"]).copy()
        if month_valid.empty:
            st.info("Data bulan kejadian (Start Month) tidak tersedia pada filter saat ini.")
        else:
            month_valid["Start_Month_Num"] = month_valid["Start_Month_Num"].astype(int)
            month_df = (
                month_valid.groupby(["Start_Month_Num", "Start_Month_Name"], as_index=False)
                .size()
                .rename(columns={"size": "Jumlah Kejadian"})
                .sort_values("Start_Month_Num")
            )
            fig_mon = px.bar(
                month_df,
                x="Start_Month_Name",
                y="Jumlah Kejadian",
                text="Jumlah Kejadian",
                color_discrete_sequence=[t["emerald_accent"]],
            )
            fig_mon.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
            style_plotly_fig(fig_mon, height=380, title="Pola Musiman: Kejadian Berdasarkan Bulan")
            st.plotly_chart(fig_mon, use_container_width=True)

    st.markdown("### ⏳ Perbandingan Periode Historis: 1900–1969 vs 1970–2021")
    p1 = df_filtered[df_filtered["Year"] <= 1969]
    p2 = df_filtered[df_filtered["Year"] >= 1970]

    comp_df = pd.DataFrame(
        [
            {
                "Periode": "1900–1969",
                "Total Kejadian": len(p1),
                "Rata-rata Kejadian / Tahun": round(len(p1) / max(1, p1["Year"].nunique()), 2) if not p1.empty else 0.0,
                "Total Korban Meninggal": p1["Deaths_Clean"].sum(min_count=1),
                "Total Kerugian (Juta USD)": p1["Damage_Million_USD"].sum(min_count=1),
            },
            {
                "Periode": "1970–2021",
                "Total Kejadian": len(p2),
                "Rata-rata Kejadian / Tahun": round(len(p2) / max(1, p2["Year"].nunique()), 2) if not p2.empty else 0.0,
                "Total Korban Meninggal": p2["Deaths_Clean"].sum(min_count=1),
                "Total Kerugian (Juta USD)": p2["Damage_Million_USD"].sum(min_count=1),
            },
        ]
    )

    col_p_chart, col_p_tbl = st.columns([1, 1.25])
    with col_p_chart:
        fig_per = px.bar(
            comp_df,
            x="Periode",
            y="Total Kejadian",
            text="Total Kejadian",
            color="Periode",
            color_discrete_map={"1900–1969": t["blue_primary"], "1970–2021": t["orange_accent"]},
        )
        fig_per.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        fig_per.update_layout(showlegend=False)
        style_plotly_fig(fig_per, height=320, title="Perbandingan Volume Kejadian Antarperiode")
        st.plotly_chart(fig_per, use_container_width=True)

    with col_p_tbl:
        st.dataframe(
            comp_df.style.format(
                {
                    "Total Kejadian": "{:,.0f}",
                    "Rata-rata Kejadian / Tahun": "{:,.2f}",
                    "Total Korban Meninggal": "{:,.0f}",
                    "Total Kerugian (Juta USD)": "${:,.2f}",
                },
                na_rep="N/A",
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Interpretasi: Periode 1970–2021 mencatat volume kejadian tahunan dan pelaporan kerugian ekonomi yang jauh lebih tinggi "
            "dibandingkan periode 1900–1969."
        )


def page_disaster_types(df_filtered: pd.DataFrame) -> None:
    t = get_theme()
    st.markdown("## 🌪️ Halaman 4: Analisis Jenis Bencana")
    st.markdown(
        '<p class="section-note">Perbandingan frekuensi, proporsi, korban meninggal, penduduk terdampak, dan kerugian ekonomi berdasarkan jenis bencana.</p>',
        unsafe_allow_html=True,
    )

    if df_filtered.empty:
        st.info("Tidak ada data pada filter saat ini.")
        return

    agg_type = (
        df_filtered.groupby("Disaster_Type_Clean", as_index=False)
        .agg(
            Jumlah_Kejadian=("Year", "count"),
            Korban_Meninggal=("Deaths_Clean", lambda s: s.sum(min_count=1)),
            Penduduk_Terdampak=("Affected_Clean", lambda s: s.sum(min_count=1)),
            Kerugian_Juta_USD=("Damage_Million_USD", lambda s: s.sum(min_count=1)),
        )
    )

    col1, col2 = st.columns([1.15, 1])
    with col1:
        hbar_df = agg_type.sort_values("Jumlah_Kejadian", ascending=True)
        fig_hbar = px.bar(
            hbar_df,
            x="Jumlah_Kejadian",
            y="Disaster_Type_Clean",
            orientation="h",
            text="Jumlah_Kejadian",
            color="Disaster_Type_Clean",
            color_discrete_map=DISASTER_COLOR_MAP,
        )
        fig_hbar.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        fig_hbar.update_layout(showlegend=False)
        style_plotly_fig(fig_hbar, height=410, title="Grafik Batang Horizontal: Jenis Bencana Terbanyak")
        st.plotly_chart(fig_hbar, use_container_width=True)

    with col2:
        donut_df = agg_type.sort_values("Jumlah_Kejadian", ascending=False).copy()
        if len(donut_df) > 8:
            top8 = donut_df.head(8)
            other_sum = donut_df.iloc[8:]["Jumlah_Kejadian"].sum()
            donut_df = pd.concat(
                [top8, pd.DataFrame([{"Disaster_Type_Clean": "Lainnya", "Jumlah_Kejadian": other_sum}])],
                ignore_index=True,
            )
        fig_donut = px.pie(
            donut_df,
            names="Disaster_Type_Clean",
            values="Jumlah_Kejadian",
            hole=0.52,
            color="Disaster_Type_Clean",
            color_discrete_map=DISASTER_COLOR_MAP,
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        style_plotly_fig(fig_donut, height=410, title="Diagram Donat: Proporsi Kejadian per Jenis Bencana")
        st.plotly_chart(fig_donut, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        d_df = (
            agg_type.dropna(subset=["Korban_Meninggal"])
            .sort_values("Korban_Meninggal", ascending=False)
            .head(10)
            .sort_values("Korban_Meninggal", ascending=True)
        )
        fig_d = px.bar(
            d_df,
            x="Korban_Meninggal",
            y="Disaster_Type_Clean",
            orientation="h",
            text="Korban_Meninggal",
            color_discrete_sequence=[t["red_accent"]],
        )
        fig_d.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_d, height=390, title="Perbandingan Korban Meninggal per Jenis Bencana")
        st.plotly_chart(fig_d, use_container_width=True)

    with col4:
        a_df = (
            agg_type.dropna(subset=["Penduduk_Terdampak"])
            .sort_values("Penduduk_Terdampak", ascending=False)
            .head(10)
            .sort_values("Penduduk_Terdampak", ascending=True)
        )
        fig_a = px.bar(
            a_df,
            x="Penduduk_Terdampak",
            y="Disaster_Type_Clean",
            orientation="h",
            text="Penduduk_Terdampak",
            color_discrete_sequence=[t["orange_accent"]],
        )
        fig_a.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_a, height=390, title="Perbandingan Penduduk Terdampak per Jenis Bencana")
        st.plotly_chart(fig_a, use_container_width=True)

    e_df = (
        agg_type.dropna(subset=["Kerugian_Juta_USD"])
        .sort_values("Kerugian_Juta_USD", ascending=False)
        .head(10)
        .sort_values("Kerugian_Juta_USD", ascending=True)
    )
    fig_e = px.bar(
        e_df,
        x="Kerugian_Juta_USD",
        y="Disaster_Type_Clean",
        orientation="h",
        text="Kerugian_Juta_USD",
        color_discrete_sequence=[t["cyan_accent"]],
        labels={"Kerugian_Juta_USD": "Kerugian Ekonomi (Juta USD)"},
    )
    fig_e.update_traces(texttemplate="$%{text:,.1f}M", textposition="outside", cliponaxis=False)
    style_plotly_fig(fig_e, height=390, title="Perbandingan Kerugian Ekonomi (Juta USD) per Jenis Bencana")
    st.plotly_chart(fig_e, use_container_width=True)


def page_human_impact(df_filtered: pd.DataFrame) -> None:
    t = get_theme()
    st.markdown("## 🩺 Halaman 5: Analisis Dampak Manusia")
    st.markdown(
        '<p class="section-note">Evaluasi dampak kemanusiaan: korban meninggal, luka-luka, penduduk terdampak, dan kehilangan tempat tinggal.</p>',
        unsafe_allow_html=True,
    )

    deaths_sum = df_filtered["Deaths_Clean"].sum(min_count=1)
    injured_sum = df_filtered["Injured_Clean"].sum(min_count=1)
    affected_sum = df_filtered["Affected_Clean"].sum(min_count=1)
    homeless_sum = df_filtered["Homeless_Clean"].sum(min_count=1)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Korban Meninggal", format_number(deaths_sum), f"Tersedia: {df_filtered['Deaths_Clean'].notna().sum():,} baris", "red")
    with c2:
        render_kpi_card("Total Korban Luka-Luka", format_number(injured_sum), f"Tersedia: {df_filtered['Injured_Clean'].notna().sum():,} baris", "orange")
    with c3:
        render_kpi_card("Total Penduduk Terdampak", format_number(affected_sum), f"Tersedia: {df_filtered['Affected_Clean'].notna().sum():,} baris", "blue")
    with c4:
        homeless_avail = int(df_filtered["Homeless_Clean"].notna().sum())
        sub_h = f"Tersedia: {homeless_avail:,} baris" if homeless_avail > 0 else "Tidak tersedia pada subset ini"
        render_kpi_card("Kehilangan Tempat Tinggal", format_number(homeless_sum), sub_h, "emerald")

    if df_filtered.empty:
        st.info("Tidak ada data pada filter saat ini.")
        return

    col_l, col_r = st.columns(2)

    with col_l:
        top_c_deaths = (
            df_filtered.dropna(subset=["Deaths_Clean"])
            .groupby("Country_Clean", as_index=False)["Deaths_Clean"]
            .sum()
            .sort_values("Deaths_Clean", ascending=False)
            .head(10)
            .sort_values("Deaths_Clean", ascending=True)
        )
        fig_cd = px.bar(
            top_c_deaths,
            x="Deaths_Clean",
            y="Country_Clean",
            orientation="h",
            text="Deaths_Clean",
            color_discrete_sequence=[t["red_accent"]],
            labels={"Deaths_Clean": "Korban Meninggal"},
        )
        fig_cd.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_cd, height=400, title="Top 10 Negara dengan Korban Meninggal Terbanyak")
        st.plotly_chart(fig_cd, use_container_width=True)

    with col_r:
        top_t_human = (
            df_filtered.groupby("Disaster_Type_Clean", as_index=False)
            .agg(
                Korban_Meninggal=("Deaths_Clean", lambda s: s.sum(min_count=1)),
                Luka_Luka=("Injured_Clean", lambda s: s.sum(min_count=1)),
                Penduduk_Terdampak=("Affected_Clean", lambda s: s.sum(min_count=1)),
            )
            .sort_values("Penduduk_Terdampak", ascending=False)
            .head(8)
        )
        fig_stack = go.Figure()
        fig_stack.add_trace(
            go.Bar(
                name="Korban Meninggal",
                x=top_t_human["Disaster_Type_Clean"],
                y=top_t_human["Korban_Meninggal"].fillna(0),
                marker_color=t["red_accent"],
            )
        )
        fig_stack.add_trace(
            go.Bar(
                name="Korban Luka-Luka",
                x=top_t_human["Disaster_Type_Clean"],
                y=top_t_human["Luka_Luka"].fillna(0),
                marker_color=t["orange_accent"],
            )
        )
        fig_stack.add_trace(
            go.Bar(
                name="Penduduk Terdampak",
                x=top_t_human["Disaster_Type_Clean"],
                y=top_t_human["Penduduk_Terdampak"].fillna(0),
                marker_color=t["cyan_accent"],
            )
        )
        fig_stack.update_layout(barmode="stack")
        style_plotly_fig(fig_stack, height=400, title="Grafik Batang Bertumpuk: Komposisi Dampak Manusia per Jenis Bencana")
        st.plotly_chart(fig_stack, use_container_width=True)

    st.markdown("### 📋 Tabel Dampak Manusia per Jenis Bencana")
    table_human = (
        df_filtered.groupby("Disaster_Type_Clean", as_index=False)
        .agg(
            Jumlah_Kejadian=("Year", "count"),
            Korban_Meninggal=("Deaths_Clean", lambda s: s.sum(min_count=1)),
            Luka_Luka=("Injured_Clean", lambda s: s.sum(min_count=1)),
            Penduduk_Terdampak=("Affected_Clean", lambda s: s.sum(min_count=1)),
            Kehilangan_Tempat_Tinggal=("Homeless_Clean", lambda s: s.sum(min_count=1)),
        )
        .sort_values("Korban_Meninggal", ascending=False)
    )
    st.dataframe(
        table_human.style.format(
            {
                "Jumlah_Kejadian": "{:,.0f}",
                "Korban_Meninggal": "{:,.0f}",
                "Luka_Luka": "{:,.0f}",
                "Penduduk_Terdampak": "{:,.0f}",
                "Kehilangan_Tempat_Tinggal": "{:,.0f}",
            },
            na_rep="N/A",
        ),
        use_container_width=True,
        hide_index=True,
    )


def page_economic_impact(df_filtered: pd.DataFrame) -> None:
    t = get_theme()
    st.markdown("## 💰 Halaman 6: Analisis Kerugian Ekonomi")
    st.markdown(
        '<p class="section-note">Konversi satuan: Nilai kerugian asli EM-DAT tercatat dalam ribuan USD (\'000 US$) dan dikonversi menjadi Juta USD (÷ 1.000) serta USD penuh (× 1.000). Nilai kosong (NaN) tidak dianggap nol.</p>',
        unsafe_allow_html=True,
    )

    total_m = df_filtered["Damage_Million_USD"].sum(min_count=1)
    total_usd = df_filtered["Damage_USD"].sum(min_count=1)
    valid_econ_rows = int(df_filtered["Damage_Million_USD"].notna().sum())

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Total Kerugian (Juta USD)", format_million_usd(total_m), f"Berdasarkan {valid_econ_rows:,} catatan bernilai", "orange")
    with c2:
        render_kpi_card("Total Kerugian (USD Penuh)", f"${format_number(total_usd, 0)}" if pd.notna(total_usd) else "N/A", "Hasil konversi langsung ('000 US$ × 1.000)", "blue")
    with c3:
        max_event_m = df_filtered["Damage_Million_USD"].max()
        render_kpi_card("Kerugian Maksimum 1 Kejadian", format_million_usd(max_event_m), "Nilai tunggal terbesar pada filter", "red")

    if df_filtered.empty or valid_econ_rows == 0:
        st.info("Tidak ada data kerugian ekonomi yang tercatat pada filter saat ini.")
        return

    econ_df = df_filtered.dropna(subset=["Damage_Million_USD"]).copy()

    col_l, col_r = st.columns(2)
    with col_l:
        top_c_econ = (
            econ_df.groupby("Country_Clean", as_index=False)["Damage_Million_USD"]
            .sum()
            .sort_values("Damage_Million_USD", ascending=False)
            .head(10)
            .sort_values("Damage_Million_USD", ascending=True)
        )
        fig_ce = px.bar(
            top_c_econ,
            x="Damage_Million_USD",
            y="Country_Clean",
            orientation="h",
            text="Damage_Million_USD",
            color_discrete_sequence=[t["orange_accent"]],
            labels={"Damage_Million_USD": "Kerugian (Juta USD)"},
        )
        fig_ce.update_traces(texttemplate="$%{text:,.1f}M", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_ce, height=390, title="Top 10 Negara dengan Kerugian Ekonomi Terbesar (Juta USD)")
        st.plotly_chart(fig_ce, use_container_width=True)

    with col_r:
        top_t_econ = (
            econ_df.groupby("Disaster_Type_Clean", as_index=False)["Damage_Million_USD"]
            .sum()
            .sort_values("Damage_Million_USD", ascending=False)
            .head(10)
            .sort_values("Damage_Million_USD", ascending=True)
        )
        fig_te = px.bar(
            top_t_econ,
            x="Damage_Million_USD",
            y="Disaster_Type_Clean",
            orientation="h",
            text="Damage_Million_USD",
            color_discrete_sequence=[t["cyan_accent"]],
            labels={"Damage_Million_USD": "Kerugian (Juta USD)"},
        )
        fig_te.update_traces(texttemplate="$%{text:,.1f}M", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_te, height=390, title="Kerugian Ekonomi per Jenis Bencana (Juta USD)")
        st.plotly_chart(fig_te, use_container_width=True)

    yearly_econ = econ_df.groupby("Year", as_index=False)["Damage_Million_USD"].sum().sort_values("Year")
    fig_ye = px.area(
        yearly_econ,
        x="Year",
        y="Damage_Million_USD",
        color_discrete_sequence=[t["orange_accent"]],
        labels={"Damage_Million_USD": "Kerugian Tahunan (Juta USD)"},
    )
    fig_ye.update_traces(line=dict(width=2.5))
    style_plotly_fig(fig_ye, height=360, title="Tren Kerugian Ekonomi per Tahun (Juta USD)")
    st.plotly_chart(fig_ye, use_container_width=True)

    tree_df = (
        econ_df[econ_df["Damage_Million_USD"] > 0]
        .groupby(["Disaster_Group_Clean", "Disaster_Type_Clean"], as_index=False)["Damage_Million_USD"]
        .sum()
    )
    if not tree_df.empty:
        fig_tree = px.treemap(
            tree_df,
            path=["Disaster_Group_Clean", "Disaster_Type_Clean"],
            values="Damage_Million_USD",
            color="Damage_Million_USD",
            color_continuous_scale=["#3B82F6", "#38BDF8", "#FB923C", "#F87171"],
        )
        fig_tree.update_traces(textinfo="label+value+percent parent")
        style_plotly_fig(fig_tree, height=430, title="Treemap Kerugian Ekonomi Berdasarkan Kelompok & Jenis Bencana (Juta USD)")
        st.plotly_chart(fig_tree, use_container_width=True)


def page_country_ranking(df_filtered: pd.DataFrame) -> None:
    t = get_theme()
    st.markdown("## 🏆 Halaman 7: Peringkat Negara")
    st.markdown(
        '<p class="section-note">Perbandingan peringkat Top 10 negara pada empat dimensi utama serta tabel interaktif yang dapat dicari, diurutkan, dan diunduh.</p>',
        unsafe_allow_html=True,
    )

    if df_filtered.empty:
        st.info("Tidak ada data pada filter saat ini.")
        return

    ranking_df = (
        df_filtered.groupby(["Country_Clean", "Region_Clean"], as_index=False)
        .agg(
            Jumlah_Kejadian=("Year", "count"),
            Korban_Meninggal=("Deaths_Clean", lambda s: s.sum(min_count=1)),
            Penduduk_Terdampak=("Affected_Clean", lambda s: s.sum(min_count=1)),
            Kerugian_Juta_USD=("Damage_Million_USD", lambda s: s.sum(min_count=1)),
        )
    )

    r1, r2 = st.columns(2)
    with r1:
        top_ev = ranking_df.sort_values("Jumlah_Kejadian", ascending=False).head(10).sort_values("Jumlah_Kejadian", ascending=True)
        fig_ev = px.bar(top_ev, x="Jumlah_Kejadian", y="Country_Clean", orientation="h", text="Jumlah_Kejadian", color_discrete_sequence=[t["cyan_accent"]])
        fig_ev.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_ev, height=360, title="Top 10 Negara: Jumlah Kejadian")
        st.plotly_chart(fig_ev, use_container_width=True)

    with r2:
        top_de = ranking_df.dropna(subset=["Korban_Meninggal"]).sort_values("Korban_Meninggal", ascending=False).head(10).sort_values("Korban_Meninggal", ascending=True)
        fig_de = px.bar(top_de, x="Korban_Meninggal", y="Country_Clean", orientation="h", text="Korban_Meninggal", color_discrete_sequence=[t["red_accent"]])
        fig_de.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_de, height=360, title="Top 10 Negara: Korban Meninggal")
        st.plotly_chart(fig_de, use_container_width=True)

    r3, r4 = st.columns(2)
    with r3:
        top_af = ranking_df.dropna(subset=["Penduduk_Terdampak"]).sort_values("Penduduk_Terdampak", ascending=False).head(10).sort_values("Penduduk_Terdampak", ascending=True)
        fig_af = px.bar(top_af, x="Penduduk_Terdampak", y="Country_Clean", orientation="h", text="Penduduk_Terdampak", color_discrete_sequence=[t["orange_accent"]])
        fig_af.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_af, height=360, title="Top 10 Negara: Penduduk Terdampak")
        st.plotly_chart(fig_af, use_container_width=True)

    with r4:
        top_ec = ranking_df.dropna(subset=["Kerugian_Juta_USD"]).sort_values("Kerugian_Juta_USD", ascending=False).head(10).sort_values("Kerugian_Juta_USD", ascending=True)
        fig_ec = px.bar(top_ec, x="Kerugian_Juta_USD", y="Country_Clean", orientation="h", text="Kerugian_Juta_USD", color_discrete_sequence=[t["emerald_accent"]])
        fig_ec.update_traces(texttemplate="$%{text:,.1f}M", textposition="outside", cliponaxis=False)
        style_plotly_fig(fig_ec, height=360, title="Top 10 Negara: Kerugian Ekonomi (Juta USD)")
        st.plotly_chart(fig_ec, use_container_width=True)

    st.markdown("### 📊 Tabel Peringkat Negara Interaktif")
    sc1, sc2, sc3 = st.columns([1.4, 1, 0.7])
    with sc1:
        search_q = st.text_input("Cari Negara / Wilayah", placeholder="Ketik nama negara, misalnya Indonesia, Jepang, Amerika Serikat...")
    with sc2:
        sort_col = st.selectbox(
            "Urutkan Berdasarkan",
            options=["Jumlah_Kejadian", "Korban_Meninggal", "Penduduk_Terdampak", "Kerugian_Juta_USD", "Country_Clean"],
            index=0,
        )
    with sc3:
        st.write("")
        st.write("")
        sort_asc = st.checkbox("Urutan Menaik", value=False)

    display_tbl = ranking_df.copy()
    if search_q.strip():
        q = search_q.strip().lower()
        mask = (
            display_tbl["Country_Clean"].str.lower().str.contains(q, na=False)
            | display_tbl["Region_Clean"].str.lower().str.contains(q, na=False)
        )
        display_tbl = display_tbl[mask]

    display_tbl = display_tbl.sort_values(sort_col, ascending=sort_asc, na_position="last").reset_index(drop=True)
    display_tbl.insert(0, "Peringkat", display_tbl.index + 1)

    st.dataframe(
        display_tbl.style.format(
            {
                "Jumlah_Kejadian": "{:,.0f}",
                "Korban_Meninggal": "{:,.0f}",
                "Penduduk_Terdampak": "{:,.0f}",
                "Kerugian_Juta_USD": "${:,.2f}",
            },
            na_rep="N/A",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="⬇️ Unduh Tabel Peringkat Negara (CSV)",
        data=display_tbl.to_csv(index=False).encode("utf-8"),
        file_name="peringkat_negara_bencana.csv",
        mime="text/csv",
    )


def main() -> None:
    try:
        df_clean, raw_audit, clean_audit = load_cached_data()
    except Exception as exc:
        st.error(f"Gagal memuat atau memproses dataset: {exc}")
        return

    page, df_filtered = render_sidebar(df_clean, raw_audit, clean_audit)
    inject_custom_css(get_theme())
    render_active_filter_banner(df_filtered, len(df_clean))

    if page == "1. Ringkasan Utama":
        page_overview(df_filtered, clean_audit)
    elif page == "2. Peta Bencana Global":
        page_map(df_filtered)
    elif page == "3. Analisis Tren Bencana":
        page_trends(df_filtered)
    elif page == "4. Analisis Jenis Bencana":
        page_disaster_types(df_filtered)
    elif page == "5. Analisis Dampak Manusia":
        page_human_impact(df_filtered)
    elif page == "6. Analisis Kerugian Ekonomi":
        page_economic_impact(df_filtered)
    elif page == "7. Peringkat Negara":
        page_country_ranking(df_filtered)


if __name__ == "__main__":
    main()
