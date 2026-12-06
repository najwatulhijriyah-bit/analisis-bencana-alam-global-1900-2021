import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pycountry


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_ZIP_PATH = BASE_DIR / "1900_2021_DISASTERS.xlsx - emdat data.csv.zip"
ALT_ZIP_PATH = DATA_DIR / "1900_2021_DISASTERS.xlsx - emdat data.csv.zip"
PROCESSED_CSV_PATH = DATA_DIR / "dataset_bencana.csv"

DISASTER_TYPE_ID_MAP = {
    "flood": "Banjir",
    "storm": "Badai",
    "earthquake": "Gempa Bumi",
    "drought": "Kekeringan",
    "epidemic": "Wabah / Epidemi",
    "extreme temperature": "Suhu Ekstrem",
    "landslide": "Tanah Longsor",
    "wildfire": "Kebakaran Hutan",
    "volcanic activity": "Aktivitas Vulkanik",
    "mass movement (dry)": "Pergerakan Tanah Kering",
    "glacial lake outburst": "Luapan Danau Glasial",
    "insect infestation": "Serangan Hama Serangga",
    "fog": "Kabut Tebal",
    "impact": "Tumbukan Benda Antariksa",
    "animal accident": "Insiden Satwa",
}

DISASTER_GROUP_ID_MAP = {
    "natural": "Bencana Alam",
    "technological": "Bencana Teknologi",
    "complex disasters": "Bencana Kompleks",
}

REGION_ID_MAP = {
    "south-eastern asia": "Asia Tenggara",
    "eastern asia": "Asia Timur",
    "southern asia": "Asia Selatan",
    "western asia": "Asia Barat",
    "central asia": "Asia Tengah",
    "northern america": "Amerika Utara",
    "central america": "Amerika Tengah",
    "south america": "Amerika Selatan",
    "caribbean": "Karibia",
    "western europe": "Eropa Barat",
    "southern europe": "Eropa Selatan",
    "eastern europe": "Eropa Timur",
    "northern europe": "Eropa Utara",
    "australia and new zealand": "Australia & Selandia Baru",
    "melanesia": "Melanesia",
    "micronesia": "Mikronesia",
    "polynesia": "Polinesia",
    "eastern africa": "Afrika Timur",
    "western africa": "Afrika Barat",
    "northern africa": "Afrika Utara",
    "southern africa": "Afrika Selatan",
    "middle africa": "Afrika Tengah",
    "southeastern africa": "Afrika Tenggara",
}


def translate_disaster_type(val: Any) -> str:
    if pd.isna(val) or str(val).strip() == "" or str(val).strip().lower() == "nan":
        return "Tidak Diketahui"
    raw = str(val).strip()
    return DISASTER_TYPE_ID_MAP.get(raw.lower(), raw)


def translate_disaster_group(val: Any) -> str:
    if pd.isna(val) or str(val).strip() == "" or str(val).strip().lower() == "nan":
        return "Tidak Tercatat"
    raw = str(val).strip()
    return DISASTER_GROUP_ID_MAP.get(raw.lower(), raw)


def translate_region(val: Any) -> str:
    if pd.isna(val) or str(val).strip() == "" or str(val).strip().lower() == "nan":
        return "Wilayah Lainnya"
    raw = str(val).strip()
    return REGION_ID_MAP.get(raw.lower(), raw)


def extract_zip_to_data(zip_path: Optional[Path] = None, output_dir: Path = DATA_DIR) -> List[Path]:
    """Mengekstrak isi file ZIP dataset ke folder data/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = [p for p in [zip_path, DEFAULT_ZIP_PATH, ALT_ZIP_PATH] if p is not None]
    target_zip = next((p for p in candidates if p.exists() and zipfile.is_zipfile(p)), None)

    extracted_files: List[Path] = []
    if target_zip is not None:
        with zipfile.ZipFile(target_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/") or "__MACOSX" in member:
                    continue
                dest = output_dir / Path(member).name
                with zf.open(member) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
                extracted_files.append(dest)
    return extracted_files


def find_source_file(uploaded_file: Any = None) -> Tuple[Optional[Any], str]:
    """Menentukan sumber file utama (uploaded file, ZIP, atau CSV asli)."""
    if uploaded_file is not None:
        return uploaded_file, getattr(uploaded_file, "name", "dataset_unggulan")

    if DEFAULT_ZIP_PATH.exists():
        return DEFAULT_ZIP_PATH, DEFAULT_ZIP_PATH.name
    if ALT_ZIP_PATH.exists():
        return ALT_ZIP_PATH, ALT_ZIP_PATH.name

    for folder in [DATA_DIR, BASE_DIR]:
        if folder.exists():
            for p in folder.glob("*.csv"):
                if p.name != "dataset_bencana.csv":
                    return p, p.name

    if PROCESSED_CSV_PATH.exists():
        return PROCESSED_CSV_PATH, PROCESSED_CSV_PATH.name

    return None, "Tidak ditemukan"


def read_raw_dataset(source: Any) -> pd.DataFrame:
    """Membaca dataset dari path CSV, ZIP, atau file upload Streamlit."""
    if source is None:
        raise FileNotFoundError(
            "File dataset tidak ditemukan. Letakkan '1900_2021_DISASTERS.xlsx - emdat data.csv.zip' "
            "di folder proyek atau unggah melalui sidebar."
        )

    source_name = getattr(source, "name", str(source)).lower()

    if zipfile.is_zipfile(source) or source_name.endswith(".zip"):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source, "r") as zf:
            csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv") and "__MACOSX" not in m]
            if not csv_members:
                raise ValueError("Tidak ada file .csv di dalam arsip ZIP.")
            target_member = csv_members[0]
            extracted_path = DATA_DIR / Path(target_member).name
            with zf.open(target_member) as src, open(extracted_path, "wb") as dst:
                dst.write(src.read())
            return pd.read_csv(extracted_path, low_memory=False)

    if source_name.endswith(".xlsx") or source_name.endswith(".xls"):
        return pd.read_excel(source)

    return pd.read_csv(source, low_memory=False)


def resolve_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Mencari nama kolom yang sesuai secara case-insensitive dan fleksibel."""
    col_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.strip().lower()
        if key in col_map:
            return col_map[key]

    for cand in candidates:
        norm_cand = "".join(ch for ch in cand.lower() if ch.isalnum())
        for col in df.columns:
            norm_col = "".join(ch for ch in col.lower() if ch.isalnum())
            if norm_cand and norm_cand == norm_col:
                return col

    for cand in candidates:
        if "damage" in cand.lower():
            for col in df.columns:
                c_low = col.lower()
                if "damage" in c_low and "adjusted" not in c_low and "insured" not in c_low:
                    return col
            for col in df.columns:
                if "damage" in col.lower():
                    return col
    return None


def parse_clean_numeric(series: pd.Series, non_negative: bool = True) -> pd.Series:
    """Membersihkan format angka (spasi/koma ribuan) menjadi float64 dengan mempertahankan NaN."""
    if pd.api.types.is_numeric_dtype(series):
        s = pd.to_numeric(series, errors="coerce")
    else:
        cleaned = (
            series.astype(str)
            .str.strip()
            .str.replace(",", "", regex=False)
            .str.replace(" ", "", regex=False)
            .replace({"": np.nan, "nan": np.nan, "None": np.nan, "N/A": np.nan, "-": np.nan})
        )
        s = pd.to_numeric(cleaned, errors="coerce")

    if non_negative:
        s = s.where(s >= 0, np.nan)
    return s.astype("float64")


def standardize_country_and_iso(country_val: Any, iso_val: Any) -> Tuple[str, Optional[str]]:
    """Membersihkan nama negara dan melengkapi kode ISO-3 bila memungkinkan."""
    clean_country = (
        str(country_val).strip()
        if pd.notna(country_val) and str(country_val).strip() != ""
        else "Tidak Diketahui"
    )
    clean_iso = str(iso_val).strip().upper() if pd.notna(iso_val) and str(iso_val).strip() != "" else None

    country_aliases = {
        "bolivia (plurinational state of)": "Bolivia",
        "iran (islamic republic of)": "Iran",
        "korea (the democratic people's republic of)": "Korea Utara",
        "korea (the republic of)": "Korea Selatan",
        "lao people's democratic republic (the)": "Laos",
        "micronesia (federated states of)": "Mikronesia",
        "moldova (the republic of)": "Moldova",
        "palestine, state of": "Palestina",
        "russian federation (the)": "Rusia",
        "syrian arab republic (the)": "Suriah",
        "taiwan (province of china)": "Taiwan",
        "tanzania, united republic of": "Tanzania",
        "united kingdom of great britain and northern ireland (the)": "Inggris Raya",
        "united states of america (the)": "Amerika Serikat",
        "venezuela (bolivarian republic of)": "Venezuela",
        "viet nam": "Vietnam",
        "congo (the democratic republic of the)": "RD Kongo",
        "congo (the)": "Kongo",
        "japan": "Jepang",
        "china": "Tiongkok",
        "philippines (the)": "Filipina",
        "philippines": "Filipina",
    }

    lower_c = clean_country.lower()
    if lower_c in country_aliases:
        clean_country = country_aliases[lower_c]

    if clean_iso is None and clean_country != "Tidak Diketahui":
        try:
            match = pycountry.countries.lookup(str(country_val).strip())
            clean_iso = getattr(match, "alpha_3", None)
        except LookupError:
            clean_iso = None

    return clean_country, clean_iso


def infer_region_from_country(country_name: str, existing_region: Any, existing_continent: Any) -> str:
    """Mengambil kolom Region/Continent asli dan menerjemahkannya ke Bahasa Indonesia."""
    if pd.notna(existing_region) and str(existing_region).strip() != "":
        return translate_region(existing_region)
    if pd.notna(existing_continent) and str(existing_continent).strip() != "":
        return translate_region(existing_continent)

    region_map = {
        "Indonesia": "Asia Tenggara",
        "Filipina": "Asia Tenggara",
        "Vietnam": "Asia Tenggara",
        "Thailand": "Asia Tenggara",
        "Malaysia": "Asia Tenggara",
        "Myanmar": "Asia Tenggara",
        "Cambodia": "Asia Tenggara",
        "Laos": "Asia Tenggara",
        "Tiongkok": "Asia Timur",
        "Jepang": "Asia Timur",
        "Korea Selatan": "Asia Timur",
        "Korea Utara": "Asia Timur",
        "Taiwan": "Asia Timur",
        "India": "Asia Selatan",
        "Bangladesh": "Asia Selatan",
        "Pakistan": "Asia Selatan",
        "Afghanistan": "Asia Selatan",
        "Sri Lanka": "Asia Selatan",
        "Nepal": "Asia Selatan",
        "Iran": "Asia Selatan",
        "Amerika Serikat": "Amerika Utara",
        "Canada": "Amerika Utara",
        "Mexico": "Amerika Tengah",
        "Brazil": "Amerika Selatan",
        "Argentina": "Amerika Selatan",
        "Colombia": "Amerika Selatan",
        "Peru": "Amerika Selatan",
        "Chile": "Amerika Selatan",
        "Ecuador": "Amerika Selatan",
        "Bolivia": "Amerika Selatan",
        "Venezuela": "Amerika Selatan",
        "Inggris Raya": "Eropa Barat",
        "France": "Eropa Barat",
        "Germany": "Eropa Barat",
        "Italy": "Eropa Selatan",
        "Spain": "Eropa Selatan",
        "Greece": "Eropa Selatan",
        "Poland": "Eropa Timur",
        "Romania": "Eropa Timur",
        "Rusia": "Eropa Timur",
        "Ukraine": "Eropa Timur",
        "Turkey": "Asia Barat",
        "Australia": "Australia & Selandia Baru",
        "New Zealand": "Australia & Selandia Baru",
        "Papua New Guinea": "Melanesia",
        "Fiji": "Melanesia",
        "Ethiopia": "Afrika Timur",
        "Kenya": "Afrika Timur",
        "Somalia": "Afrika Timur",
        "Tanzania": "Afrika Timur",
        "Nigeria": "Afrika Barat",
        "Niger": "Afrika Barat",
        "Sudan": "Afrika Utara",
        "Algeria": "Afrika Utara",
        "Egypt": "Afrika Utara",
        "Morocco": "Afrika Utara",
        "South Africa": "Afrika Selatan",
        "Mozambique": "Afrika Tenggara",
        "Madagascar": "Afrika Tenggara",
    }
    return region_map.get(country_name, "Wilayah Lainnya")


def audit_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Menghasilkan ringkasan audit kualitas data."""
    year_col = resolve_column(df, ["Year", "Start Year"])
    country_col = resolve_column(df, ["Country_Clean", "Country"])
    type_col = resolve_column(df, ["Disaster_Type_Clean", "Disaster Type"])
    deaths_col = resolve_column(df, ["Deaths_Clean", "Total Deaths"])
    injured_col = resolve_column(df, ["Injured_Clean", "No Injured", "No. Injured"])
    affected_col = resolve_column(df, ["Affected_Clean", "Total Affected"])
    homeless_col = resolve_column(df, ["Homeless_Clean", "No Homeless", "No. Homeless"])
    damage_col = resolve_column(df, ["Damage_000_USD", "Total Damage ('000 US$)", "Total Damage", "Total Damage ('000 USD)"])

    years = pd.to_numeric(df[year_col], errors="coerce").dropna() if year_col else pd.Series(dtype=float)
    min_year = int(years.min()) if not years.empty else None
    max_year = int(years.max()) if not years.empty else None

    null_counts = df.isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].sort_values(ascending=False).to_dict()

    def _non_null_count(col: Optional[str]) -> int:
        if not col or col not in df.columns:
            return 0
        s = parse_clean_numeric(df[col], non_negative=False)
        return int(s.notna().sum())

    return {
        "rows": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "column_names": list(df.columns),
        "year_range": f"{min_year}–{max_year}" if min_year and max_year else "Tidak tersedia",
        "min_year": min_year,
        "max_year": max_year,
        "unique_countries": int(df[country_col].nunique(dropna=True)) if country_col else 0,
        "disaster_types": sorted(df[type_col].dropna().astype(str).str.strip().unique().tolist()) if type_col else [],
        "disaster_type_count": int(df[type_col].nunique(dropna=True)) if type_col else 0,
        "total_missing_cells": int(null_counts.sum()),
        "columns_with_missing": cols_with_nulls,
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "impact_availability": {
            "Korban Meninggal": _non_null_count(deaths_col),
            "Korban Luka-Luka": _non_null_count(injured_col),
            "Penduduk Terdampak": _non_null_count(affected_col),
            "Kehilangan Tempat Tinggal": _non_null_count(homeless_col),
            "Kerugian Ekonomi": _non_null_count(damage_col),
        },
    }


def preprocess_disaster_data(
    uploaded_file: Any = None,
    save_processed: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Pipeline lengkap pengolahan data bencana 1900-2021 berbahasa Indonesia."""
    source, source_label = find_source_file(uploaded_file)
    raw_df = read_raw_dataset(source)
    raw_audit = audit_dataset(raw_df)

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    col_year = resolve_column(df, ["Year", "Start Year"])
    col_start_year = resolve_column(df, ["Start Year"])
    col_start_month = resolve_column(df, ["Start Month"])
    col_country = resolve_column(df, ["Country"])
    col_iso = resolve_column(df, ["ISO"])
    col_region = resolve_column(df, ["Region"])
    col_continent = resolve_column(df, ["Continent"])
    col_group = resolve_column(df, ["Disaster Group"])
    col_type = resolve_column(df, ["Disaster Type"])
    col_subtype = resolve_column(df, ["Disaster Subtype"])
    col_lat = resolve_column(df, ["Latitude"])
    col_lon = resolve_column(df, ["Longitude"])
    col_deaths = resolve_column(df, ["Total Deaths"])
    col_injured = resolve_column(df, ["No Injured", "No. Injured"])
    col_affected = resolve_column(df, ["Total Affected"])
    col_homeless = resolve_column(df, ["No Homeless", "No. Homeless"])
    col_damage_000 = resolve_column(
        df,
        [
            "Total Damage ('000 US$)",
            "Total Damages ('000 US$)",
            "Total Damage ('000 USD)",
            "Total Damage",
            "Total Damages",
        ],
    )
    col_seq = resolve_column(df, ["Seq"])
    col_event_name = resolve_column(df, ["Event Name"])
    col_location = resolve_column(df, ["Location"])

    if col_year:
        df["Year"] = pd.to_numeric(df[col_year], errors="coerce")
        if col_start_year and col_start_year != col_year:
            start_yr_num = pd.to_numeric(df[col_start_year], errors="coerce")
            df["Year"] = df["Year"].fillna(start_yr_num)
    else:
        df["Year"] = np.nan

    df = df[df["Year"].notna()].copy()
    df["Year"] = df["Year"].astype(int)
    df = df[(df["Year"] >= 1900) & (df["Year"] <= 2021)].copy()

    df["Decade_Start"] = (df["Year"] // 10) * 10
    df["Decade"] = df["Decade_Start"].apply(lambda y: f"{int(y)}–{int(y) + 9}")
    df["Period_Group"] = np.where(df["Year"] <= 1969, "1900–1969", "1970–2021")

    if col_start_month:
        months = pd.to_numeric(df[col_start_month], errors="coerce")
        months = months.where((months >= 1) & (months <= 12), np.nan)
        df["Start_Month_Num"] = months
        month_names = {
            1: "Januari", 2: "Februari", 3: "Maret", 4: "April", 5: "Mei", 6: "Juni",
            7: "Juli", 8: "Agustus", 9: "September", 10: "Oktober", 11: "November", 12: "Desember",
        }
        df["Start_Month_Name"] = df["Start_Month_Num"].map(lambda m: month_names.get(int(m)) if pd.notna(m) else np.nan)
    else:
        df["Start_Month_Num"] = np.nan
        df["Start_Month_Name"] = np.nan

    raw_countries = df[col_country] if col_country else pd.Series(["Tidak Diketahui"] * len(df), index=df.index)
    raw_isos = df[col_iso] if col_iso else pd.Series([None] * len(df), index=df.index)
    raw_regions = df[col_region] if col_region else pd.Series([None] * len(df), index=df.index)
    raw_continents = df[col_continent] if col_continent else pd.Series([None] * len(df), index=df.index)

    cleaned_pairs = [standardize_country_and_iso(c, i) for c, i in zip(raw_countries, raw_isos)]
    df["Country_Clean"] = [p[0] for p in cleaned_pairs]
    df["ISO_Clean"] = [p[1] for p in cleaned_pairs]
    df["Region_Clean"] = [
        infer_region_from_country(c, r, cont)
        for c, r, cont in zip(df["Country_Clean"], raw_regions, raw_continents)
    ]

    df["Disaster_Type_Clean"] = df[col_type].apply(translate_disaster_type) if col_type else "Tidak Diketahui"
    df["Disaster_Subtype_Clean"] = (
        df[col_subtype].astype(str).str.strip().replace({"": "Tidak Tercatat", "nan": "Tidak Tercatat"})
        if col_subtype else "Tidak Tercatat"
    )
    df["Disaster_Group_Clean"] = df[col_group].apply(translate_disaster_group) if col_group else "Bencana Alam"

    if col_lat and col_lon:
        lat_vals = pd.to_numeric(df[col_lat].astype(str).str.replace(",", "."), errors="coerce")
        lon_vals = pd.to_numeric(df[col_lon].astype(str).str.replace(",", "."), errors="coerce")
        valid_coords = lat_vals.between(-90.0, 90.0) & lon_vals.between(-180.0, 180.0)
        df["Lat_Clean"] = lat_vals.where(valid_coords, np.nan)
        df["Lon_Clean"] = lon_vals.where(valid_coords, np.nan)
    else:
        df["Lat_Clean"] = np.nan
        df["Lon_Clean"] = np.nan

    df["Deaths_Clean"] = parse_clean_numeric(df[col_deaths]) if col_deaths else pd.Series(np.nan, index=df.index)
    df["Injured_Clean"] = parse_clean_numeric(df[col_injured]) if col_injured else pd.Series(np.nan, index=df.index)
    df["Affected_Clean"] = parse_clean_numeric(df[col_affected]) if col_affected else pd.Series(np.nan, index=df.index)
    df["Homeless_Clean"] = parse_clean_numeric(df[col_homeless]) if col_homeless else pd.Series(np.nan, index=df.index)

    damage_000 = parse_clean_numeric(df[col_damage_000]) if col_damage_000 else pd.Series(np.nan, index=df.index)
    df["Damage_000_USD"] = damage_000
    df["Damage_USD"] = damage_000 * 1_000.0
    df["Damage_Million_USD"] = damage_000 / 1_000.0

    before_dedup = len(df)
    subset_keys = [
        k for k in [col_seq, "Year", "Country_Clean", "Disaster_Type_Clean", "Start_Month_Num"]
        if k in df.columns
    ]
    if col_event_name and col_event_name in df.columns:
        subset_keys.append(col_event_name)
    if col_location and col_location in df.columns:
        subset_keys.append(col_location)

    if subset_keys:
        df = df.drop_duplicates(subset=subset_keys, keep="first").copy()
    else:
        df = df.drop_duplicates(keep="first").copy()
    removed_duplicates = before_dedup - len(df)

    df = df.sort_values(["Year", "Country_Clean", "Disaster_Type_Clean"]).reset_index(drop=True)

    if save_processed:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_CSV_PATH, index=False)

    clean_audit = audit_dataset(df)
    clean_audit["source_file"] = source_label
    clean_audit["damage_column_detected"] = col_damage_000 or "Tidak ditemukan"
    clean_audit["removed_duplicates"] = int(removed_duplicates)
    clean_audit["valid_coordinate_rows"] = int((df["Lat_Clean"].notna() & df["Lon_Clean"].notna()).sum())

    return df, raw_audit, clean_audit