"""Streamlit web arayuzu.

Calistirma:
    streamlit run src/ui.py
"""
from __future__ import annotations

import pickle
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import poisson

# Proje root'unu sys.path'e ekle (streamlit run icin gerekli)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.build import (  # noqa: E402
    FEATURE_PATH,
    add_form,
    add_rest_days,
    add_venue_form,
    build_event_log,
    load_matches,
)
from src.evaluation.calibration import compute_calibration  # noqa: E402
from src.evaluation.roi import compute_roi_results  # noqa: E402
from src.tracking import (  # noqa: E402
    join_with_actual, load_predictions_log, log_predictions,
)
from src.evaluation.walk_forward import compute_walk_forward_results  # noqa: E402
from src.ingest.config import LEAGUES  # noqa: E402
from src.ingest.fixtures import fetch_fixtures_csv, parse_fixtures  # noqa: E402
from src.models.xgb_train import MODEL_PATH  # noqa: E402
from src.predict import PREDICT_METHODS, build_upcoming_features, predict_batch  # noqa: E402

st.set_page_config(page_title="Mac Tahmin", layout="wide", initial_sidebar_state="expanded")

# Custom CSS — sade ama sik dokunuslar
st.markdown(
    """
    <style>
    /* Zorla siyah arka plan — browser cache'i bypass etmek icin !important */
    .stApp, [data-testid="stMain"], [data-testid="stAppViewContainer"],
    [data-testid="stHeader"], section.main, .main .block-container {
        background-color: #000000 !important;
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] {
        background-color: #0d0d0d !important;
    }

    /* Expander icon font yuklenmeyince "arrow_right" gibi text leak — gizle */
    [data-testid="stExpander"] summary span[aria-hidden="true"],
    [data-testid="stExpander"] [data-testid="stIconMaterial"],
    summary > span:first-child > span:empty + span,
    span[class*="material-symbols"],
    span[class*="MaterialIcon"],
    .material-icons-outlined, .material-icons,
    summary i[class*="material"] {
        display: none !important;
    }
    /* Yerine manuel caret koy */
    [data-testid="stExpander"] summary::before {
        content: "▸ ";
        color: #10b981;
        font-weight: bold;
        margin-right: 4px;
    }
    [data-testid="stExpander"][open] summary::before {
        content: "▾ ";
    }

    /* Genel baslik vurgusu — yesil aksan */
    h1 { color: #10b981 !important; font-weight: 700; letter-spacing: -0.5px; }
    h2, h3 { color: #34d399 !important; letter-spacing: -0.3px; }

    /* Mac kartlari icin hover efekti */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        transition: all 0.2s ease;
        border-color: #1f2937 !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #10b981 !important;
        box-shadow: 0 2px 8px rgba(16, 185, 129, 0.10);
    }

    /* Metric kartlari — biraz daha sik */
    div[data-testid="stMetricValue"] {
        color: #10b981 !important;
        font-weight: 700;
    }
    div[data-testid="stMetricLabel"] {
        color: #9ca3af !important;
        font-size: 0.85em;
    }
    div[data-testid="stMetricDelta"] {
        color: #6b7280 !important;
    }

    /* Sekme butonlari */
    button[data-baseweb="tab"] {
        font-weight: 500;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #10b981 !important;
    }

    /* Sidebar baslik */
    section[data-testid="stSidebar"] h1 {
        font-size: 1.4em !important;
    }

    /* Tablolar */
    div[data-testid="stDataFrame"] {
        border: 1px solid #1f2937;
        border-radius: 6px;
    }

    /* Expander — daha temiz */
    div[data-testid="stExpander"] {
        border: 1px solid #1f2937 !important;
        border-radius: 6px;
    }
    div[data-testid="stExpander"] summary {
        color: #34d399;
    }

    /* Genel link/buton rengi */
    .stButton > button[kind="primary"], .stButton > button[kind="secondary"] {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        border: none;
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover, .stButton > button[kind="secondary"]:hover {
        background: linear-gradient(135deg, #059669 0%, #047857 100%);
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TR_DAYS = ["Pazartesi", "Sali", "Carsamba", "Persembe", "Cuma", "Cumartesi", "Pazar"]
TR_MONTHS = ["", "Ocak", "Subat", "Mart", "Nisan", "Mayis", "Haziran",
             "Temmuz", "Agustos", "Eylul", "Ekim", "Kasim", "Aralik"]

# Lig oncelik siralamasi (kullaniciya gore — Super Lig ilk, sonra 5 buyuk, sonra digerleri)
LEAGUE_PRIORITY = {
    "T1": 0, "E0": 1, "SP1": 2, "D1": 3, "I1": 4, "F1": 5,
    "N1": 6, "B1": 7, "P1": 8, "SC0": 9, "G1": 10,
    "E1": 11, "SP2": 12, "I2": 13, "D2": 14, "F2": 15,
}

# Lig renk paleti — Claude.ai warm light tema icin soft pastel pill'ler.
# Format: (background, text/border) — sicak krem zemin uzerinde okunabilir kontrast.
LEAGUE_COLORS = {
    "T1":  ("#fbe4e2", "#a8341e"),  # Turkiye — soft kirmizi
    "E0":  ("#ece6f4", "#492b6b"),  # Premier League — soft mor
    "SP1": ("#fbe9d4", "#a45e10"),  # La Liga — soft turuncu
    "D1":  ("#fbe4e2", "#a8341e"),  # Bundesliga — soft kirmizi
    "I1":  ("#e2ecf7", "#1f5994"),  # Serie A — soft mavi
    "F1":  ("#e0e6f0", "#243b6b"),  # Ligue 1 — soft lacivert
    "N1":  ("#fdf0d2", "#9b6700"),  # Eredivisie — soft turuncu/sari
    "B1":  ("#e8e6e2", "#2c2a26"),  # Belgium — soft gri
    "P1":  ("#e1eee0", "#2e6b39"),  # Portekiz — soft yesil
    "SC0": ("#e2ecf7", "#1f5994"),  # Iskocya — soft mavi
    "G1":  ("#e2ecf7", "#1f5994"),  # Yunan — soft mavi
    "E1":  ("#e3edf4", "#2e5d80"),  # Championship — soft mavi
    "SP2": ("#f3e6d2", "#8c5a0e"),
    "I2":  ("#e6edf3", "#3a6080"),
    "D2":  ("#f3dad6", "#8c2820"),
    "F2":  ("#e2e6ee", "#2e4666"),
}


def league_badge(league: str) -> str:
    """Lig rozeti — Claude.ai stilinde soft pill (warm pastel)."""
    bg, fg = LEAGUE_COLORS.get(league, ("#ede8d8", "#3d3a31"))
    return (f"<span class='mp-league-pill' style='background:{bg};color:{fg};"
            f"border-color:{fg}22'>{league}</span>")


def tr_date(d) -> str:
    return f"{d.day} {TR_MONTHS[d.month]} {d.year}, {TR_DAYS[d.weekday()]}"


def render_score_heatmaps(p: dict, home_name: str, away_name: str, max_goals: int = 6):
    """Iki yan yana heatmap: IY (H1) ve MS skor olasilik matrisleri."""
    x = np.arange(max_goals + 1)
    p_iy_h = poisson.pmf(x, max(p["lam_h1_h"], 1e-3))
    p_iy_a = poisson.pmf(x, max(p["lam_h1_a"], 1e-3))
    iy_matrix = np.outer(p_iy_h, p_iy_a)
    p_h2_h = poisson.pmf(x, max(p["lam_h2_h"], 1e-3))
    p_h2_a = poisson.pmf(x, max(p["lam_h2_a"], 1e-3))
    p_ms_h = np.convolve(p_iy_h, p_h2_h)
    p_ms_a = np.convolve(p_iy_a, p_h2_a)
    ms_matrix = np.outer(p_ms_h, p_ms_a)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="#faf9f5")
    for ax, mat, title in [(axes[0], iy_matrix, "Ilk Yari"),
                            (axes[1], ms_matrix, "Mac Sonu")]:
        ax.set_facecolor("#fbfaf6")
        im = ax.imshow(mat, cmap="OrRd", aspect="auto", vmin=0)
        ax.set_xlabel(f"{away_name} gol", color="#3d3a31", fontsize=10)
        ax.set_ylabel(f"{home_name} gol", color="#3d3a31", fontsize=10)
        ax.set_title(title, color="#1f1e1d", fontsize=12, fontweight="600")
        ax.set_xticks(range(mat.shape[1]))
        ax.set_yticks(range(mat.shape[0]))
        ax.tick_params(colors="#6e6b62")
        for spine in ax.spines.values():
            spine.set_edgecolor("#e6e2d6")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if mat[i, j] > 0.005:
                    color = "white" if mat[i, j] > 0.06 else "#1f1e1d"
                    ax.text(j, i, f"{mat[i, j] * 100:.0f}",
                            ha="center", va="center", color=color, fontsize=8)
        cb = plt.colorbar(im, ax=ax, fraction=0.046)
        cb.ax.tick_params(colors="#6e6b62")
    plt.tight_layout()
    return fig


def render_match_card(row, p, show_top_k: bool, show_lambdas: bool,
                       show_heatmap: bool = False, compact: bool = True) -> None:
    """Yaklasan mac karti — Claude.ai stilinde temiz tipografi, warm palet."""
    with st.container(border=True):
        # Ust satir — takim, skor tahminleri, 1X2
        c1, c2, c3, c4 = st.columns([4, 1, 1, 3])
        with c1:
            badge = league_badge(row["league"])
            st.markdown(
                f"<div class='mp-match-header'>{badge}"
                f"<span class='mp-team'>{row['home_team']}</span>"
                f"<span class='mp-vs'>vs</span>"
                f"<span class='mp-team'>{row['away_team']}</span></div>",
                unsafe_allow_html=True,
            )
        # Uyumlu skor (1X2 meta outcome'una koşullu) varsa onu goster, yoksa argmax
        iy_h_show = p.get("consistent_iy_h", p["iy_h"])
        iy_a_show = p.get("consistent_iy_a", p["iy_a"])
        ms_h_show = p.get("consistent_ms_h", p["ms_h"])
        ms_a_show = p.get("consistent_ms_a", p["ms_a"])
        with c2:
            st.markdown(
                f"<div class='mp-score-cell'>"
                f"<div class='mp-score-label'>IY</div>"
                f"<div class='mp-score-value'>{iy_h_show}–{iy_a_show}</div></div>",
                unsafe_allow_html=True)
        with c3:
            st.markdown(
                f"<div class='mp-score-cell'>"
                f"<div class='mp-score-label'>MS</div>"
                f"<div class='mp-score-value'>{ms_h_show}–{ms_a_show}</div></div>",
                unsafe_allow_html=True)
        with c4:
            outcome_map = {"H": "EV", "D": "BERABERE", "A": "DEPLASMAN"}
            if "nn_meta_p_home" in p:
                mh = p["nn_meta_p_home"]; md = p["nn_meta_p_draw"]; ma = p["nn_meta_p_away"]
                best = p.get("nn_meta_1x2", "?")
                st.markdown(
                    f"<div class='mp-meta-label'>NN Meta 1X2 · en olasi "
                    f"<span class='mp-meta-best'>{outcome_map.get(best, best)}</span></div>"
                    f"<div class='mp-meta-row'>"
                    f"H <b>{mh*100:.0f}%</b> &nbsp;·&nbsp; D <b>{md*100:.0f}%</b> &nbsp;·&nbsp; A <b>{ma*100:.0f}%</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            elif "meta_p_home" in p:
                mh, md, ma = p["meta_p_home"], p["meta_p_draw"], p["meta_p_away"]
                best = p.get("meta_1x2", "?")
                st.markdown(
                    f"<div class='mp-meta-label'>Meta 1X2 · en olasi "
                    f"<span class='mp-meta-best'>{outcome_map.get(best, best)}</span></div>"
                    f"<div class='mp-meta-row'>"
                    f"H <b>{mh*100:.0f}%</b> &nbsp;·&nbsp; D <b>{md*100:.0f}%</b> &nbsp;·&nbsp; A <b>{ma*100:.0f}%</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            elif not pd.isna(row.get("odds_p_home")):
                st.markdown(
                    f"<div class='mp-meta-label'>Piyasa 1X2</div>"
                    f"<div class='mp-meta-row'>"
                    f"H <b>{row['odds_p_home']*100:.0f}%</b> &nbsp;·&nbsp; "
                    f"D <b>{row['odds_p_draw']*100:.0f}%</b> &nbsp;·&nbsp; "
                    f"A <b>{row['odds_p_away']*100:.0f}%</b></div>",
                    unsafe_allow_html=True,
                )

        # Takim kuvvet (Berrar rating'lerden 0-10 normalize)
        def _norm(x): return max(0.0, min(10.0, (x + 2.5) * 2.0))
        h_off = row.get("berrar_home_off", 0.0)
        h_def = -row.get("berrar_home_def", 0.0)   # def negatif iyi
        a_off = row.get("berrar_away_off", 0.0)
        a_def = -row.get("berrar_away_def", 0.0)
        h_atk_score = _norm(h_off)
        h_def_score = _norm(h_def)
        a_atk_score = _norm(a_off)
        a_def_score = _norm(a_def)

        st.markdown(
            f"<div class='mp-strength'>"
            f"<span class='mp-st-team'>{row['home_team']}</span> "
            f"ATK <span class='mp-st-val'>{h_atk_score:.1f}</span> · "
            f"DEF <span class='mp-st-val'>{h_def_score:.1f}</span>"
            f" &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<span class='mp-st-team'>{row['away_team']}</span> "
            f"ATK <span class='mp-st-val'>{a_atk_score:.1f}</span> · "
            f"DEF <span class='mp-st-val'>{a_def_score:.1f}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Detaylar — kompakt modda expander, detayli modda her zaman gorunur
        if compact:
            details_open = False
            details_container = st.expander("Ayrintilar", expanded=False)
        else:
            details_open = True
            details_container = st.container()

        with details_container:
            # Piyasa oranlari
            bits = []
            if not pd.isna(row.get("odds_p_home")):
                bits.append(
                    f"**Piyasa (Bet365) 1X2**: H {row['odds_p_home']*100:.0f}% / "
                    f"D {row['odds_p_draw']*100:.0f}% / A {row['odds_p_away']*100:.0f}%"
                )
            if not pd.isna(row.get("odds_p_over25")):
                bits.append(f"**Over 2.5**: {row['odds_p_over25']*100:.0f}%")
            if bits:
                st.markdown("  \n".join(bits))

            # Lambda (beklenen gol) seffafligi
            if show_lambdas:
                st.caption(
                    f"Beklenen goller — IY: {row['home_team']} {p['lam_h1_h']:.2f}  /  "
                    f"{row['away_team']} {p['lam_h1_a']:.2f}  |  "
                    f"MS: {row['home_team']} {p['lam_ms_h']:.2f}  /  "
                    f"{row['away_team']} {p['lam_ms_a']:.2f}"
                )

            # Ek pazarlar
            extras_bits = []
            if "lam_total_corners" in p:
                extras_bits.append(f"Korner: ~**{p['lam_total_corners']:.1f}**")
            if "lam_total_cards" in p:
                extras_bits.append(f"Kart (Y=1, R=2): ~**{p['lam_total_cards']:.1f}**")
            if extras_bits:
                st.caption("Ek pazarlar — " + "  |  ".join(extras_bits))

            # Iki meta 1X2 karsilastirmasi (NN — XGB)
            if "nn_meta_p_home" in p and "meta_p_home" in p:
                st.markdown("**1X2 yöntem karşılaştırması:**")
                comp_df = pd.DataFrame([
                    ["NN Meta (51.66%)",  p["nn_meta_p_home"]*100, p["nn_meta_p_draw"]*100, p["nn_meta_p_away"]*100],
                    ["XGB Meta (49.58%)", p["meta_p_home"]*100,    p["meta_p_draw"]*100,    p["meta_p_away"]*100],
                ], columns=["Yöntem (walking-forward %)", "Ev %", "Berabere %", "Deplasman %"])
                st.dataframe(comp_df.round(0), use_container_width=True, hide_index=True)

            # Bagimsiz argmax skor (1X2 uyumlu olmayan, en olasi tek hucre)
            if "consistent_ms_h" in p:
                if (p["ms_h"], p["ms_a"]) != (p["consistent_ms_h"], p["consistent_ms_a"]):
                    st.caption(
                        f"**Not**: Yukarida gosterilen skor **NN Meta 1X2 sonucu ile uyumlu** "
                        f"(joint dagilimdan kosullu argmax). "
                        f"Bagimsiz argmax (joint mod): IY {p['iy_h']}-{p['iy_a']}  MS {p['ms_h']}-{p['ms_a']} "
                        f"— bu, Meta'nin yon kararindan bagimsizdir."
                    )

            # Top-K alternatif
            if show_top_k and "top_k" in p and p["top_k"]:
                st.markdown("**Diger olasi skorlar (top 3):**")
                for alt in p["top_k"]:
                    st.markdown(
                        f"- IY **{alt['iy'][0]}-{alt['iy'][1]}**  "
                        f"MS **{alt['ms'][0]}-{alt['ms'][1]}**  "
                        f"({alt['prob']*100:.1f}% olasilik)"
                    )

            # Skor olasilik haritasi (heatmap)
            if show_heatmap:
                st.markdown("**Skor olasilik haritasi:**")
                fig = render_score_heatmaps(p, row["home_team"], row["away_team"])
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)


# ============================================================
#   CACHE
# ============================================================
@st.cache_resource
def load_model_bundle():
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_nn_bundle():
    """PyTorch NN bundle (varsa). NN-based meta 1X2 daha iyi (%51.66 vs %49.58)."""
    nn_path = MODEL_PATH.parent / "nn_torch_models.pkl"
    if not nn_path.exists():
        return None
    try:
        with open(nn_path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


@st.cache_data(ttl=43200, show_spinner="Gecmis veriler yukleniyor (12 saat cache)...")
def load_history_events_cached():
    """12 saat cache — refresh yapilana kadar yeniden hesaplama yok."""
    df = load_matches()
    events = build_event_log(df)
    events = add_form(events, windows=(3, 5, 10))
    events = add_venue_form(events, window=5)
    events = add_rest_days(events)
    return df, events


@st.cache_data(ttl=900)  # 15 dakika — fixtures.csv saatlik guncellenir
def fetch_upcoming():
    try:
        raw = fetch_fixtures_csv()
        return parse_fixtures(raw, only_future=True), None
    except Exception as e:
        return pd.DataFrame(), str(e)


@st.cache_data(ttl=43200, show_spinner=False)
def load_played_features():
    return pd.read_csv(FEATURE_PATH, parse_dates=["match_date"])


@st.cache_data(ttl=43200, show_spinner="ROI hesaplaniyor (12 saat cache)...")
def cached_roi_results():
    return compute_roi_results()


@st.cache_data(ttl=43200, show_spinner="Kalibrasyon hesaplaniyor (12 saat cache)...")
def cached_calibration():
    return compute_calibration()


@st.cache_data(ttl=7200)
def cached_walk_forward():
    return compute_walk_forward_results()


def run_refresh_streaming(log_placeholder):
    """Subprocess'i baslat, output'u UI'a throttled (her N satirda) stream et.

    Her satirda UI re-render Streamlit'i donduruyor (binlerce satir uretiliyor).
    Cozum: 50 satirda bir UI guncelle, son 30 satiri goster.
    """
    cmd = [sys.executable, "-u", "-m", "src.refresh"]
    process = subprocess.Popen(
        cmd, cwd=str(ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
        encoding="utf-8", errors="replace",
    )
    lines = []
    update_every = 50  # her 50 satirda UI guncelle
    line_count = 0
    last_line_count = 0
    for line in process.stdout:
        lines.append(line.rstrip())
        line_count += 1
        # Throttle: her 50 satirda + onemli satir markirlari
        is_important = any(k in line for k in ["Hazir", "Toplam", "===", "[OK", "[FAIL",
                                                  "kaydedildi", "Kaydedildi", "1/5", "2/5",
                                                  "3/5", "4/5", "5/5"])
        if is_important or line_count - last_line_count >= update_every:
            log_placeholder.code("\n".join(lines[-30:]))
            last_line_count = line_count
    process.wait()
    # Son hali goster
    log_placeholder.code("\n".join(lines[-30:]))
    return process.returncode == 0, "\n".join(lines)


# ============================================================
#   SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:0.55rem;margin-bottom:0.1rem'>"
        "<span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
        "background:#c96442'></span>"
        "<span style='font-family:Source Serif 4,Georgia,serif;font-weight:600;"
        "font-size:1.3rem;color:#1f1e1d;letter-spacing:-0.01em'>Mac Tahmin</span></div>",
        unsafe_allow_html=True,
    )
    st.caption("Joint H1+H2 XGBoost Poisson modeli")

    if MODEL_PATH.exists():
        mt = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime)
        st.caption(f"Model son guncelleme: {mt.strftime('%d.%m.%Y %H:%M')}")

    st.divider()

    if st.button("Veriyi yenile ve modeli egit", use_container_width=True):
        st.info("Refresh basliyor — ~2 dakika surer (download + DB + features + XGBoost + NN)")
        log_placeholder = st.empty()
        ok, out = run_refresh_streaming(log_placeholder)
        if ok:
            st.success("Hazir! Sayfa otomatik yenileniyor...")
            st.cache_data.clear()
            st.cache_resource.clear()
            for k in ("upcoming_cache_key", "upcoming_feats", "upcoming_preds"):
                st.session_state.pop(k, None)
            st.rerun()
        else:
            st.error("Refresh basarisiz — son cikti:")
            st.code(out[-2000:])

    st.divider()

    # Lig filtre — secim yardimcilari ile
    st.markdown("**Ligler**")
    all_leagues = list(LEAGUES.keys())
    # Hizli secim: Big 5 + T1 / Hepsi / Temizle — session state ile
    if "selected_leagues" not in st.session_state:
        st.session_state["selected_leagues"] = all_leagues
    qb1, qb2, qb3 = st.columns(3)
    with qb1:
        if st.button("Hepsi", use_container_width=True, key="lg_all"):
            st.session_state["selected_leagues"] = all_leagues
            st.rerun()
    with qb2:
        if st.button("Top 6", use_container_width=True, key="lg_top",
                      help="Super Lig + 5 buyuk lig"):
            st.session_state["selected_leagues"] = [k for k in ("T1", "E0", "SP1", "D1", "I1", "F1")
                                                      if k in all_leagues]
            st.rerun()
    with qb3:
        if st.button("Temizle", use_container_width=True, key="lg_clear"):
            st.session_state["selected_leagues"] = []
            st.rerun()
    selected_leagues = st.multiselect(
        "Lig sec",
        options=all_leagues,
        default=st.session_state["selected_leagues"],
        format_func=lambda k: f"{k} — {LEAGUES[k]}",
        label_visibility="collapsed",
        key="multisel_leagues",
    )
    # Manuel degisikligi session state'e geri yansit (rerun'da kaybolmasin)
    st.session_state["selected_leagues"] = selected_leagues

    st.divider()

    method = st.radio(
        "Tahmin yontemi",
        options=list(PREDICT_METHODS.keys()),
        index=0,
        help=(
            "**Joint argmax**: dagilimin tepe noktasi. Dusuk-gollu maclarda 0-0/1-0 yogun.\n\n"
            "**Expected rounded**: round(E[goal]). Daha takim-spesifik, varied tahminler."
        ),
    )

    st.divider()
    card_view = st.radio(
        "Mac karti gorunumu",
        options=["Kompakt", "Detayli"],
        index=0,
        horizontal=True,
        help="Kompakt: kucuk kart + 'Ayrintilar' tikla. Detayli: hep acik."
    )
    league_sort = st.radio(
        "Lig siralamasi",
        options=["Onemli once", "Alfabetik"],
        index=0,
        horizontal=True,
        help="Onemli once: Super Lig + 5 buyuk lig basta. Alfabetik: kod sirasi."
    )

    st.divider()
    demo_count = st.slider("Demo: kac mac?", 5, 50, 20, step=5)
    show_top_k = st.checkbox("Top-3 alternatif skoru goster", value=True)
    show_lambdas = st.checkbox("Lambda (beklenen gol) degerlerini goster", value=True)
    show_heatmap = st.checkbox("Skor olasilik haritasi (heatmap)", value=False,
                                help="Her mac icin 8x8 hucre — IY ve MS dagilim gorseli")


# ============================================================
#   GUARDS
# ============================================================
bundle = load_model_bundle()
if bundle is None:
    st.error("Model bulunamadi. Sol kenardan 'Veriyi yenile' butonuna basin.")
    st.stop()

models = bundle["models"]
feat_cols = bundle["feature_cols"]


# ============================================================
#   HEADER
# ============================================================
st.markdown(
    "<div style='margin-bottom:0.4rem'>"
    "<h1 style='margin:0;font-family:Source Serif 4,Georgia,serif;font-weight:600;"
    "font-size:2.2rem;color:#1f1e1d;letter-spacing:-0.02em'>Futbol Mac Tahmin Sistemi</h1>"
    "<div style='color:#6e6b62;font-size:0.95rem;margin-top:0.25rem'>"
    "Joint H1+H2 XGBoost Poisson · bahis oranlari, form, lig ve venue ozellikleriyle</div>"
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
#   TABS
# ============================================================
tab_upcoming, tab_demo, tab_history, tab_tracking, tab_model, tab_roi = st.tabs(
    ["Yaklasan Maclar", "Son Oynanan (Demo)", "Tahmin Gecmisi",
     "Canli Tracking", "Model Bilgisi", "ROI / Bahis Analizi"]
)

# ------------------------------------------------------------
#   TAB 1 — Yaklasan
# ------------------------------------------------------------
with tab_upcoming:
    fixtures, fix_err = fetch_upcoming()
    if fix_err:
        st.error(f"Fixtures cekilemedi: {fix_err}")

    # Bos DataFrame (network timeout) durumunda guvenli filter
    if selected_leagues and not fixtures.empty and "league" in fixtures.columns:
        fixtures = fixtures[fixtures["league"].isin(selected_leagues)]

    if len(fixtures) == 0:
        st.info(
            "Yaklasan mac bulunamadi. "
            "Sezon sonunda olabiliriz ya da football-data.co.uk fixtures.csv'yi henuz guncellememis olabilir. "
            "**Son Oynanan (Demo)** sekmesine bakabilirsiniz."
        )
    else:
        st.success(f"{len(fixtures)} yaklasan mac  |  Tahmin yontemi: **{method}**")
        # CACHE KEY: fixtures + method + model timestamp + lig filter
        # Bu degisirse yeniden hesapla, degismediyse session_state'ten al
        try:
            mt = MODEL_PATH.stat().st_mtime
        except Exception:
            mt = 0
        cache_key = (
            tuple(fixtures["home_team"].tolist()),
            tuple(fixtures["away_team"].tolist()),
            tuple(fixtures["match_date"].astype(str).tolist()),
            method, mt,
        )
        cached = st.session_state.get("upcoming_cache_key")
        if cached == cache_key and "upcoming_preds" in st.session_state:
            feats = st.session_state["upcoming_feats"]
            preds = st.session_state["upcoming_preds"]
        else:
            with st.spinner("Tahminler hesaplaniyor (ilk seferde ~5-10 sn)..."):
                history_df, events = load_history_events_cached()
                feats = build_upcoming_features(fixtures.reset_index(drop=True), events,
                                                  history_df=history_df)
                meta = bundle.get("meta_1x2"); scaler = bundle.get("meta_scaler")
                nn_bundle_obj = load_nn_bundle()
                preds = predict_batch(feats, models, feat_cols, method=method,
                                       include_top_k=True, k=3,
                                       meta_model=meta, meta_scaler=scaler,
                                       nn_bundle=nn_bundle_obj)
                # Tahminleri log'a yaz — gunde bir kez (cache key degisirse)
                try:
                    n_logged = log_predictions(feats, preds)
                    st.caption(f"{n_logged} tahmin log'a kaydedildi (Canli Tracking sekmesinde gor)")
                except Exception as e:
                    st.warning(f"Tahmin log'lanamadi: {e}")
                # Cache'le — sekmeler arasi geciste anliktir
                st.session_state["upcoming_cache_key"] = cache_key
                st.session_state["upcoming_feats"] = feats
                st.session_state["upcoming_preds"] = preds

        feats = feats.reset_index(drop=True).copy()
        feats["match_day"] = pd.to_datetime(feats["match_date"]).dt.date
        # Lig siralamasi
        if league_sort == "Onemli once":
            feats["_lig_sort"] = feats["league"].map(LEAGUE_PRIORITY).fillna(99)
        else:
            feats["_lig_sort"] = feats["league"]

        compact_mode = (card_view == "Kompakt")

        for day in sorted(feats["match_day"].unique()):
            day_df = feats[feats["match_day"] == day].sort_values(["_lig_sort", "home_team"])
            st.subheader(tr_date(day))
            for idx, row in day_df.iterrows():
                p = preds[idx]
                render_match_card(row, p, show_top_k, show_lambdas,
                                   show_heatmap, compact=compact_mode)


# ------------------------------------------------------------
#   TAB 2 — Demo
# ------------------------------------------------------------
with tab_demo:
    st.markdown(
        "Son oynanan maclarda **tahmin vs gercek** karsilastirmasi. "
        "Modelin gercek sonuclari ne kadar yakaladigini gormek icin."
    )
    df = load_played_features()
    if selected_leagues:
        df = df[df["league"].isin(selected_leagues)]
    df = df.sort_values("match_date").tail(demo_count).reset_index(drop=True)

    if len(df) == 0:
        st.warning("Filtreyle eslesen mac yok")
    else:
        st.caption(f"Tahmin yontemi: **{method}**")
        preds = predict_batch(df, models, feat_cols, method=method)
        iy_ok = ms_ok = both_ok = 0
        rows = []
        for i, row in df.iterrows():
            p = preds[i]
            ih, ia, mh, ma = p["iy_h"], p["iy_a"], p["ms_h"], p["ms_a"]
            act_iy = (int(row["hthg"]), int(row["htag"]))
            act_ms = (int(row["fthg"]), int(row["ftag"]))
            iy_correct = (ih, ia) == act_iy
            ms_correct = (mh, ma) == act_ms
            iy_ok += iy_correct
            ms_ok += ms_correct
            if iy_correct and ms_correct:
                both_ok += 1
            rows.append({
                "Tarih": pd.Timestamp(row["match_date"]).strftime("%Y-%m-%d"),
                "Lig": row["league"],
                "Ev sahibi": row["home_team"],
                "Deplasman": row["away_team"],
                "Tahmin IY": f"{ih}-{ia}",
                "Gercek IY": f"{act_iy[0]}-{act_iy[1]}",
                "IY?": "OK" if iy_correct else "-",
                "Tahmin MS": f"{mh}-{ma}",
                "Gercek MS": f"{act_ms[0]}-{act_ms[1]}",
                "MS?": "OK" if ms_correct else "-",
                "Beklenen MS": f"{p['lam_ms_h']:.1f}-{p['lam_ms_a']:.1f}",
            })

        n = len(df)
        c1, c2, c3 = st.columns(3)
        c1.metric("IY skor dogru", f"{iy_ok}/{n}", f"{100*iy_ok/n:.0f}%")
        c2.metric("MS skor dogru", f"{ms_ok}/{n}", f"{100*ms_ok/n:.0f}%")
        c3.metric("Her ikisi", f"{both_ok}/{n}", f"{100*both_ok/n:.0f}%")

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if show_heatmap and len(df) > 0:
            st.subheader("Detayli analiz — skor olasilik haritasi")
            options = [
                f"{pd.Timestamp(row['match_date']).strftime('%Y-%m-%d')} "
                f"[{row['league']}] {row['home_team']} vs {row['away_team']}"
                for _, row in df.iterrows()
            ]
            sel = st.selectbox("Bir mac sec:", options=range(len(options)),
                                format_func=lambda i: options[i])
            if sel is not None:
                row = df.iloc[sel]
                fig = render_score_heatmaps(preds[sel], row["home_team"], row["away_team"])
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)


# ------------------------------------------------------------
#   TAB 3 — Tahmin Gecmisi (secilen tarih + tahmin vs gercek)
# ------------------------------------------------------------
with tab_history:
    st.markdown(
        "Belirli bir gunde oynanan maclarin **tahmin vs gercek** karsilastirmasi. "
        "Bu bilgiyle hangi yontemin daha iyi calistigini gun-gun gozlemleyebilirsin."
    )

    df_hist = load_played_features()
    df_hist["match_day"] = df_hist["match_date"].dt.date

    # Tarih seciciler
    min_date = df_hist["match_day"].min()
    max_date = df_hist["match_day"].max()
    default_date = max_date
    sel_date = st.date_input(
        "Tarih sec",
        value=default_date,
        min_value=min_date,
        max_value=max_date,
        help=f"Veri araligi: {min_date} -> {max_date}",
    )

    day_df = df_hist[df_hist["match_day"] == sel_date].reset_index(drop=True)
    if selected_leagues:
        day_df = day_df[day_df["league"].isin(selected_leagues)].reset_index(drop=True)

    if len(day_df) == 0:
        st.warning(f"{sel_date} tarihinde mac yok (veya filtre disinda).")
    else:
        st.success(f"{sel_date} — {len(day_df)} mac")
        with st.spinner("Tahminler hesaplaniyor..."):
            nn_bundle_obj = load_nn_bundle()
            preds = predict_batch(
                day_df, models, feat_cols,
                meta_model=bundle.get("meta_1x2"), meta_scaler=bundle.get("meta_scaler"),
                nn_bundle=nn_bundle_obj,
            )

        # Detayli tablo
        rows = []
        scoreboard = defaultdict(int)
        for i, row in day_df.iterrows():
            p = preds[i]
            iy_pred = (p.get("consistent_iy_h", p["iy_h"]), p.get("consistent_iy_a", p["iy_a"]))
            ms_pred = (p.get("consistent_ms_h", p["ms_h"]), p.get("consistent_ms_a", p["ms_a"]))
            iy_act = (int(row["hthg"]), int(row["htag"]))
            ms_act = (int(row["fthg"]), int(row["ftag"]))
            iy_ok = iy_pred == iy_act
            ms_ok = ms_pred == ms_act
            outcome_map = {"H": "EV", "D": "BERABERE", "A": "DEPLASMAN"}
            nn_pred_1x2 = outcome_map.get(p.get("nn_meta_1x2", "?"), "?")
            actual_1x2 = outcome_map.get(row["ftr"], "?")
            nn_1x2_ok = (p.get("nn_meta_1x2") == row["ftr"])

            scoreboard["total"] += 1
            scoreboard["iy_ok"] += int(iy_ok)
            scoreboard["ms_ok"] += int(ms_ok)
            scoreboard["both_ok"] += int(iy_ok and ms_ok)
            scoreboard["1x2_ok"] += int(nn_1x2_ok)

            rows.append({
                "Lig": row["league"],
                "Ev sahibi": row["home_team"],
                "Deplasman": row["away_team"],
                "Tahmin IY": f"{iy_pred[0]}-{iy_pred[1]}",
                "Gercek IY": f"{iy_act[0]}-{iy_act[1]}",
                "IY?": "OK" if iy_ok else "-",
                "Tahmin MS": f"{ms_pred[0]}-{ms_pred[1]}",
                "Gercek MS": f"{ms_act[0]}-{ms_act[1]}",
                "MS?": "OK" if ms_ok else "-",
                "Tahmin 1X2": nn_pred_1x2,
                "Gercek 1X2": actual_1x2,
                "1X2?": "OK" if nn_1x2_ok else "-",
                "NN Meta P": f"H{p.get('nn_meta_p_home',0)*100:.0f}/D{p.get('nn_meta_p_draw',0)*100:.0f}/A{p.get('nn_meta_p_away',0)*100:.0f}",
            })

        # Özet metrikler
        n = scoreboard["total"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("IY skor", f"{scoreboard['iy_ok']}/{n}", f"{100*scoreboard['iy_ok']/n:.0f}%")
        c2.metric("MS skor", f"{scoreboard['ms_ok']}/{n}", f"{100*scoreboard['ms_ok']/n:.0f}%")
        c3.metric("Her ikisi", f"{scoreboard['both_ok']}/{n}", f"{100*scoreboard['both_ok']/n:.0f}%")
        c4.metric("NN 1X2", f"{scoreboard['1x2_ok']}/{n}", f"{100*scoreboard['1x2_ok']/n:.0f}%")

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ------------------------------------------------------------
#   TAB 4 — Canli Tracking (production tahmin takibi)
# ------------------------------------------------------------
with tab_tracking:
    st.markdown(
        "**Production tracking**: yaklaşan maç tahminleri **o anki halleriyle** log'a "
        "yazilir. Model degisse bile **gecmis tahminler korunur**. Mac oynanip DB'ye "
        "yuklendikten sonra otomatik karsilastir."
    )

    log_df = load_predictions_log()
    if len(log_df) == 0:
        st.info(
            "Henuz tahmin kayitli degil. **Yaklasan Maclar** sekmesine git, "
            "orada tahmin hesaplaninca otomatik log'a kaydedilir."
        )
    else:
        st.success(f"Log'da **{len(log_df)} tahmin** kaydı var.")
        history_df_t, _ = load_history_events_cached()
        merged = join_with_actual(log_df, history_df_t)

        played = merged[merged["played"] == True].copy()
        upcoming = merged[merged["played"] == False].copy()

        # Ozet metrikler (oynamis maclar)
        if len(played) > 0:
            n = len(played)
            ms_ok = int(played["ms_correct"].sum())
            iy_ok = int(played["iy_correct"].sum())
            both_ok = int(((played["ms_correct"] == 1) & (played["iy_correct"] == 1)).sum())
            x12_ok = int(played["1x2_correct"].sum())
            both_pct = 100 * both_ok / n
            st.subheader(f"Oynanmis maclar ({n}) — gercek performans")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("IY skor", f"{iy_ok}/{n}", f"{100*iy_ok/n:.0f}%")
            c2.metric("MS skor", f"{ms_ok}/{n}", f"{100*ms_ok/n:.0f}%")
            c3.metric("Her ikisi", f"{both_ok}/{n}", f"{both_pct:.0f}%")
            c4.metric("NN 1X2", f"{x12_ok}/{n}", f"{100*x12_ok/n:.0f}%")

            # Tablo
            disp = pd.DataFrame({
                "Tarih": played["match_date"],
                "Lig": played["league"],
                "Mac": played["home_team"] + " vs " + played["away_team"],
                "Tahmin IY-MS": played.apply(
                    lambda r: f"{r['iy_pred'][0]}-{r['iy_pred'][1]} / {r['ms_pred'][0]}-{r['ms_pred'][1]}", axis=1),
                "Gercek IY-MS": played.apply(
                    lambda r: f"{int(r['hthg'])}-{int(r['htag'])} / {int(r['fthg'])}-{int(r['ftag'])}", axis=1),
                "NN 1X2": played["nn_meta_1x2"],
                "Gercek 1X2": played["ftr"],
                "IY?": played["iy_correct"].map({1: "OK", 0: "-"}),
                "MS?": played["ms_correct"].map({1: "OK", 0: "-"}),
                "1X2?": played["1x2_correct"].map({1: "OK", 0: "-"}),
            }).sort_values("Tarih", ascending=False)
            st.dataframe(disp, use_container_width=True, hide_index=True)
        else:
            st.info("Henuz oynanmis tahminli mac yok. Hafta sonu sonuclari beklenir.")

        # Yaklasan (henuz oynanmamis)
        if len(upcoming) > 0:
            st.divider()
            st.subheader(f"Bekleyen tahminler ({len(upcoming)} mac)")
            up_disp = pd.DataFrame({
                "Tarih": upcoming["match_date"],
                "Lig": upcoming["league"],
                "Mac": upcoming["home_team"] + " vs " + upcoming["away_team"],
                "Tahmin": upcoming.apply(
                    lambda r: f"IY {r['iy_pred'][0]}-{r['iy_pred'][1]} | MS {r['ms_pred'][0]}-{r['ms_pred'][1]}",
                    axis=1),
                "NN 1X2": upcoming["nn_meta_1x2"],
                "Son tahmin": upcoming["predicted_at"],
            }).sort_values("Tarih")
            st.dataframe(up_disp, use_container_width=True, hide_index=True)


# ------------------------------------------------------------
#   TAB 5 — Model bilgisi
# ------------------------------------------------------------
with tab_model:
    st.subheader("Mimari")
    st.markdown(
        """
        - **Yapi**: 1. yari (H1) ve 2. yari (H2) icin **ayri** Poisson regresyonu
        - **Tahmin**: 4 boyutlu olasilik tensorunun argmax'i — `P(iy_h, iy_a, h2_h, h2_a)`
        - **Hedefler**: `h1_h`, `h1_a`, `h2_h`, `h2_a` (her yari icin ev/deplasman gol sayisi)
        - **Tutarlilik**: MS = IY + 2.yari, yapisal olarak IY <= MS garantili
        - **Algoritma**: XGBoost `count:poisson` (4 model)
        """
    )

    st.subheader("Egitim")
    st.markdown(
        """
        - **Veri kaynagi**: football-data.co.uk (5 buyuk lig × 3 sezon)
        - **Production**: tum oynanmis maclar (2023-24 + 2024-25 + 2025-26)
        - **Backtest split**: 2023-24 + 2024-25 egitim, 2025-26 test
        """
    )

    st.subheader("Veri kapsami")
    st.markdown(
        "- **16 lig**: 5 buyuk + Super Lig + Eredivisie + Belgium + Portekiz + "
        "Iskocya + Yunan + 5 alt-seviye lig\n"
        "- **7 sezon**: 2017-18, 2018-19 (covid oncesi), 2021-22 -> 2025-26 "
        "(covid 2019-20 ortasi ve 2020-21 tamamen seyircisiz **haric**)\n"
        "- **Toplam mac**: 38.746\n"
        "- **433 takim** (terfi-kume dusen dahil)\n"
        "- **Walking-forward test**: 21.928 mac (2022-26 sezonlari)"
    )

    st.subheader("Walking-forward aggregate (4 fold, 21.928 mac)")
    st.markdown("**Production beklentisi** — tek-sezon optimism'sinden arinmis")
    c1, c2, c3 = st.columns(3)
    c1.metric("IY + MS her ikisi", "7.78%", "Baseline %6.76 uzerinde")
    c2.metric("MS skor (Expected)", "12.18%", "Berrar Challenge benzeri")
    c3.metric("MS 1X2 (argmax)", "40.22%", "+0.90pp (Pinnacle)")

    st.markdown("**Tek sezon (2025-26):**")
    c1, c2, c3 = st.columns(3)
    c1.metric("IY + MS her ikisi", "~7.8%")
    c2.metric("MS skor (Expected)", "~12.4%")
    c3.metric("MS 1X2 (Expected)", "~46%")

    st.caption(
        "Baseline (sabit IY 0-0, MS 0-0): %6.76. Model bu seviyenin uzerinde. "
        "Joint argmax MVP %8 hedefini gecti."
    )

    st.subheader("Walking-forward validation (4 fold)")
    st.caption(
        "Her test sezonu, **yalniz oncesindeki maclar** uzerinde egitilmis model "
        "ile test edildi. Aggregate degerler tek-sezon test'in optimism'ini elimine eder."
    )
    with st.spinner("Walking-forward hesaplaniyor (~30 sn ilk seferde)..."):
        wf_results = cached_walk_forward()

    rows = []
    total_n = 0
    totals = defaultdict(int)
    for r in wf_results:
        n = r["n"]
        total_n += n
        for k in ("ms_argmax", "iy_argmax", "both_argmax",
                  "ms_1x2_argmax", "ms_expected", "ms_1x2_expected"):
            totals[k] += r[k]
        rows.append([
            r["test_season"], n,
            f"{r['iy_argmax']/n*100:.2f}%",
            f"{r['ms_argmax']/n*100:.2f}%",
            f"{r['both_argmax']/n*100:.2f}%",
            f"{r['ms_1x2_argmax']/n*100:.2f}%",
            f"{r['ms_expected']/n*100:.2f}%",
            f"{r['ms_1x2_expected']/n*100:.2f}%",
        ])
    rows.append([
        "**Aggregate**", total_n,
        f"**{totals['iy_argmax']/total_n*100:.2f}%**",
        f"**{totals['ms_argmax']/total_n*100:.2f}%**",
        f"**{totals['both_argmax']/total_n*100:.2f}%**",
        f"**{totals['ms_1x2_argmax']/total_n*100:.2f}%**",
        f"**{totals['ms_expected']/total_n*100:.2f}%**",
        f"**{totals['ms_1x2_expected']/total_n*100:.2f}%**",
    ])
    st.dataframe(
        pd.DataFrame(rows, columns=["Sezon", "N", "IY exact", "MS exact",
                                     "IY+MS", "MS 1X2", "MS Exp.", "1X2 Exp."]),
        use_container_width=True, hide_index=True,
    )
    st.caption(
        "**Aggregate** sayilar production beklentisi: 4 sezonun ortalamasi, "
        "tek-sezon varyansindan arinmis."
    )

    st.subheader("En guclu 10 ozellik (16 lig × 7 sezon, Optuna tuned)")
    feat_df = pd.DataFrame([
        ["odds_p_home_pin",        "Pinnacle ev sahibi olasiligi (en sharp)",  None],
        ["odds_p_home_close",      "Bet365 KAPANIS ev sahibi",                 None],
        ["odds_p_home",            "Bet365 acilis ev sahibi",                  None],
        ["odds_p_away_pin",        "Pinnacle deplasman olasiligi",             6.21],
        ["odds_p_home_consensus",  "Bet365 + Pinnacle ortalamasi",             5.96],
        ["odds_p_draw",            "Bet365 beraberlik",                        4.66],
        ["odds_p_over25",          "Bet365 Over 2.5",                          None],
        ["odds_p_under25",         "Bet365 Under 2.5",                         None],
        ["pi_strength_a",          "Pi-ratings deplasman gucu",                None],
        ["berrar_exp_diff",        "Berrar beklenen gol farki",                None],
    ], columns=["Ozellik", "Aciklama", "Onem (gain)"])
    st.dataframe(feat_df, use_container_width=True, hide_index=True)
    st.caption(
        "Pinnacle ve **Bet365+Pinnacle konsensus** ozellikleri top-5'e girdi — "
        "iki bookmaker'in birlestirmesi bias'i azaltir. "
        "Toplam **~152 feature** (Pinnacle dahil)."
    )

    st.subheader("Denendi ama production'a alinmadi")
    st.markdown(
        "- **LightGBM ensemble**: walking-forward nötr (-0.03pp). Ayni veri + ayni feature ile "
        "iki model benzer öğrendi. Kod hazir: `src/models/lgb_train.py`.\n"
        "- **xG (FBref/understat)**: bot-block + AJAX zorluklari. Berrar zaten logistic "
        "expected goals üretiyor — xG fonksiyonel olarak zaten içeride.\n"
        "- **Player-level data**: API-Football free tier yetersiz (100 req/gün), "
        "Transfermarkt scraping ToS riski. 38K maç için paid plan gerek.\n"
        "- **Stacking**: matematik olarak joint argmax zaten optimal — meta-model marjinal."
    )


# ------------------------------------------------------------
#   TAB 4 - ROI / Bahis Analizi
# ------------------------------------------------------------
with tab_roi:
    st.markdown(
        "**Soru:** Model bahis oranlarına karşı **kar eder mi?** "
        "Accuracy doğru olsa bile, bookmaker'ın marjı (~5-7%) ile kar/zarar farklı olabilir.\n\n"
        "Sabit 1 birim stake ile 2025-26 sezonu boyunca simulasyon."
    )

    with st.spinner("ROI hesaplaniyor (~15 sn ilk seferde, sonra cache'den)..."):
        roi_data = cached_roi_results()

    def render_market(market_label: str, results: dict) -> None:
        st.subheader(market_label)
        rows = []
        for name, r in results.items():
            if r["bets"] == 0:
                rows.append([name, "-", "-", "-", "-"])
                continue
            rows.append([
                name,
                int(r["bets"]),
                int(r["wins"]),
                f"{r['win_rate']*100:.1f}%",
                f"{r['roi']*100:+.2f}%",
            ])
        df_r = pd.DataFrame(rows, columns=["Strateji", "Bahis sayisi", "Kazanan", "Kazanma %", "ROI"])
        st.dataframe(df_r, use_container_width=True, hide_index=True)

    render_market("1X2 Pazari (Ev/Beraberlik/Deplasman)", roi_data["1X2"])
    render_market("Over/Under 2.5 Pazari (Toplam gol)", roi_data["OU25"])

    st.divider()
    st.subheader("1X2 tahmin yontem karsilastirmasi (walking-forward aggregate, 21928 mac)")
    method_df = pd.DataFrame([
        ["Joint argmax (XGB)",               40.08, "4D olasilik tensor argmax — dusuk skor mod baskin"],
        ["Expected rounded (XGB)",           46.34, "round(lambda) — varied skor"],
        ["NN argmax (PyTorch MLP)",          41.06, "Poisson NLL Neural Network base argmax"],
        ["**NN + Meta LR (balanced)**",      48.48, "**Production**: D recall %35.5 (berabere bias duzeltildi)"],
        ["NN + Meta LR (raw, eski)",         51.66, "Daha yuksek overall ama D recall %1.5 (berabereye sans yok)"],
        ["XGB + Meta LR (eski production)",  49.58, "XGBoost lambdas + odds + ratings -> LR"],
        ["Calibrated XGB Meta",              49.53, "LR + 5-fold isotonic kalibrasyon"],
        ["XGB Meta XGBoost",                 49.19, "Gradient boosting meta"],
        ["XGB Meta NB (GaussianNB)",         46.76, "Naive Bayes — odds korelasyonu independence bozar"],
        ["XGB Meta Ensemble",                47.76, "Soft voting LR+NB+Cal"],
        ["XGB + NN lambda ortalama",         46.85, "Ensemble (XGB+NN) lambda ortalama — argmax/Expected ortasi"],
    ], columns=["Yontem", "Aggregate %", "Aciklama"])
    st.dataframe(method_df, use_container_width=True, hide_index=True)
    st.caption(
        "**NN + Meta LR (%51.66)** — uzun denemeler sonrasi gercek kazanc. "
        "PyTorch MLP'nin Poisson lambda tahminleri XGBoost'tan biraz farkli — Meta LR bu farki "
        "bookmaker odds + ratings ile birlestirip 1X2'de **+2.08pp** daha iyi sonuc veriyor. "
        "Production'da hem XGB hem NN tahmin yapar; UI'da NN meta varsayilan."
    )

    st.subheader("MS skor tahmin yontem karsilastirmasi")
    score_df = pd.DataFrame([
        ["Joint argmax",              9.27,  "4D olasilik tensor argmax — dusuk skor mod baskin"],
        ["Expected rounded",          12.18, "**En iyi**: round(lambda_h, lambda_a) — varied skor"],
        ["Multi-target meta (XGB)",   10.95, "Top-20 skor classifier — 'other' kategorisi %7 mac kapsamiyor"],
    ], columns=["Yontem", "Aggregate %", "Aciklama"])
    st.dataframe(score_df, use_container_width=True, hide_index=True)
    st.caption(
        "**Multi-target stacking** (Berrar Challenge mantigi) denendi — Expected rounded'tan dusuk. "
        "Sebep: nadir skorlar 'other' kategorisine atildi ve oradan dogru tahmin yapilamadi. "
        "Lambda-tabanli Expected rounded zaten Poisson dagiliminin **expected value** kalibrasyonu — "
        "ek meta-katman zarar veriyor."
    )

    st.divider()
    st.subheader("Olasilik Kalibrasyonu")
    st.caption(
        "Modelin %X dedigi maclarda gercekten %X kazaniyor mu? "
        "Brier < 0.20 kabul edilebilir, < 0.18 iyi, < 0.16 cok iyi."
    )
    with st.spinner("Kalibrasyon hesaplaniyor..."):
        cal_data = cached_calibration()

    cal_rows = []
    for label, m in cal_data.items():
        diff = m["mean_pred"] - m["base_rate"]
        cal_rows.append([
            label,
            m["n"],
            f"{m['brier']:.4f}",
            f"{m['log_loss']:.4f}",
            f"{m['base_rate']*100:.1f}%",
            f"{m['mean_pred']*100:.1f}%",
            f"{diff*100:+.1f}pp",
        ])
    st.dataframe(
        pd.DataFrame(cal_rows, columns=["Pazar", "Mac sayisi", "Brier", "Log Loss",
                                         "Gercek %", "Tahmin %", "Bias"]),
        use_container_width=True, hide_index=True,
    )

    # Reliability diagram (1X2 ev galibiyeti) — warm palet
    centers, observed, predicted, counts = cal_data["1X2: Ev sahibi galibiyeti"]["bins"]
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#faf9f5")
    ax.set_facecolor("#fbfaf6")
    ax.plot([0, 1], [0, 1], "--", color="#9c988b", alpha=0.7, label="Mukemmel kalibrasyon")
    ax.plot(predicted, observed, "o-", color="#c96442", linewidth=2,
            markersize=7, label="Model", markeredgecolor="#a64f30")
    ax2 = ax.twinx()
    ax2.bar(predicted, counts, width=0.06, alpha=0.22, color="#9c988b", label="Mac sayisi")
    ax2.set_ylabel("Bin'deki mac sayisi", color="#6e6b62")
    ax2.tick_params(colors="#6e6b62")
    ax.set_xlabel("Tahmin olasiligi", color="#3d3a31")
    ax.set_ylabel("Gercek frekans", color="#3d3a31")
    ax.set_title("Reliability Diagram — 1X2 Ev Galibiyeti",
                  color="#1f1e1d", fontsize=12, fontweight="600")
    ax.legend(loc="upper left", frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.25, color="#d8d3c1")
    ax.tick_params(colors="#6e6b62")
    for spine in ax.spines.values():
        spine.set_edgecolor("#e0ddd0")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#e0ddd0")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Yorum")
    st.markdown(
        """
        - **1X2 argmax ROI -0.75%**: Bookmaker margin'i ~5% olduğunda, modelin -0.75% kayıpla bitirmesi
          aslında **çok iyi** — model 'piyasa kadar iyi' anlamına gelir. Kalibre.
        - **Over/Under 2.5 + value bet edge>10% +2.95% ROI**: Model bookmaker'ın gözden kaçırdığı
          'toplam gol' noktalarını yakalıyor. 210 seçili maçta küçük ama gerçek kâr.
        - **1X2 value bet stratejileri kötü**: 1X2 pazarı çok likit, bookmaker keskin. Modelin
          'piyasa yanılıyor' dediği yerler aslında piyasanın haklı olduğu yerler.
        - **Pratik öneri**: Eğer bahis yapacaksanız, model'in en güçlü olduğu yer
          **O/U 2.5 + edge>10% filtresi**. Yıllık ~%3 kâr beklenir.
        """
    )

    st.warning(
        "**Önemli**: Bu bir egitim/arastirma sistemidir. Gercek bahisten kacinin; "
        "kumar bagimliligi riski tasir. ROI hesaplari gecmis verilere dayanir, gelecek garanti edilemez."
    )
