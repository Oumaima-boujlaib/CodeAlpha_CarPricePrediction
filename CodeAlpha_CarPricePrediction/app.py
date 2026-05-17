import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import pickle

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoVal — Car Price Estimator",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = pickle.load(open("models/model.pkl", "rb"))
    model_columns = pickle.load(open("models/model_columns.pkl", "rb"))
    return model, model_columns

model, model_columns = load_model()

# ── Session state ──────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,400&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp { background: #0A0A0F !important; color: #F0EEF8; }
* { font-family: 'DM Sans', sans-serif; }
h1, h2, h3, h4, .mono { font-family: 'Syne', sans-serif !important; }

/* ── Remove default Streamlit chrome ── */
.block-container { padding: 2rem 2.5rem !important; max-width: 1200px !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.stDeployButton { display: none; }
#MainMenu { display: none; }
footer { display: none; }

/* ── Brand bar ── */
.brand-bar {
    display: flex; align-items: center; gap: 12px;
    margin-bottom: 2.5rem; padding-bottom: 1.5rem;
    border-bottom: 1px solid rgba(255,255,255,0.07);
}
.brand-icon {
    width: 38px; height: 38px; background: #C8FF47;
    border-radius: 9px; display: flex; align-items: center; justify-content: center;
    font-size: 20px; line-height: 1;
}
.brand-name {
    font-family: 'Syne', sans-serif !important;
    font-size: 1.15rem; font-weight: 700; letter-spacing: -0.02em; color: #F0EEF8;
}
.brand-tag {
    font-size: 11px; color: #7A7890; letter-spacing: 0.1em;
    text-transform: uppercase; border: 1px solid rgba(255,255,255,0.1);
    padding: 3px 9px; border-radius: 20px; margin-left: auto;
}

/* ── Section label ── */
.section-label {
    font-family: 'Syne', sans-serif !important;
    font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase;
    color: #7A7890; font-weight: 600; margin-bottom: 1rem; display: block;
}

/* ── Cards ── */
.card {
    background: #111118; border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px; padding: 1.5rem;
}
.card-sm {
    background: #18181F; border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px; padding: 1rem 1.2rem;
}

/* ── Result card ── */
.result-card {
    background: #111118; border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px; padding: 1.75rem; margin-top: 1.5rem;
}
.result-price {
    font-family: 'Syne', sans-serif !important;
    font-size: 3.2rem; font-weight: 800; letter-spacing: -0.04em;
    line-height: 1; margin: 0.5rem 0; color: #F0EEF8;
}
.result-price span { font-size: 1.2rem; font-weight: 400; color: #7A7890; }

/* ── Badges ── */
.badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 13px; border-radius: 20px;
    font-family: 'Syne', sans-serif !important;
    font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
}
.badge-budget  { background: rgba(200,255,71,0.12);  color: #C8FF47; border: 1px solid rgba(200,255,71,0.25); }
.badge-mid     { background: rgba(255,209,102,0.12); color: #FFD166; border: 1px solid rgba(255,209,102,0.25); }
.badge-premium { background: rgba(255,87,87,0.12);   color: #FF5757; border: 1px solid rgba(255,87,87,0.25); }

/* ── Stat boxes ── */
.stat-grid { display: flex; gap: 10px; margin-top: 1.2rem; }
.stat-box {
    flex: 1; background: #18181F; border-radius: 10px;
    padding: 12px; text-align: center;
}
.stat-val {
    font-family: 'Syne', sans-serif !important;
    font-size: 1.15rem; font-weight: 700; color: #F0EEF8;
}
.stat-key { font-size: 11px; color: #7A7890; margin-top: 3px; letter-spacing: 0.03em; }

/* ── Market bar ── */
.bar-wrap { margin-top: 1.2rem; }
.bar-label-top { font-size: 12px; color: #7A7890; margin-bottom: 6px; }
.bar-outer { height: 6px; background: #18181F; border-radius: 99px; overflow: hidden; }
.bar-inner { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #C8FF47, #FFD166, #FF5757); }
.bar-labels { display: flex; justify-content: space-between; font-size: 10px; color: #7A7890; margin-top: 4px; }

/* ── AI tip ── */
.ai-tip {
    background: #18181F; border-left: 3px solid #7B6EF6;
    border-radius: 0 10px 10px 0; padding: 12px 14px;
    margin-top: 1rem; font-size: 13px; color: #9A96B0; line-height: 1.6;
}

/* ── History items ── */
.hist-item {
    background: #111118; border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px; padding: 11px 14px; margin-bottom: 8px;
    transition: border-color 0.2s;
}
.hist-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 3px; }
.hist-car { font-size: 13px; font-weight: 500; color: #F0EEF8; }
.hist-price {
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem; font-weight: 700; color: #C8FF47;
}
.hist-meta { font-size: 11px; color: #7A7890; }
.hist-dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; margin-right: 5px; }

/* ── Sidebar stats ── */
.sidebar-stat {
    display: flex; justify-content: space-between; align-items: center;
    padding: 9px 0; border-bottom: 1px solid rgba(255,255,255,0.06);
}
.sidebar-stat:last-child { border-bottom: none; }
.sk { font-size: 12px; color: #7A7890; }
.sv { font-family: 'Syne', sans-serif !important; font-size: 13px; font-weight: 700; color: #C8FF47; }

/* ── Streamlit widget overrides ── */
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] > div > div {
    background: #18181F !important; border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important; color: #F0EEF8 !important;
    font-family: 'DM Sans', sans-serif !important; font-size: 14px !important;
}
div[data-testid="stNumberInput"] input:focus,
div[data-testid="stSelectbox"] > div > div:focus { border-color: #7B6EF6 !important; }

div[data-testid="stRadio"] > div { gap: 0 !important; }
div[data-testid="stRadio"] label {
    background: #18181F; border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px; padding: 8px 14px !important;
    color: #7A7890 !important; font-size: 13px !important; cursor: pointer;
    transition: all 0.15s; margin: 2px !important;
}
div[data-testid="stRadio"] label:has(input:checked) {
    background: #111118 !important; color: #F0EEF8 !important;
    border-color: rgba(255,255,255,0.2) !important;
}

div[data-testid="stForm"] { border: none !important; padding: 0 !important; }

.stButton > button {
    background: #C8FF47 !important; color: #0A0A0F !important;
    border: none !important; border-radius: 12px !important;
    font-family: 'Syne', sans-serif !important; font-size: 15px !important;
    font-weight: 700 !important; letter-spacing: 0.02em !important;
    padding: 0.75rem 1.5rem !important; width: 100% !important;
    transition: all 0.2s !important; box-shadow: none !important;
}
.stButton > button:hover {
    filter: brightness(1.08) !important; transform: translateY(-1px) !important;
}

div[data-testid="stWidgetLabel"] label,
div[data-testid="stWidgetLabel"] p {
    font-size: 12px !important; color: #7A7890 !important;
    font-weight: 500 !important; letter-spacing: 0.04em !important;
}
</style>
""", unsafe_allow_html=True)

# ── Brand bar ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="brand-bar">
    <div class="brand-icon">🚗</div>
    <span class="brand-name">AutoVal</span>
    <span class="brand-tag">v2.0 Pro</span>
</div>
""", unsafe_allow_html=True)

# ── Layout: left (form) | right (sidebar) ─────────────────────────────────────
col_form, col_sidebar = st.columns([2, 1], gap="large")


with col_form:
    st.markdown('<span class="section-label">Vehicle Specifications</span>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        year = st.number_input("Year of Registration", 2000, 2026, 2020)
    with r1c2:
        present_price = st.number_input("Original Price (in lakhs ₹)", 0.0, 50.0, 8.5, step=0.5)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        kms_driven = st.number_input("Total Mileage (km)", 0, 500_000, 42_000, step=1_000)
    with r2c2:
        owner = st.selectbox(
            "Previous Owners",
            options=[0, 1, 2, 3],
            format_func=lambda x: ["0 — First Owner", "1 — Second", "2 — Third", "3 — Fourth"][x],
        )

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        fuel_type = st.radio("Fuel Type", ["Petrol", "Diesel", "CNG"], horizontal=True)
    with r3c2:
        transmission = st.radio("Transmission", ["Manual", "Automatic"], horizontal=True)

    predict_clicked = st.button("⚡  Estimate Market Value")

    # ── Prediction logic ───────────────────────────────────────────────────────
    if predict_clicked:
        car_age    = 2026 - year
        km_per_year = kms_driven / max(car_age, 1)

        # Build feature vector
        input_data = {col: 0 for col in model_columns}
        input_data["Present_Price"] = present_price
        input_data["Driven_kms"]    = kms_driven
        input_data["Owner"]         = owner
        input_data["Car_Age"]       = car_age
        input_data["Km_per_year"]   = km_per_year

        for col in ["Fuel_Type_Diesel", "Fuel_Type_Petrol", "Fuel_Type_CNG"]:
            if col in input_data:
                input_data[col] = 1 if fuel_type.lower() in col.lower() else 0

        if "Transmission_Manual" in input_data:
            input_data["Transmission_Manual"] = 1 if transmission == "Manual" else 0

        input_df   = pd.DataFrame([input_data])[model_columns]
        raw_pred   = model.predict(input_df)[0]
        prediction = float(np.expm1(raw_pred))

        # Category
        if prediction < 2.5:
            cat, badge_class, dot_color = "Budget",          "badge-budget",  "#C8FF47"
        elif prediction < 6.0:
            cat, badge_class, dot_color = "Mid-range", "badge-mid",     "#FFD166"
        else:
            cat, badge_class, dot_color = "Premium",         "badge-premium", "#FF5757"

        # Market bar position (0–100 %)
        bar_pct = min(99, round((prediction / 10) * 100))

        # AI tip
        if km_per_year > 20_000:
            tip = f"⚠️ Heavy usage ({round(km_per_year/1000)}k km/year) — negotiate 10-15% below asking price."
        elif car_age > 8:
            tip = "🔍 Vehicle over 8 years old — request full service history before purchase."
        elif prediction > present_price * 0.75:
            tip = "✅ Excellent residual value for this age and mileage."
        else:
            tip = "ℹ️ Average market positioning for this vehicle profile."

        # ── Render result card via components.html (évite l'affichage brut du HTML) ──
        result_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
        <meta charset="utf-8">
        <link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@400;500&display=swap" rel="stylesheet">
        <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ background: transparent; font-family: 'DM Sans', sans-serif; color: #F0EEF8; }}
        .result-card {{
            background: #111118; border: 1px solid rgba(255,255,255,0.08);
            border-radius: 16px; padding: 1.75rem;
        }}
        .section-label {{
            font-family: 'Syne', sans-serif;
            font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase;
            color: #7A7890; font-weight: 600;
        }}
        .badge {{
            display: inline-flex; align-items: center;
            padding: 5px 13px; border-radius: 20px;
            font-family: 'Syne', sans-serif;
            font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
        }}
        .badge-budget  {{ background: rgba(200,255,71,0.12);  color: #C8FF47; border: 1px solid rgba(200,255,71,0.25); }}
        .badge-mid     {{ background: rgba(255,209,102,0.12); color: #FFD166; border: 1px solid rgba(255,209,102,0.25); }}
        .badge-premium {{ background: rgba(255,87,87,0.12);   color: #FF5757; border: 1px solid rgba(255,87,87,0.25); }}
        .result-price {{
            font-family: 'Syne', sans-serif;
            font-size: 3rem; font-weight: 800; letter-spacing: -0.04em;
            line-height: 1; margin: 0.5rem 0; color: #F0EEF8;
        }}
        .result-price span {{ font-size: 1.1rem; font-weight: 400; color: #7A7890; }}
        .stat-grid {{ display: flex; gap: 10px; margin-top: 1.2rem; }}
        .stat-box {{
            flex: 1; background: #18181F; border-radius: 10px;
            padding: 12px; text-align: center;
        }}
        .stat-val {{
            font-family: 'Syne', sans-serif;
            font-size: 1.1rem; font-weight: 700; color: #F0EEF8;
        }}
        .stat-key {{ font-size: 11px; color: #7A7890; margin-top: 3px; }}
        .bar-wrap {{ margin-top: 1.2rem; }}
        .bar-label-top {{ font-size: 12px; color: #7A7890; margin-bottom: 6px; }}
        .bar-outer {{ height: 6px; background: #18181F; border-radius: 99px; overflow: hidden; }}
        .bar-inner {{
            height: 100%; border-radius: 99px;
            background: linear-gradient(90deg, #C8FF47, #FFD166, #FF5757);
            width: {bar_pct}%;
        }}
        .bar-labels {{ display: flex; justify-content: space-between; font-size: 10px; color: #7A7890; margin-top: 4px; }}
        .ai-tip {{
            background: #18181F; border-left: 3px solid #7B6EF6;
            border-radius: 0 10px 10px 0; padding: 12px 14px;
            margin-top: 1rem; font-size: 13px; color: #9A96B0; line-height: 1.6;
        }}
        </style>
        </head>
        <body>
        <div class="result-card">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.6rem">
                <span class="section-label">Estimated Value</span>
                <span class="badge {badge_class}">{cat}</span>
            </div>
            <div class="result-price">₹ {prediction:.1f} <span>lakhs</span></div>
            <div style="font-size:13px;color:#7A7890;margin-bottom:0.25rem">
                {year} · {fuel_type} · {transmission} · {kms_driven:,} km
            </div>
            <div class="stat-grid">
                <div class="stat-box">
                    <div class="stat-val">{car_age} years</div>
                    <div class="stat-key">Vehicle Age</div>
                </div>
                <div class="stat-box">
                    <div class="stat-val">{km_per_year/1000:.1f}k</div>
                    <div class="stat-key">km/year</div>
                </div>
                <div class="stat-box">
                    <div class="stat-val">{round((prediction/present_price)*100)} %</div>
                    <div class="stat-key">Residual Value</div>
                </div>
            </div>
            <div class="bar-wrap">
                <div class="bar-label-top">Market Positioning</div>
                <div class="bar-outer"><div class="bar-inner"></div></div>
                <div class="bar-labels"><span>Budget</span><span>Mid</span><span>Premium</span></div>
            </div>
            <div class="ai-tip">{tip}</div>
        </div>
        </body>
        </html>
        """
        components.html(result_html, height=340, scrolling=False)

        # Save to history
        st.session_state.history.insert(0, {
            "year":        year,
            "fuel":        fuel_type,
            "trans":       transmission,
            "kms":         kms_driven,
            "prediction":  prediction,
            "cat":         cat,
            "dot_color":   dot_color,
        })
        st.session_state.history = st.session_state.history[:10]


with col_sidebar:

    # Prediction history
    st.markdown('<span class="section-label">History</span>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.markdown("""
        <div style="border:1px dashed rgba(255,255,255,0.1);border-radius:10px;
                    padding:2rem;text-align:center;color:#7A7890;font-size:13px">
            No estimations yet
        </div>
        """, unsafe_allow_html=True)
    else:
        items_html = ""
        for h in st.session_state.history[:6]:
            items_html += f"""
            <div class="hist-item">
                <div class="hist-top">
                    <span class="hist-car">{h['year']} — {h['fuel']}</span>
                    <span class="hist-price">₹{h['prediction']:.1f}L</span>
                </div>
                <div class="hist-meta">
                    <span class="hist-dot" style="background:{h['dot_color']}"></span>
                    {h['trans']} · {h['kms']:,} km
                </div>
            </div>"""
        st.markdown(items_html, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top:3rem;padding-top:1.5rem;border-top:1px solid rgba(255,255,255,0.06);
            text-align:center;font-size:12px;color:#7A7890;letter-spacing:0.05em">
    AutoVal Pro · 2026
</div>
""", unsafe_allow_html=True)