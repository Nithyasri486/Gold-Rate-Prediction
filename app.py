import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from datetime import datetime
import base64

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Gold Price Predictor",
    page_icon="🪙",
    layout="wide"
)

# ─────────────────────────────────────────────
# Load background image as base64
# ─────────────────────────────────────────────
def get_base64_img(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg_b64 = get_base64_img("gold_bg.png")

# ─────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;700;900&family=Inter:wght@300;400;600;700&display=swap');

/* ── Full-page background ── */
.stApp {{
    background-image: url("data:image/png;base64,{bg_b64}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}

/* Dark overlay on top of bg */
.stApp::before {{
    content: "";
    position: fixed;
    inset: 0;
    background: linear-gradient(
        160deg,
        rgba(5,5,15,0.82) 0%,
        rgba(20,15,5,0.78) 50%,
        rgba(5,5,15,0.88) 100%
    );
    z-index: 0;
    pointer-events: none;
}}

/* Ensure content is on top */
.main .block-container {{
    position: relative;
    z-index: 1;
    padding-top: 2rem;
    max-width: 1200px;
}}

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    color: #f0e6c8;
}}

/* ── Header ── */
.gold-title {{
    font-family: 'Cinzel', serif;
    font-size: 3.2rem;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(90deg, #c8962a, #ffd700, #f0c040, #ffd700, #c8962a);
    background-size: 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmer 3s linear infinite;
    letter-spacing: 3px;
    text-shadow: none;
    margin-bottom: 0.3rem;
}}
@keyframes shimmer {{
    0%   {{ background-position: 0% }}
    100% {{ background-position: 200% }}
}}
.gold-sub {{
    text-align: center;
    color: #c9a84c;
    font-size: 1.05rem;
    margin-bottom: 0.4rem;
    letter-spacing: 1.5px;
    font-weight: 300;
}}
.gold-line {{
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, #ffd700, transparent);
    margin: 0.8rem auto 2rem auto;
    width: 60%;
}}

/* ── Glass Cards ── */
.glass-card {{
    background: linear-gradient(135deg,
        rgba(255,215,0,0.12) 0%,
        rgba(180,120,0,0.08) 100%
    );
    border: 1px solid rgba(255,215,0,0.35);
    border-radius: 20px;
    padding: 1.6rem 2rem;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 8px 32px rgba(200,150,0,0.15), inset 0 1px 0 rgba(255,215,0,0.15);
    margin-bottom: 1.2rem;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}}
.glass-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 14px 40px rgba(200,150,0,0.25), inset 0 1px 0 rgba(255,215,0,0.2);
}}

/* ── Predict Result Card ── */
.predict-card {{
    background: linear-gradient(135deg,
        rgba(255,215,0,0.18) 0%,
        rgba(200,150,42,0.12) 100%
    );
    border: 2px solid rgba(255,215,0,0.55);
    border-radius: 22px;
    padding: 2rem;
    text-align: center;
    backdrop-filter: blur(18px);
    box-shadow: 0 10px 40px rgba(200,150,0,0.3), 0 0 80px rgba(255,215,0,0.08);
    margin-top: 1rem;
    animation: fadeInUp 0.5s ease;
}}
@keyframes fadeInUp {{
    from {{ opacity:0; transform: translateY(20px); }}
    to   {{ opacity:1; transform: translateY(0); }}
}}
.predict-label {{
    color: #c9a84c;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}}
.predict-result {{
    font-family: 'Cinzel', serif;
    font-size: 2.8rem;
    font-weight: 900;
    background: linear-gradient(90deg, #f7971e, #ffd700, #f7971e);
    background-size: 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmer 2s linear infinite;
}}
.predict-gram  {{ color: #d4b86a; font-size: 1.1rem; margin-top: 0.35rem; }}
.predict-unit  {{ color: #806840; font-size: 0.75rem; margin-top: 0.25rem; }}

/* ── Placeholder card ── */
.placeholder-card {{
    background: rgba(255,215,0,0.04);
    border: 1px dashed rgba(255,215,0,0.25);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin-top: 1rem;
    color: #6b5c38;
}}

/* ── Section header ── */
.section-header {{
    font-family: 'Cinzel', serif;
    font-size: 0.95rem;
    font-weight: 700;
    color: #ffd700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}}

/* ── Button ── */
div.stButton > button {{
    background: linear-gradient(90deg, #c8962a, #ffd700, #c8962a) !important;
    background-size: 200% !important;
    color: #1a0f00 !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 0.65rem 2rem !important;
    width: 100%;
    letter-spacing: 1px;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(200,150,0,0.35) !important;
}}
div.stButton > button:hover {{
    transform: scale(1.05) !important;
    box-shadow: 0 8px 30px rgba(255,215,0,0.5) !important;
    background-position: right !important;
}}

/* Date input */
div[data-testid="stDateInput"] input {{
    background: rgba(255,215,0,0.06) !important;
    border: 1px solid rgba(255,215,0,0.3) !important;
    border-radius: 12px !important;
    color: #f0e6c8 !important;
    font-size: 1rem;
}}

/* Divider */
hr.gold-divider {{
    border: none;
    border-top: 1px solid rgba(255,215,0,0.18);
    margin: 1.5rem 0;
}}

/* DataFrame */
[data-testid="stDataFrame"] {{
    background: rgba(0,0,0,0.3) !important;
    border-radius: 12px;
    border: 1px solid rgba(255,215,0,0.15);
}}

/* Scrollbar */
::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-track {{ background: rgba(0,0,0,0.2); }}
::-webkit-scrollbar-thumb {{ background: rgba(255,215,0,0.3); border-radius: 3px; }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("Gold Price.csv")
    df['Date']    = pd.to_datetime(df['Date'])
    df            = df.sort_values('Date').reset_index(drop=True)
    df['day_idx'] = (df['Date'] - df['Date'].min()).dt.days
    return df

df = load_data()

# ─────────────────────────────────────────────
# Train Model
# ─────────────────────────────────────────────
@st.cache_resource
def train_model(df):
    X = df[['day_idx']].values
    y = df['Price'].values
    model = make_pipeline(PolynomialFeatures(degree=3), LinearRegression())
    model.fit(X, y)
    return model

model   = train_model(df)
ref_date = df['Date'].min()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<p class="gold-title">🪙 GOLD PRICE ORACLE</p>', unsafe_allow_html=True)
st.markdown('<p class="gold-sub">Powered by Machine Learning · Predict Any Date Instantly</p>', unsafe_allow_html=True)
st.markdown('<hr class="gold-line">', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LAYOUT
# ─────────────────────────────────────────────
left, right = st.columns([1, 2.2], gap="large")

# ───── LEFT PANEL ─────
with left:
    st.markdown('<p class="section-header">📅 Predict Any Date</p>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        selected_date = st.date_input("", value=datetime.today(), label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

    predict_clicked = st.button("🔮 Predict Gold Price")

    if predict_clicked:
        sel      = pd.to_datetime(selected_date)
        day_idx  = (sel - ref_date).days
        pred_pavan = model.predict([[day_idx]])[0]
        pred_gram  = pred_pavan / 8

        st.markdown(f"""
        <div class="predict-card">
            <div class="predict-label">🏆 Predicted Gold Price</div>
            <div class="predict-result">₹ {pred_pavan:,.0f}</div>
            <div class="predict-gram">≈ ₹ {pred_gram:,.0f} per gram</div>
            <div class="predict-unit">Per Pavan (8 grams) &nbsp;·&nbsp; {sel.strftime('%d %b %Y')}</div>
        </div>
        """, unsafe_allow_html=True)
        st.balloons()
    else:
        st.markdown("""
        <div class="placeholder-card">
            <div style="font-size:2rem;">🪙</div>
            <div style="color:#6b5c38; margin-top:0.4rem; font-size:0.88rem;">
                Select a date &amp; click<br><b style="color:#a0844a;">Predict Gold Price</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ───── RIGHT PANEL ─────
with right:
    st.markdown('<p class="section-header">📈 Historical Price Trend</p>', unsafe_allow_html=True)

    # Trend forecast extension
    x_range     = np.arange(df['day_idx'].min(), df['day_idx'].max() + 500)
    dates_range = [ref_date + pd.Timedelta(days=int(d)) for d in x_range]
    pred_trend  = model.predict(x_range.reshape(-1, 1))

    fig = go.Figure()

    # Actual prices — gradient-filled area
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['Price'],
        mode='lines',
        name='Actual Price',
        line=dict(color='#ffd700', width=2),
        fill='tozeroy',
        fillcolor='rgba(255,215,0,0.07)',
        hovertemplate='<b>%{x|%d %b %Y}</b><br>₹ %{y:,.0f}<extra></extra>'
    ))

    # Trend / Forecast
    fig.add_trace(go.Scatter(
        x=dates_range, y=pred_trend,
        mode='lines',
        name='Model Trend',
        line=dict(color='#f7971e', width=2, dash='dot'),
        hovertemplate='<b>%{x|%d %b %Y}</b><br>₹ %{y:,.0f}<extra></extra>'
    ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#c9a84c', family='Inter'),
        xaxis=dict(
            showgrid=False,
            color='#6b5c38',
            title='',
            showline=True,
            linecolor='rgba(255,215,0,0.2)'
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor='rgba(255,215,0,0.06)',
            color='#6b5c38',
            tickprefix='₹ ',
            title='Price per Pavan (8g)',
            title_font=dict(color='#c9a84c', size=11),
            showline=True,
            linecolor='rgba(255,215,0,0.2)'
        ),
        legend=dict(
            bgcolor='rgba(0,0,0,0.3)',
            bordercolor='rgba(255,215,0,0.2)',
            borderwidth=1,
            font=dict(color='#c9a84c')
        ),
        hovermode='x unified',
        margin=dict(l=0, r=0, t=10, b=0),
        height=370,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Recent records table
    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
    st.markdown('<p class="section-header">📋 Recent 5 Records</p>', unsafe_allow_html=True)

    recent = df.tail(5)[['Date','Price','Open','High','Low','Chg%']].copy()
    recent['Date']  = recent['Date'].dt.strftime('%d %b %Y')
    recent['Price'] = recent['Price'].apply(lambda x: f"₹ {x:,.0f}")
    recent['Open']  = recent['Open'].apply(lambda x: f"₹ {x:,.0f}")
    recent['High']  = recent['High'].apply(lambda x: f"₹ {x:,.0f}")
    recent['Low']   = recent['Low'].apply(lambda x: f"₹ {x:,.0f}")
    recent['Chg%']  = recent['Chg%'].apply(lambda x: f"{'🟢' if x>=0 else '🔴'} {x:.2f}%")
    recent = recent.iloc[::-1].reset_index(drop=True)
    st.dataframe(recent, use_container_width=True, hide_index=True)

# Footer
st.markdown("""
<hr class="gold-divider">
<p style="text-align:center; color:#4a3d24; font-size:0.78rem; letter-spacing:0.5px;">
⚡ Polynomial Regression Model &nbsp;|&nbsp; 
🏷️ Prices per Pavan (8g) &nbsp;|&nbsp; 
📊 3,104 historical records &nbsp;|&nbsp;
⚠️ For educational purposes only
</p>
""", unsafe_allow_html=True)
