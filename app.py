"""Dashboard prediksi customer churn. Jalankan dengan: streamlit run app.py"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RESULTS_DIR = BASE_DIR / "hasil"

st.set_page_config(
    page_title="Churn Insight | Customer Analytics",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:#172B3A; --muted:#718096; --teal:#138A83; --line:#E4EBEF; --paper:#F5F8FA; }
    html, body, [class*="css"] { font-family:'DM Sans', sans-serif; }
    .stApp { background:radial-gradient(ellipse at 85% 0%,#E3F4F1 0,transparent 27%),var(--paper); color:var(--ink); }
    .block-container { padding-top:1.5rem; padding-bottom:3rem; max-width:1440px; }
    h1, h2, h3 { font-family:'Manrope',sans-serif; color:var(--ink); letter-spacing:-.035em; }
    h1 { font-size:2.15rem !important; font-weight:800 !important; }
    h2 { font-size:1.45rem !important; font-weight:750 !important; }
    h3 { font-size:1.08rem !important; font-weight:700 !important; }
    [data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none !important; }
    [data-testid="stTabs"] [role="tablist"] { gap:8px; border:0; padding:6px; background:#EAF0F2; border-radius:18px; width:max-content; max-width:100%; }
    [data-testid="stTabs"] button[role="tab"] { padding:11px 18px; color:#647785; font-weight:600; border-radius:14px; transition:all .2s ease; }
    [data-testid="stTabs"] button[role="tab"] p { color:#647785 !important; }
    [data-testid="stTabs"] button[aria-selected="true"] { color:var(--teal); background:#fff; border-color:transparent; box-shadow:0 3px 10px #193d4b12; }
    [data-testid="stTabs"] button[aria-selected="true"] p { color:var(--teal) !important; }
    [data-testid="stMetric"] { background:#fff; border:1px solid #E8EEF0; border-radius:22px; padding:20px 22px; box-shadow:0 8px 24px #193d4b0a; }
    [data-testid="stMetricLabel"] { color:#718096; font-weight:600; }
    [data-testid="stMetricValue"] { color:var(--ink); font-family:'Manrope',sans-serif; }
    div[data-testid="stVerticalBlock"] > div:has(> [data-testid="stForm"]) { background:#fff; }
    div.stButton > button[kind="primary"] { background:linear-gradient(100deg,#138A83,#1AA79A); border:0; border-radius:16px; font-weight:700; min-height:52px; box-shadow:0 8px 18px #138A8330; transition:all .2s ease; }
    div.stButton > button[kind="primary"]:hover { background:linear-gradient(100deg,#0E716B,#138A83); transform:translateY(-1px); box-shadow:0 11px 22px #138A8338; }
    div[data-testid="stAlert"] { border-radius:18px; border:0; }
    div[data-testid="stExpander"] { border:1px solid var(--line); border-radius:18px; background:#fff; overflow:hidden; }
    .eyebrow { color:#138A83; text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; font-weight:700; margin-bottom:.35rem; }
    .hero { position:relative; isolation:isolate; overflow:hidden; background:linear-gradient(118deg,#102F3D 0%,#176C6B 66%,#1A8980 100%); padding:34px 38px 38px; border-radius:30px 30px 92px 30px; color:white; margin:0 0 24px; box-shadow:0 18px 42px #12344220; }
    .hero::before { content:""; position:absolute; z-index:-1; width:330px; height:330px; right:7%; top:-238px; border-radius:48% 52% 61% 39%; background:rgba(156,239,222,.13); box-shadow:0 0 0 22px rgba(156,239,222,.05),0 0 0 48px rgba(156,239,222,.035),0 0 0 78px rgba(156,239,222,.025); transform:rotate(-24deg); }
    .hero::after { content:""; position:absolute; z-index:-1; width:310px; height:230px; right:-58px; bottom:-152px; border-radius:48% 52% 0 0; background:rgba(154,236,220,.16); transform:rotate(-18deg); box-shadow:-30px -14px 0 rgba(154,236,220,.07); }
    .hero h1 { position:relative; color:white !important; margin:0 0 7px; font-size:2.5rem !important; }
    .hero p { position:relative; color:#D2E7E7; margin:0; font-size:1rem; max-width:620px; }
    .hero-chip { display:inline-flex; align-items:center; gap:8px; padding:6px 11px; margin-bottom:12px; border:1px solid #FFFFFF35; border-radius:999px; background:#FFFFFF12; color:#D9F5EF; font-size:.69rem; font-weight:700; letter-spacing:.11em; text-transform:uppercase; backdrop-filter:blur(8px); }
    [data-testid="stVerticalBlockBorderWrapper"] { border-color:#E8EEF0 !important; border-radius:22px !important; background:#FFFFFF; box-shadow:0 8px 24px #193d4b09; }
    .section-note { color:#718096; margin-top:-8px; margin-bottom:20px; }
    .form-card { background:white; border:1px solid var(--line); border-radius:14px; padding:18px 20px 8px; }
    .form-card h3 { margin-top:0; }
    .result-label { color:#718096; font-size:.85rem; margin-bottom:4px; }
    .result-number { font:800 2.1rem 'Manrope',sans-serif; color:#172B3A; }
    .stDataFrame { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
    @media (max-width: 768px) {
      .block-container { padding-left:1rem !important; padding-right:1rem !important; padding-top:1rem !important; }
      .hero { width:calc(100% + 2rem); margin-left:-1rem; margin-right:-1rem; padding:30px 24px 36px; border-radius:0 0 68px 0; }
      .hero h1 { font-size:2.1rem !important; }
      [data-testid="stTabs"] { width:100%; }
      [data-testid="stTabs"] [role="tablist"] { width:100% !important; max-width:100%; display:flex; flex-wrap:nowrap; overflow-x:auto; }
      [data-testid="stTabs"] button[role="tab"] { flex:0 0 auto !important; width:max-content !important; min-width:max-content !important; padding:10px 12px; white-space:nowrap; }
      [data-testid="stTabs"] button[role="tab"] [data-testid="stMarkdownContainer"],
      [data-testid="stTabs"] button[role="tab"] p { white-space:nowrap !important; color:#526875 !important; }
      [data-testid="stTabs"] button[aria-selected="true"] p { color:#138A83 !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    return {
        "Random Forest": joblib.load(MODEL_DIR / "rf_model.pkl"),
        "XGBoost": joblib.load(MODEL_DIR / "xgb_model.pkl"),
    }


@st.cache_data
def load_metrics():
    with (MODEL_DIR / "metrics.json").open(encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


models = load_models()
metrics = load_metrics()
data = load_data()
best_model = metrics.get("_best_model", "Random Forest")

st.markdown(
    f"""<div class="hero">
      <div class="hero-chip">Customer analytics <span>·</span> Telco</div>
      <h1>Churn Insight</h1>
      <p>Pahami risiko pelanggan, bandingkan model, dan temukan pola churn dalam satu dashboard.</p>
    </div>""",
    unsafe_allow_html=True,
)

tab_predict, tab_models, tab_data = st.tabs(
    ["🔮  Prediksi pelanggan", "📊  Evaluasi model", "🗂️  Eksplorasi data"]
)

with tab_predict:
    st.subheader("Cek risiko churn pelanggan")
    st.markdown('<p class="section-note">Lengkapi profil dan layanan pelanggan untuk mendapatkan estimasi risiko.</p>', unsafe_allow_html=True)
    model_col, model_note = st.columns([1, 2])
    with model_col:
        model_name = st.selectbox(
            "Model prediksi", list(models.keys()),
            index=list(models.keys()).index(best_model) if best_model in models else 0,
        )
    with model_note:
        st.caption(f"Model dengan F1-score terbaik pada data uji: {best_model}")

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("### Profil pelanggan")
            gender = st.selectbox("Jenis kelamin", ["Female", "Male"])
            senior = st.selectbox("Berusia 65 tahun ke atas?", ["Tidak", "Ya"])
            partner = st.selectbox("Memiliki pasangan", ["Yes", "No"])
            dependents = st.selectbox("Memiliki tanggungan", ["Yes", "No"])
            tenure = st.slider("Lama berlangganan", 0, 72, 12, format="%d bulan")
    with c2:
        with st.container(border=True):
            st.markdown("### Layanan")
            phone = st.selectbox("Layanan telepon", ["Yes", "No"])
            multi = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Layanan internet", ["DSL", "Fiber optic", "No"])
            service_options = ["No internet service"] if internet == "No" else ["No", "Yes"]
            security = st.selectbox("Online security", service_options)
            backup = st.selectbox("Online backup", service_options)
            protection = st.selectbox("Device protection", service_options)
            support = st.selectbox("Tech support", service_options)
            tv = st.selectbox("Streaming TV", service_options)
            movies = st.selectbox("Streaming movies", service_options)
    with c3:
        with st.container(border=True):
            st.markdown("### Kontrak & tagihan")
            contract = st.selectbox("Jenis kontrak", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Tagihan tanpa kertas", ["Yes", "No"])
            payment = st.selectbox("Metode pembayaran", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly = st.number_input("Tagihan bulanan (USD)", 0.0, 200.0, 70.0, step=1.0)
            total = st.number_input(
                "Total tagihan (USD)", 0.0, 10000.0,
                float(round(monthly * tenure, 2)), step=10.0,
                help="Nilai awal dihitung dari tagihan bulanan × lama berlangganan. Sesuaikan jika perlu.",
            )

    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": 1 if senior == "Ya" else 0,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": multi if phone == "Yes" else "No phone service",
        "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])

    if st.button("🔮  Hitung risiko churn", type="primary", use_container_width=True):
        probability = models[model_name].predict_proba(row)[0, 1]
        is_churn = probability >= 0.5
        st.markdown("#### Hasil prediksi")
        left, right = st.columns([1, 1.2], gap="large")
        with left:
            color = "#D1495B" if is_churn else "#138A83"
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=probability * 100,
                number={"suffix": "%", "font": {"color": color, "size": 44}},
                title={"text": "Probabilitas churn", "font": {"color": "#718096", "size": 15}},
                gauge={"axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#AAB8C0"},
                       "bar": {"color": color, "thickness": .28},
                       "bgcolor": "white", "borderwidth": 0,
                       "steps": [{"range": [0, 30], "color": "#E4F3EF"},
                                 {"range": [30, 60], "color": "#FFF2D7"},
                                 {"range": [60, 100], "color": "#FBE8E9"}]},
            ))
            fig.update_layout(height=280, margin=dict(t=65, b=15, l=25, r=25), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with right:
            if is_churn:
                st.error(f"**Risiko churn tinggi · {probability * 100:.1f}%**")
                st.markdown("**Langkah yang disarankan**")
                st.write("Hubungi pelanggan secara proaktif, tinjau kendala layanan, dan pertimbangkan penawaran yang relevan.")
            else:
                st.success(f"**Risiko churn rendah · {probability * 100:.1f}%**")
                st.markdown("**Langkah yang disarankan**")
                st.write("Jaga kualitas layanan dan tawarkan produk tambahan yang sesuai dengan kebutuhan pelanggan.")
            st.caption(f"Ambang klasifikasi: 50% · Model: {model_name}")
            st.markdown("**Perkiraan dari tiap model**")
            comparisons = pd.DataFrame({
                "Model": list(models.keys()),
                "Probabilitas churn": [f"{model.predict_proba(row)[0, 1] * 100:.1f}%" for model in models.values()],
            })
            st.dataframe(comparisons, hide_index=True, use_container_width=True)

with tab_models:
    st.subheader("Performa pada data uji")
    st.markdown('<p class="section-note">Metrik dihitung pada 20% data yang disisihkan untuk pengujian.</p>', unsafe_allow_html=True)
    model_names = [name for name in models if name in metrics]
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    score_table = pd.DataFrame({name: {key: metrics[name][key] for key in metric_keys} for name in model_names}).T
    cards = st.columns(5)
    for card, key, label in zip(cards, metric_keys, ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]):
        card.metric(label, f"{metrics[best_model][key]:.1%}" if best_model in metrics else "—")
    st.markdown("\n")
    chart_col, info_col = st.columns([1.4, 1], gap="large")
    with chart_col:
        fig = go.Figure()
        palette = ["#138A83", "#84A8B2"]
        for idx, name in enumerate(model_names):
            fig.add_bar(name=name, x=[key.replace("_", " ").upper() for key in metric_keys],
                        y=score_table.loc[name].tolist(), marker_color=palette[idx % len(palette)])
        fig.update_layout(barmode="group", yaxis_range=[0, 1], height=380,
                          title="Perbandingan metrik", legend_title_text="",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
                          margin=dict(t=60, b=25, l=15, r=15),
                          yaxis=dict(title="Skor", gridcolor="#E9EFF2", tickformat=".0%"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with info_col:
        st.markdown("#### Ringkasan skor")
        display_table = score_table.rename(columns={
            "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score", "roc_auc": "ROC-AUC"
        })
        st.dataframe(display_table.style.format("{:.3f}").highlight_max(axis=0, color="#D8F0E9"), use_container_width=True)
        st.success(f"Model dengan F1-score tertinggi: **{best_model}**")
        st.caption("F1-score menyeimbangkan precision dan recall. ROC-AUC mengukur kemampuan model membedakan dua kelas.")

    st.markdown("#### Visual evaluasi")
    image_cols = st.columns(2, gap="large")
    for col, filename, caption in [
        (image_cols[0], "confusion_matrix.png", "Confusion matrix"),
        (image_cols[1], "roc_curve.png", "Kurva ROC"),
    ]:
        image_path = RESULTS_DIR / filename
        if image_path.exists():
            col.image(str(image_path), caption=caption, use_container_width=True)
    importance_path = RESULTS_DIR / "feature_importance.png"
    if importance_path.exists():
        st.image(str(importance_path), caption="Fitur terpenting", use_container_width=True)
    with st.expander("Parameter terbaik hasil GridSearchCV"):
        st.json({name: metrics[name]["best_params"] for name in model_names})

with tab_data:
    st.subheader("Kenali pola pelanggan")
    st.markdown('<p class="section-note">Ringkasan dataset dan tingkat churn berdasarkan karakteristik pelanggan.</p>', unsafe_allow_html=True)
    churn_rate = (data["Churn"] == "Yes").mean() * 100
    total_customers = len(data)
    churn_customers = int((data["Churn"] == "Yes").sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total pelanggan", f"{total_customers:,}")
    k2.metric("Pelanggan churn", f"{churn_customers:,}")
    k3.metric("Rasio churn", f"{churn_rate:.1f}%")
    k4.metric("Jumlah fitur", f"{data.shape[1] - 2}")
    st.markdown("\n")
    chart_col, control_col = st.columns([1.5, 1], gap="large")
    with control_col:
        segment = st.selectbox("Bandingkan churn berdasarkan", [
            "Contract", "InternetService", "PaymentMethod", "TechSupport",
            "PaperlessBilling", "gender", "SeniorCitizen",
        ])
        labels = {
            "Contract": "Jenis kontrak", "InternetService": "Layanan internet",
            "PaymentMethod": "Metode pembayaran", "TechSupport": "Tech support",
            "PaperlessBilling": "Tagihan tanpa kertas", "gender": "Jenis kelamin",
            "SeniorCitizen": "Pelanggan senior",
        }
        rate = (data.groupby(segment)["Churn"].apply(lambda values: (values == "Yes").mean() * 100)
                .sort_values(ascending=False).reset_index(name="Churn (%)"))
        st.caption(f"Persentase churn untuk tiap kategori {labels[segment].lower()}.")
    with chart_col:
        fig = go.Figure(go.Bar(
            x=rate[segment].astype(str), y=rate["Churn (%)"],
            marker={"color": rate["Churn (%)"], "colorscale": [[0, "#A8D9D2"], [1, "#138A83"]]},
            text=rate["Churn (%)"].round(1).astype(str) + "%", textposition="outside",
        ))
        fig.update_layout(height=390, title=f"Rasio churn menurut {labels[segment].lower()}",
                          yaxis_title="Pelanggan churn", yaxis=dict(ticksuffix="%", gridcolor="#E9EFF2"),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
                          margin=dict(t=60, b=25, l=15, r=15), showlegend=False)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with st.expander("Lihat 100 baris data"):
        st.dataframe(data.head(100), use_container_width=True, hide_index=True)
