import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf

st.set_page_config(page_title="SentimentSpill", page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap');

*, html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background: #070711 !important; }
.stApp > header { background: transparent !important; }
[class*="css"] { background-color: #070711 !important; color: #c9d1d9 !important; }
h1,h2,h3 { font-family: 'Syne', sans-serif !important; color: #fff !important; }

.brand { font-family:'Syne',sans-serif; font-size:2rem; font-weight:800; color:#00ff88; letter-spacing:-1px; }
.brand-sub { font-size:0.8rem; color:#8892a0; letter-spacing:2px; text-transform:uppercase; margin-top:2px; }
.pill { display:inline-block; background:#0d1117; border:1px solid #00ff8840; border-radius:20px; padding:4px 14px; font-size:0.72rem; color:#00ff88; letter-spacing:1px; font-family:'Syne',sans-serif; }

.score-card { background:#0d1117; border:1px solid #1a1f2e; border-radius:16px; padding:18px; margin:4px 0; }
.card-ticker { font-family:'Syne',sans-serif; font-size:1.2rem; font-weight:800; color:#fff; }
.card-company { font-size:0.72rem; color:#8892a0; margin-top:2px; }
.card-ring { width:52px; height:52px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-family:'Syne',sans-serif; font-size:1rem; font-weight:800; border:2px solid; float:right; margin-top:-4px; }
.ring-up { border-color:#00ff88; color:#00ff88; background:rgba(0,255,136,0.07); }
.ring-down { border-color:#ff4444; color:#ff4444; background:rgba(255,68,68,0.07); }
.ring-mid { border-color:#f59e0b; color:#f59e0b; background:rgba(245,158,11,0.07); }
.card-stat { font-size:0.72rem; color:#8892a0; margin-top:10px; }
.card-val { font-family:'Syne',sans-serif; font-size:0.9rem; font-weight:700; }
.up { color:#00ff88; } .down { color:#ff4444; } .mid { color:#f59e0b; }

.pred-box { background:#0d1117; border:1px solid #1a1f2e; border-radius:20px; padding:28px; text-align:center; }
.pred-dir { font-family:'Syne',sans-serif; font-size:3rem; font-weight:800; line-height:1; }
.stat-card { background:#0d1117; border:1px solid #1a1f2e; border-radius:12px; padding:14px 18px; margin:4px 0; }
.stat-val { font-family:'Syne',sans-serif; font-size:1.5rem; font-weight:800; color:#fff; }
.stat-lbl { font-size:0.68rem; color:#8892a0; text-transform:uppercase; letter-spacing:1px; margin-top:2px; }

.sec { font-size:0.65rem; color:#8892a0; text-transform:uppercase; letter-spacing:3px; margin:24px 0 10px; padding-bottom:6px; border-bottom:1px solid #161b22; font-family:'Syne',sans-serif; }

.test-row { background:#0d1117; border:1px solid #1a1f2e; border-radius:10px; padding:12px 18px; margin:5px 0; display:flex; align-items:center; justify-content:space-between; }
.ok-tag { background:rgba(0,255,136,0.1); border:1px solid rgba(0,255,136,0.3); color:#00ff88; padding:2px 10px; border-radius:20px; font-size:0.7rem; font-family:'Syne',sans-serif; }
.no-tag { background:rgba(255,68,68,0.1); border:1px solid rgba(255,68,68,0.3); color:#ff4444; padding:2px 10px; border-radius:20px; font-size:0.7rem; font-family:'Syne',sans-serif; }

.stTabs [data-baseweb="tab-list"] { background:#0d1117; border-radius:12px; padding:4px; gap:2px; border:1px solid #1a1f2e; }
.stTabs [data-baseweb="tab"] { background:transparent; color:#8892a0; border-radius:8px; font-size:0.75rem; font-family:'Syne',sans-serif; font-weight:600; }
.stTabs [aria-selected="true"] { background:rgba(0,255,136,0.1) !important; color:#00ff88 !important; border:1px solid rgba(0,255,136,0.2) !important; }
.stSelectbox > div > div { background:#0d1117 !important; border:1px solid #1a1f2e !important; border-radius:10px !important; color:#c9d1d9 !important; }
.stMultiSelect > div > div { background:#0d1117 !important; border:1px solid #1a1f2e !important; border-radius:10px !important; }
.stButton > button { background:linear-gradient(135deg,#00ff88,#00b4d8) !important; color:#070711 !important; font-family:'Syne',sans-serif !important; font-weight:800 !important; border:none !important; border-radius:10px !important; width:100% !important; letter-spacing:1px; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("data/features.csv")

@st.cache_resource
def load_model():
    m = pickle.load(open("data/model.pkl","rb"))
    s = pickle.load(open("data/scaler.pkl","rb"))
    f = pickle.load(open("data/features_list.pkl","rb"))
    return m,s,f

@st.cache_data
def load_test():
    try: return pd.read_csv("data/test_results_q1_2026.csv")
    except: return None

@st.cache_data(ttl=3600)
def get_prices(tickers, start, end):
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    return raw["Close"]

df = load_data()
model,scaler,features = load_model()
test_df = load_test()

COMPANIES = {"NVDA":"NVIDIA","AMD":"AMD","INTC":"Intel","MSFT":"Microsoft","GOOGL":"Google","META":"Meta","AMZN":"Amazon","SMCI":"Super Micro","ARM":"Arm Holdings"}
COLORS = ["#00ff88","#00b4d8","#f59e0b","#ec4899","#8b5cf6","#06b6d4","#f97316","#84cc16","#e879f9"]

def T(h=380):
    return dict(paper_bgcolor="#070711", plot_bgcolor="#0d1117",
                font=dict(family="Inter",color="#8892a0"),
                height=h, margin=dict(l=16,r=16,t=28,b=16))

# Header
c1,c2 = st.columns([4,1])
with c1:
    st.markdown('<div class="brand">SentimentSpill 🧠</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">AI hype spillover · Pre-earnings direction predictor</div>', unsafe_allow_html=True)
with c2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div style="text-align:right"><span class="pill">FinHack 2026 · Case 4</span></div>', unsafe_allow_html=True)

st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

tab1,tab2,tab3,tab4,tab5,tab6 = st.tabs([
    "🔮 Predictor","📊 Q1 2026 Test","📈 Sentiment History","🕸 Spillover Network","🏆 Model Comparison","💹 Stock Prices"
])

# ══════════════════════════════════
# TAB 1 — PREDICTOR
# ══════════════════════════════════
with tab1:
    st.markdown('<div class="sec">Select earnings event</div>', unsafe_allow_html=True)
    cc1,cc2,cc3 = st.columns([1,1,1])
    with cc1:
        ticker = st.selectbox("Company", sorted(df["ticker"].unique()), format_func=lambda x:f"{x}  ·  {COMPANIES.get(x,x)}")
    with cc2:
        dates = sorted(df[df["ticker"]==ticker]["earnings_date"].unique(), reverse=True)
        sel_date = st.selectbox("Earnings date", dates)
    with cc3:
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("PREDICT →")

    row = df[(df["ticker"]==ticker)&(df["earnings_date"]==sel_date)]
    if not row.empty:
        row = row.iloc[0]
        X = scaler.transform(pd.DataFrame([row[features]]))
        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0][1]
        actual = row["label"]
        correct = pred==actual
        ret = row["post_return_5d"]*100

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        p1,p2,p3,p4 = st.columns([2,1,1,1])

        with p1:
            d = "↑ BULLISH" if pred==1 else "↓ BEARISH"
            dc = "#00ff88" if pred==1 else "#ff4444"
            rc = "#00ff88" if correct else "#ff4444"
            rt = "CORRECT ✓" if correct else "WRONG ✗"
            st.markdown(f"""<div class="pred-box">
                <div style="font-size:0.65rem;color:#8892a0;letter-spacing:2px;text-transform:uppercase;margin-bottom:10px">Prediction</div>
                <div class="pred-dir" style="color:{dc}">{d}</div>
                <div style="color:#8892a0;font-size:0.9rem;margin-top:6px">{prob*100:.0f}% confidence</div>
                <div style="margin-top:14px;font-family:'Syne',sans-serif;font-weight:700;font-size:0.85rem;color:{rc};letter-spacing:1px">{rt}</div>
            </div>""", unsafe_allow_html=True)

        with p2:
            rc2 = "up" if ret>0 else "down"
            st.markdown(f"""
            <div class="stat-card"><div class="stat-lbl">Actual 5d return</div><div class="stat-val {rc2}">{ret:+.1f}%</div></div>
            <div class="stat-card"><div class="stat-lbl">Own sentiment</div><div class="stat-val" style="color:#00b4d8">{row['sentiment_score']:+.3f}</div></div>
            """, unsafe_allow_html=True)
        with p3:
            st.markdown(f"""
            <div class="stat-card"><div class="stat-lbl">Peer spillover</div><div class="stat-val" style="color:#f59e0b">{row['spillover_sentiment']:+.3f}</div></div>
            <div class="stat-card"><div class="stat-lbl">VIX at earnings</div><div class="stat-val mid">{row['vix_at_earnings']:.1f}</div></div>
            """, unsafe_allow_html=True)
        with p4:
            rc3 = "up" if row['pre_momentum_3d']>0 else "down"
            st.markdown(f"""
            <div class="stat-card"><div class="stat-lbl">Pre-momentum 3d</div><div class="stat-val {rc3}">{row['pre_momentum_3d']*100:+.2f}%</div></div>
            <div class="stat-card"><div class="stat-lbl">Articles (7d)</div><div class="stat-val" style="color:#c9d1d9">{int(row['num_articles'])}</div></div>
            """, unsafe_allow_html=True)

        # Company cards
        st.markdown('<div class="sec">All companies snapshot</div>', unsafe_allow_html=True)
        tickers_all = sorted(df["ticker"].unique())
        cols = st.columns(len(tickers_all))
        for i,t in enumerate(tickers_all):
            tdf = df[df["ticker"]==t].sort_values("earnings_date")
            avg_s = tdf["sentiment_score"].mean()
            wr = tdf["label"].mean()*100
            lr = tdf.iloc[-1]["post_return_5d"]*100
            rc_ = "ring-up" if avg_s>0.15 else ("ring-down" if avg_s<0 else "ring-mid")
            lrc = "up" if lr>0 else "down"
            hl = "border-color:#00ff8850;" if t==ticker else ""
            with cols[i]:
                st.markdown(f"""<div class="score-card" style="{hl}">
                    <div class="card-ticker">{t}</div>
                    <div class="card-company">{COMPANIES.get(t,t)}</div>
                    <div class="card-ring {rc_}">{avg_s:+.2f}</div>
                    <div style="clear:both;margin-top:10px"></div>
                    <div class="card-stat">Win rate<br><span class="card-val up">{wr:.0f}%</span></div>
                    <div class="card-stat" style="margin-top:6px">Last return<br><span class="card-val {lrc}">{lr:+.1f}%</span></div>
                </div>""", unsafe_allow_html=True)

        # Radar + gauges
        st.markdown('<div class="sec">Signal breakdown</div>', unsafe_allow_html=True)
        r1,r2 = st.columns(2)
        with r1:
            rv = [min(1,abs(row["pre_momentum_3d"])*8), min(1,abs(row["pre_momentum_5d"])*8),
                  min(1,max(0,row["sentiment_score"]*2)), min(1,max(0,row["spillover_sentiment"]*2)),
                  min(1,max(0,(30-row["vix_at_earnings"])/30)), min(1,abs(row["spy_return_5d"])*8)]
            rl = ["Pre-momentum 3d","Pre-momentum 5d","Own sentiment","Peer spillover","Low VIX","SPY return"]
            fig_r = go.Figure(go.Scatterpolar(r=rv+[rv[0]], theta=rl+[rl[0]], fill='toself',
                fillcolor='rgba(0,255,136,0.06)', line=dict(color='#00ff88',width=2), marker=dict(color='#00ff88',size=6)))
            fig_r.update_layout(T(300), polar=dict(bgcolor="#0d1117",
                radialaxis=dict(visible=True,range=[0,1],gridcolor="#1a1f2e",color="#8892a0"),
                angularaxis=dict(gridcolor="#1a1f2e",color="#8892a0",tickfont=dict(size=10,color="#8892a0"))))
            st.plotly_chart(fig_r, use_container_width=True)

        with r2:
            fig_g = make_subplots(rows=1,cols=2,specs=[[{"type":"indicator"},{"type":"indicator"}]])
            for col_n,(val,title,color) in enumerate([(row["sentiment_score"],"Own Sentiment","#00b4d8"),(row["spillover_sentiment"],"Peer Spillover","#f59e0b")],1):
                fig_g.add_trace(go.Indicator(
                    mode="gauge+number", value=val,
                    title=dict(text=title,font=dict(color="#8892a0",size=11)),
                    number=dict(font=dict(color=color,size=26,family="Syne")),
                    gauge=dict(axis=dict(range=[-1,1],tickcolor="#8892a0",tickfont=dict(color="#8892a0")),
                               bar=dict(color=color,thickness=0.6),bgcolor="#0d1117",bordercolor="#1a1f2e",
                               steps=[dict(range=[-1,0],color="rgba(255,68,68,0.06)"),
                                      dict(range=[0,1],color=f"rgba({'0,180,216' if col_n==1 else '245,158,11'},0.06)")])
                ),row=1,col=col_n)
            fig_g.update_layout(T(300))
            st.plotly_chart(fig_g, use_container_width=True)

# ══════════════════════════════════
# TAB 2 — Q1 2026 TEST
# ══════════════════════════════════
with tab2:
    st.markdown('<div class="sec">Out-of-sample Q1 2026 results</div>', unsafe_allow_html=True)
    if test_df is not None and len(test_df)>0:
        acc = test_df["correct"].mean()*100
        cn = int(test_df["correct"].sum())
        tn = len(test_df)
        m1,m2,m3,m4 = st.columns(4)
        for col,(val,lbl,color) in zip([m1,m2,m3,m4],[
            (f"{acc:.0f}%","Test accuracy","#00ff88"),
            (f"{cn}/{tn}","Correct predictions","#00b4d8"),
            ("60.0%","Train accuracy","#f59e0b"),
            (f"{acc-60:+.0f}%","Generalisation delta","#00ff88" if acc>=60 else "#ff4444"),
        ]):
            with col:
                st.markdown(f'<div class="stat-card"><div class="stat-lbl">{lbl}</div><div class="stat-val" style="color:{color}">{val}</div></div>', unsafe_allow_html=True)

        st.markdown('<div class="sec">Actual returns vs predictions</div>', unsafe_allow_html=True)
        fig_t = go.Figure()
        for _,r in test_df.iterrows():
            c = "#00ff88" if r["correct"]==1 else "#ff4444"
            fig_t.add_trace(go.Bar(x=[r["ticker"]], y=[r["post_return_5d"]*100],
                marker=dict(color=c, line=dict(color=c,width=0)),
                text=f"{'✓' if r['correct']==1 else '✗'} {r['confidence']:.0f}%",
                textposition="outside", textfont=dict(family="Syne",color="#c9d1d9",size=12),
                name=r["ticker"], showlegend=False))
        fig_t.add_hline(y=0, line_color="#8892a0", line_width=1)
        fig_t.update_layout(T(340), barmode="group", yaxis_title="Actual 5-day return (%)")
        fig_t.update_xaxes(gridcolor="#1a1f2e", linecolor="#1a1f2e", tickfont=dict(color="#8892a0",size=12,family="Syne"))
        fig_t.update_yaxes(gridcolor="#1a1f2e", linecolor="#1a1f2e", tickfont=dict(color="#8892a0"))
        st.plotly_chart(fig_t, use_container_width=True)

        # Prediction detail cards
        st.markdown('<div class="sec">Prediction detail</div>', unsafe_allow_html=True)
        for _,r in test_df.iterrows():
            ad = "↑ UP" if r["label"]==1 else "↓ DOWN"
            pd2 = "↑ UP" if r["predicted"]==1 else "↓ DOWN"
            ac = "#00ff88" if r["label"]==1 else "#ff4444"
            pc = "#00ff88" if r["predicted"]==1 else "#ff4444"
            ret = r["post_return_5d"]*100
            badge = f'<span class="ok-tag">CORRECT ✓</span>' if r["correct"]==1 else f'<span class="no-tag">WRONG ✗</span>'
            st.markdown(f"""<div class="test-row">
                <span style="font-family:'Syne',sans-serif;font-size:1rem;font-weight:800;color:#fff;min-width:60px">{r['ticker']}</span>
                <span style="color:#8892a0;font-size:0.78rem;min-width:100px">{r['earnings_date']}</span>
                <span style="color:{ac};font-size:0.82rem">Actual: {ad}</span>
                <span style="color:{pc};font-size:0.82rem">Pred: {pd2}</span>
                <span style="font-family:'Syne',sans-serif;color:{'#00ff88' if ret>0 else '#ff4444'};font-weight:700">{ret:+.1f}%</span>
                {badge}
                <span style="color:#8892a0;font-size:0.75rem">{r['confidence']:.0f}% conf</span>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div style="background:#0d1117;border:1px solid #1a1f2e;border-radius:16px;padding:40px;text-align:center;color:#8892a0">No test data yet — run Q1 2026 test cell in Colab first</div>', unsafe_allow_html=True)

# ══════════════════════════════════
# TAB 3 — SENTIMENT HISTORY
# ══════════════════════════════════
with tab3:
    st.markdown('<div class="sec">Sentiment trend over time</div>', unsafe_allow_html=True)
    sel = st.multiselect("Companies", sorted(df["ticker"].unique()), default=["NVDA","AMD","INTC"])
    if sel:
        fig_s = go.Figure()
        for i,t in enumerate(sel):
            tdf = df[df["ticker"]==t].sort_values("earnings_date")
            c = COLORS[i%len(COLORS)]
            fig_s.add_trace(go.Scatter(x=tdf["earnings_date"], y=tdf["sentiment_score"],
                name=t, line=dict(color=c,width=2.5), mode="lines+markers",
                marker=dict(size=8,color=c,line=dict(color="#070711",width=1)),
                hovertemplate=f"<b>{t}</b><br>%{{x}}<br>Sentiment: %{{y:.3f}}<extra></extra>"))
            for _,r in tdf.iterrows():
                fig_s.add_vline(x=r["earnings_date"], line_width=1, line_dash="dot",
                    line_color="#00ff88" if r["label"]==1 else "#ff4444", opacity=0.18)
        fig_s.update_layout(T(360), hovermode="x unified",
            legend=dict(bgcolor="#0d1117",bordercolor="#1a1f2e",borderwidth=1,font=dict(color="#8892a0")),
            yaxis_title="Sentiment score")
        fig_s.update_xaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"))
        fig_s.update_yaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"))
        st.plotly_chart(fig_s, use_container_width=True)
        st.caption("Dotted lines: green = stock went UP · red = stock went DOWN after earnings")

        st.markdown('<div class="sec">Sentiment vs post-earnings return</div>', unsafe_allow_html=True)
        fig_sc = go.Figure()
        for i,t in enumerate(sel):
            tdf = df[df["ticker"]==t]
            c = COLORS[i%len(COLORS)]
            fig_sc.add_trace(go.Scatter(x=tdf["sentiment_score"], y=tdf["post_return_5d"]*100,
                mode="markers", name=t, marker=dict(color=c,size=10,opacity=0.85,line=dict(color="#070711",width=1)),
                hovertemplate=f"<b>{t}</b><br>Sentiment: %{{x:.3f}}<br>Return: %{{y:.1f}}%<extra></extra>"))
        fig_sc.add_hline(y=0, line_color="#8892a0", line_width=1, line_dash="dot")
        fig_sc.add_vline(x=0, line_color="#8892a0", line_width=1, line_dash="dot")
        fig_sc.update_layout(T(320), xaxis_title="Pre-earnings sentiment score", yaxis_title="5-day post-earnings return (%)",
            legend=dict(bgcolor="#0d1117",bordercolor="#1a1f2e",borderwidth=1,font=dict(color="#8892a0")))
        fig_sc.update_xaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"))
        fig_sc.update_yaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"))
        st.plotly_chart(fig_sc, use_container_width=True)

# ══════════════════════════════════
# TAB 4 — SPILLOVER NETWORK
# ══════════════════════════════════
with tab4:
    st.markdown('<div class="sec">NVIDIA hype spillover effect</div>', unsafe_allow_html=True)
    nvda_s = df[df["ticker"]=="NVDA"][["earnings_date","sentiment_score"]].rename(columns={"sentiment_score":"nvda_s"})
    sprows = []
    for t in df["ticker"].unique():
        if t=="NVDA": continue
        m = pd.merge(df[df["ticker"]==t][["earnings_date","post_return_5d"]], nvda_s, on="earnings_date", how="inner")
        if len(m)>3:
            sprows.append({"ticker":t,"corr":round(m["nvda_s"].corr(m["post_return_5d"]),3)})
    if sprows:
        spdf = pd.DataFrame(sprows).sort_values("corr",ascending=True)
        fig_sp = go.Figure(go.Bar(y=spdf["ticker"], x=spdf["corr"], orientation="h",
            marker=dict(color=spdf["corr"].apply(lambda v: "#00ff88" if v>0 else "#ff4444"),
                        opacity=0.85, line=dict(width=0)),
            text=[f"{v:+.3f}" for v in spdf["corr"]],
            textposition="outside", textfont=dict(family="Syne",color="#c9d1d9",size=12)))
        fig_sp.add_vline(x=0, line_color="#8892a0", line_width=1)
        fig_sp.update_layout(T(360), xaxis_title="Pearson correlation with NVDA sentiment",
            title=dict(text="When NVIDIA hype rises → which stocks follow?",font=dict(color="#c9d1d9",family="Syne",size=13)))
        fig_sp.update_xaxes(range=[-0.9,0.9],gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"))
        fig_sp.update_yaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#c9d1d9",family="Syne",size=12))
        st.plotly_chart(fig_sp, use_container_width=True)

    st.markdown('<div class="sec">Cross-company spillover heatmap</div>', unsafe_allow_html=True)
    tlist = sorted(df["ticker"].unique())
    cm = pd.DataFrame(index=tlist, columns=tlist, dtype=float)
    for t1 in tlist:
        for t2 in tlist:
            d1 = df[df["ticker"]==t1][["earnings_date","sentiment_score"]].rename(columns={"sentiment_score":"s1"})
            d2 = df[df["ticker"]==t2][["earnings_date","post_return_5d"]]
            m2 = pd.merge(d1,d2,on="earnings_date",how="inner")
            cm.loc[t1,t2] = m2["s1"].corr(m2["post_return_5d"]) if len(m2)>3 else 0.0
    fig_h = go.Figure(go.Heatmap(z=cm.values.astype(float), x=tlist, y=tlist,
        colorscale=[[0,"#ff4444"],[0.5,"#1a1f2e"],[1,"#00ff88"]], zmid=0,
        text=cm.values.astype(float).round(2), texttemplate="%{text}",
        textfont=dict(size=10,family="Syne",color="#c9d1d9")))
    fig_h.update_layout(T(420), xaxis_title="Target company", yaxis_title="Sentiment source")
    fig_h.update_xaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"))
    fig_h.update_yaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"))
    st.plotly_chart(fig_h, use_container_width=True)
    st.caption("Green = positive spillover · Red = negative · Row = sentiment source · Col = return target")

# ══════════════════════════════════
# TAB 5 — MODEL COMPARISON
# ══════════════════════════════════
with tab5:
    st.markdown('<div class="sec">Model performance comparison</div>', unsafe_allow_html=True)
    mdata = [("Baseline\n(no sentiment)",46.8,False),("Logistic\nRegression",52.9,True),
             ("Gradient\nBoosting",57.0,True),("SVM",57.3,True),("XGBoost",48.2,True),("Random Forest\n★ Final",60.0,True)]

    fig_m = go.Figure()
    for name,acc,has_s in mdata:
        color = "#00ff88" if acc==60.0 else ("#00b4d8" if has_s else "#2a2a3d")
        fig_m.add_trace(go.Bar(x=[name], y=[acc], name=name, showlegend=False,
            marker=dict(color=color, opacity=0.9, line=dict(width=0)),
            text=f"{acc:.1f}%", textposition="outside",
            textfont=dict(family="Syne", color="#c9d1d9", size=13)))
    fig_m.add_hline(y=50, line_dash="dot", line_color="#8892a0", line_width=1,
        annotation_text="50% = coin flip", annotation_font=dict(color="#8892a0",size=10),
        annotation_position="top right")
    fig_m.update_layout(T(380), barmode="group", yaxis_title="Cross-validated accuracy (%)")
    fig_m.update_xaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0",size=10))
    fig_m.update_yaxes(range=[30,70],gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"))
    st.plotly_chart(fig_m, use_container_width=True)

    k1,k2,k3 = st.columns(3)
    for col,(val,lbl,desc,color) in zip([k1,k2,k3],[
        ("+13.2%","Accuracy lift from AI sentiment","Baseline 46.8% → Random Forest 60.0%","#00ff88"),
        ("60.0%","Best model: Random Forest","Beat XGBoost, SVM, Gradient Boosting","#00b4d8"),
        ("40%","Sentiment feature importance","Sentiment + spillover drive 40% of decisions","#f59e0b"),
    ]):
        with col:
            st.markdown(f"""<div class="score-card">
                <div style="font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;color:{color}">{val}</div>
                <div style="font-family:'Syne',sans-serif;font-size:0.82rem;font-weight:700;color:#fff;margin-top:4px">{lbl}</div>
                <div style="font-size:0.75rem;color:#8892a0;margin-top:6px">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec">Feature importance · Random Forest</div>', unsafe_allow_html=True)
    fi = pd.DataFrame({"f":["Sentiment score","Spillover sentiment","VIX at earnings","Pre-momentum 5d","Pre-momentum 3d","SPY return","Num articles"],
                        "v":[0.22,0.18,0.17,0.16,0.13,0.09,0.05]}).sort_values("v")
    fig_fi = go.Figure(go.Bar(x=fi["v"], y=fi["f"], orientation="h",
        marker=dict(color=["#00ff88" if any(k in f for k in ["entiment","pillover"]) else "#00b4d8" for f in fi["f"]], opacity=0.85, line=dict(width=0)),
        text=[f"{v:.0%}" for v in fi["v"]], textposition="outside",
        textfont=dict(family="Syne",color="#c9d1d9",size=12)))
    fig_fi.update_layout(T(280))
    fig_fi.update_xaxes(range=[0,0.3],gridcolor="#1a1f2e",linecolor="#1a1f2e",title="Importance",tickfont=dict(color="#8892a0"))
    fig_fi.update_yaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#c9d1d9",family="Syne",size=11))
    st.plotly_chart(fig_fi, use_container_width=True)

# ══════════════════════════════════
# TAB 6 — STOCK PRICES
# ══════════════════════════════════
with tab6:
    st.markdown('<div class="sec">Live stock price chart</div>', unsafe_allow_html=True)
    sc1,sc2,sc3 = st.columns([2,1,1])
    with sc1:
        sel_stocks = st.multiselect("Select companies", sorted(COMPANIES.keys()), default=["NVDA","AMD"])
    with sc2:
        period = st.selectbox("Time period", ["3mo","6mo","1y","2y"], index=2)
    with sc3:
        chart_type = st.selectbox("Chart type", ["Line","Candlestick","Area"])

    if sel_stocks:
        period_map = {"3mo":"2025-01-01","6mo":"2025-10-01","1y":"2025-04-01","2y":"2024-04-01"}
        start = period_map[period]

        try:
            if chart_type == "Candlestick" and len(sel_stocks)==1:
                raw = yf.download(sel_stocks[0], start=start, end="2026-04-04", auto_adjust=True, progress=False)
                if raw is None or raw.empty:
                    st.error("Could not load candlestick data.")
                    st.stop()
                fig_p = go.Figure(go.Candlestick(
                    x=raw.index, open=raw["Open"], high=raw["High"],
                    low=raw["Low"], close=raw["Close"],
                    increasing_line_color="#00ff88", decreasing_line_color="#ff4444",
                    increasing_fillcolor="rgba(0,255,136,0.3)", decreasing_fillcolor="rgba(255,68,68,0.3)"
                ))
            else:
                prices = get_prices(sel_stocks, start, "2026-04-04")
                if len(sel_stocks)==1 and isinstance(prices, pd.Series):
                    prices = prices.to_frame(name=sel_stocks[0])
                fig_p = go.Figure()
                for i,t in enumerate(sel_stocks):
                    if t not in prices.columns: continue
                    c = COLORS[i%len(COLORS)]
                    y_vals = prices[t].dropna()
                    if chart_type == "Area":
                        fig_p.add_trace(go.Scatter(x=y_vals.index, y=y_vals, name=t,
                            fill='tozeroy', fillcolor=f"rgba({'0,255,136' if i==0 else '0,180,216'},0.05)",
                            line=dict(color=c,width=2), mode="lines"))
                    else:
                        fig_p.add_trace(go.Scatter(x=y_vals.index, y=y_vals, name=t,
                            line=dict(color=c,width=2.5), mode="lines"))

                # Mark earnings dates on price chart
                for t in sel_stocks:
                    tdf = df[df["ticker"]==t]
                    for _,r in tdf.iterrows():
                        fig_p.add_vline(x=r["earnings_date"], line_width=1, line_dash="dot",
                            line_color="#00ff88" if r["label"]==1 else "#ff4444", opacity=0.25)

            fig_p.update_layout(T(460), hovermode="x unified",
                legend=dict(bgcolor="#0d1117",bordercolor="#1a1f2e",borderwidth=1,font=dict(color="#8892a0")),
                yaxis_title="Price (USD)")
            fig_p.update_xaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"),rangeslider_visible=False)
            fig_p.update_yaxes(gridcolor="#1a1f2e",linecolor="#1a1f2e",tickfont=dict(color="#8892a0"))
            st.plotly_chart(fig_p, use_container_width=True)
            st.caption("Dotted lines mark earnings dates · green = stock went UP · red = stock went DOWN after earnings")

            # Price stats
            st.markdown('<div class="sec">Price statistics</div>', unsafe_allow_html=True)
            prices2 = get_prices(sel_stocks, start, "2026-04-04")
            if len(sel_stocks)==1 and isinstance(prices2, pd.Series): prices2 = prices2.to_frame(name=sel_stocks[0])
            stat_cols = st.columns(len(sel_stocks))
            for i,t in enumerate(sel_stocks):
                if t not in prices2.columns: continue
                p = prices2[t].dropna()
                ret_total = (p.iloc[-1]-p.iloc[0])/p.iloc[0]*100
                high = p.max()
                low = p.min()
                current = p.iloc[-1]
                with stat_cols[i]:
                    c = COLORS[i%len(COLORS)]
                    rc_ = "up" if ret_total>0 else "down"
                    st.markdown(f"""<div class="score-card" style="border-color:{c}30">
                        <div class="card-ticker" style="color:{c}">{t}</div>
                        <div class="card-company">{COMPANIES.get(t,t)}</div>
                        <div style="margin-top:12px">
                        <div class="card-stat">Current price<br><span class="card-val" style="color:#fff">${current:.2f}</span></div>
                        <div class="card-stat" style="margin-top:6px">Period return<br><span class="card-val {rc_}">{ret_total:+.1f}%</span></div>
                        <div class="card-stat" style="margin-top:6px">52w High / Low<br><span class="card-val" style="color:#c9d1d9">${high:.0f} / ${low:.0f}</span></div>
                        </div>
                    </div>""", unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Could not load price data: {e}")

# Footer
st.markdown("""
<div style="text-align:center;color:#2a2a3d;font-family:'Syne',sans-serif;font-size:0.65rem;padding:20px 0;letter-spacing:2px;text-transform:uppercase">
SentimentSpill · FinHack 2026 · Case 4 · Alpha Vantage · Yahoo Finance · scikit-learn
</div>""", unsafe_allow_html=True)