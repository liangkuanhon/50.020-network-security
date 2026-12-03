"""Replay of the SWaT attack period with alerts. Reads saved scores only; no live model.
Run:  .venv/bin/streamlit run app.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st

OUT = Path(__file__).parent / "outputs"
st.set_page_config(page_title="SWaT alert replay", layout="wide")

@st.cache_data
def load():
    rep = pd.read_parquet(OUT / "replay_scores.parquet")
    thr = json.load(open(OUT / "replay_thresholds.json"))
    att = pd.read_csv(OUT / "attack_table.csv", parse_dates=["start", "end"])
    return rep, thr, att

rep, thr, att = load()
st.title("SWaT attack period: alert replay")
c1, c2, c3 = st.columns([2, 2, 3])
model = c1.selectbox("Model / training run", list(thr), index=list(thr).index("stable_DeepSAD_A") if "stable_DeepSAD_A" in thr else 0)
span_h = c2.select_slider("Visible span (hours)", [1, 2, 4, 8, 24], value=4)
t0, t1 = rep.timestamp.min().to_pydatetime(), rep.timestamp.max().to_pydatetime()
now = c3.slider("Replay time", min_value=t0, max_value=t1, value=t0 + pd.Timedelta(hours=1).to_pytimedelta(),
                step=pd.Timedelta(minutes=1).to_pytimedelta(), format="DD MMM HH:mm")

view = rep[(rep.timestamp > pd.Timestamp(now) - pd.Timedelta(hours=span_h)) & (rep.timestamp <= pd.Timestamp(now))]
alert = view[model] > thr[model]
live = att[(att.start <= pd.Timestamp(now)) & (att.end >= pd.Timestamp(now))]
m1, m2, m3 = st.columns(3)
m1.metric("Alert now", "ALERT" if len(view) and bool(alert.iloc[-1]) else "normal")
m2.metric("Attack in progress (ground truth)", f"#{int(live.attack.iloc[0])} {live.category.iloc[0]}" if len(live) else "none")
m3.metric("Share of visible windows in alert", f"{alert.mean():.1%}" if len(view) else "-")

chart = pd.DataFrame({"score": np.log10(np.maximum(view[model].values, 1e-9)), "threshold": np.log10(max(thr[model], 1e-9))}, index=view.timestamp)
st.caption("log10 anomaly score against the frozen threshold")
st.line_chart(chart)

seen = att[(att.end >= view.timestamp.min()) & (att.start <= pd.Timestamp(now))] if len(view) else att.iloc[:0]
rows = []
for r in seen.itertuples():
    w = view[(view.timestamp >= r.start) & (view.timestamp <= r.end)]
    hit = w[w[model] > thr[model]]
    rows.append(dict(attack=r.attack, category=r.category, split=r.split, targets=r.targets, start=r.start, end=r.end,
                     alerted=bool(len(hit)), seconds_to_alert=(hit.timestamp.iloc[0] - r.start).total_seconds() if len(hit) else None))
st.subheader("Attacks in view")
st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
