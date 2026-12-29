import pandas as pd
import streamlit as st
from utils import render_hero

render_hero(
    "Field Reports // Session Summary",
    "Live breakdown of every leaf scanned in this session with CSV export.",
)

history = st.session_state.get("history", [])
if not history:
    st.info("No leaves scanned yet! Head to **Scanner** or **Camera Scan** to start building your report.")
    st.stop()

df = pd.DataFrame(history).drop(columns=["_id"], errors="ignore")
total = len(df)
healthy = int((df["Status"] == "Healthy").sum())
diseased = total - healthy
avg_conf = float(df["Confidence (%)"].mean())

html = (
    '<div class="nb-kpi-row">'
    f'<div class="nb-kpi"><div class="nb-kpi-label">Total Scanned</div><div class="nb-kpi-val">{total}</div></div>'
    f'<div class="nb-kpi lime"><div class="nb-kpi-label">Healthy Leaves</div><div class="nb-kpi-val">{healthy}</div></div>'
    f'<div class="nb-kpi orange"><div class="nb-kpi-label">Threats Flagged</div><div class="nb-kpi-val">{diseased}</div></div>'
    f'<div class="nb-kpi"><div class="nb-kpi-label">Mean Confidence</div><div class="nb-kpi-val">{avg_conf:.1f}%</div></div>'
    '</div>'
)
st.markdown(html, unsafe_allow_html=True)
st.markdown(
    '<div class="nb-panel"><div class="nb-panel-head"><span>SCAN LOG</span><span>LIVE SESSION</span></div></div>',
    unsafe_allow_html=True,
)
st.dataframe(df, use_container_width=True, hide_index=True)
c_dl, c_clr = st.columns([2, 1])
with c_dl:
    st.download_button(
        "Download Full Session CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="florascan_session_summary.csv",
        mime="text/csv",
        use_container_width=True,
    )
with c_clr:
    if st.button("Clear Session History", use_container_width=True):
        st.session_state.history = []
        st.rerun()
headers = "".join(f"<th>{col}</th>" for col in df.columns)
rows = ""
for _, row in df.iterrows():
    cells = ""
    for col in df.columns:
        val = row[col]
        if col == "Status":
            cls = "nb-badge-ok" if val == "Healthy" else "nb-badge-bad"
            cells += f'<td><span class="{cls}">{val}</span></td>'
        else:
            cells += f"<td>{val}</td>"
    rows += f"<tr>{cells}</tr>"

table_html = (
    '<div class="nb-panel">'
    '<div class="nb-panel-head"><span>SCAN LOG</span><span>LIVE SESSION</span></div>'
    f'<div class="nb-table-wrap"><table class="nb-table"><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table></div>'
    '</div>'
)
st.markdown(table_html, unsafe_allow_html=True)