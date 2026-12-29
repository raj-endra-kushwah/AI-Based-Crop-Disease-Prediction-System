import altair as alt
import pandas as pd
import streamlit as st
from utils import render_hero

render_hero(
    "📋 Session Summary & Scan History",
    "Track every leaf you've analyzed in this session, inspect trends, and export your results.",
)

history = st.session_state.history
if not history:
    st.info("No leaves scanned yet! Head to **Upload Image** or **Camera Scan** to start building your session summary.")
    st.stop()

df = pd.DataFrame(history).drop(columns=["_id"])
total = len(df)
healthy_count = int((df["Status"] == "Healthy").sum())
diseased_count = total - healthy_count
avg_conf = df["Confidence (%)"].mean()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Scans", total)
m2.metric("Healthy Leaves", healthy_count)
m3.metric("Diseased Leaves", diseased_count)
m4.metric("Avg Confidence", f"{avg_conf:.1f}%")

st.divider()
c1, c2 = st.columns(2, gap="large")
with c1:
    status_counts = df["Status"].value_counts().reset_index()
    status_counts.columns = ["Status", "Count"]
    pie = (
        alt.Chart(status_counts)
        .mark_arc(innerRadius=50)
        .encode(
            theta="Count:Q",
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=["Healthy", "Diseased"], range=["#16a34a", "#f97316"]),
            ),
            tooltip=["Status", "Count"],
        )
        .properties(height=280, title="Healthy vs. Diseased")
    )
    st.altair_chart(pie, use_container_width=True)

with c2:
    crop_counts = df["Crop"].value_counts().reset_index()
    crop_counts.columns = ["Crop", "Count"]
    bar = (
        alt.Chart(crop_counts)
        .mark_bar(cornerRadiusEnd=6, color="#059669")
        .encode(
            x=alt.X("Count:Q", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("Crop:N", sort="-x", title=None),
            tooltip=["Crop", "Count"],
        )
        .properties(height=280, title="Scans by Crop")
    )
    st.altair_chart(bar, use_container_width=True)

st.subheader("Full Scan Log")
st.dataframe(df, use_container_width=True, hide_index=True)

btn1, btn2 = st.columns([1, 4])
with btn1:
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download History (CSV)",
        data=csv,
        file_name="crop_disease_session_history.csv",
        mime="text/csv",
        use_container_width=True,
    )
with btn2:
    if st.button("🗑️ Clear Session History"):
        st.session_state.history = []
        st.rerun()