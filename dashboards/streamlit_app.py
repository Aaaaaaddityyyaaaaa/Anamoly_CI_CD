import streamlit as st
import os
import pandas as pd
from pymongo import MongoClient 

MONGO_URI= os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB", "anomalydb")
MONGO_COL = os.getenv("MONGO_COL", "anomaly")


st.set_page_config(page_title="NYC_taxi_Anamoly",layout='wide')

@st.cache_resource
def _mongo() :
      return MongoClient(MONGO_URI)
def _fetch(limit: int = 2000, stream_id: str | None = None):
    col = _mongo()[MONGO_DB][MONGO_COL]
    q = {"kind": "stream"}
    if stream_id:
        q["stream_id"] = stream_id
    docs = list(col.find(q).sort("ts", -1).limit(limit))
    docs.reverse()
    if not docs:
        return pd.DataFrame()
    df = pd.DataFrame(docs)
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    return df


st.title("NYC Taxi/ Anamoly Dashboard")

sidebar = st.sidebar
sidebar.subheader("Connection")
sidebar.text_input("Mongo URI", MONGO_URI, disabled=True)
limit = sidebar.slider("History points", 200, 5000, 2000, step=100)
stream_id = sidebar.text_input("Stream ID", "default")
refresh = sidebar.button("Refresh")

df = _fetch(limit=limit, stream_id=stream_id)

if df.empty:
    st.info(
        "No streaming points found in Mongo yet. "
        "Call POST /predict_point a few times to start populating the dashboard."
    )
    st.stop()


anoms = int((df["flag"] == 1).sum())
st.metric("Anomaly count (in view)", anoms)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Value (with anomaly markers)")
    st.line_chart(df.set_index("dt")["value"])
    if anoms > 0:
        st.caption("Anomalies: red dots")
        st.scatter_chart(df[df["flag"] == 1].set_index("dt")["value"])

with col2:
    st.subheader("Reconstruction error")
    st.line_chart(df.set_index("dt")["error"])
    st.caption("Tip: if you never see anomalies, lower the threshold percentile in train/config.yaml.")

st.subheader("Latest records")
st.dataframe(df[["dt", "stream_id", "value", "error", "flag", "label", "window"]].tail(50), use_container_width=True)
