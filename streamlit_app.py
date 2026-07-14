"""Human-facing Streamlit client for the sentiment API."""
import os
from datetime import datetime

import httpx
import streamlit as st

st.set_page_config(page_title="Sentiment Studio", page_icon="💬", layout="centered")
st.markdown("<h1 style='text-align:center'>💬 Sentiment Studio</h1><p style='text-align:center'>DistilBERT-powered sentiment insights</p>", unsafe_allow_html=True)
if "history" not in st.session_state:
    st.session_state.history = []
text = st.text_area("What would you like to analyze?", height=150, placeholder="I really enjoyed this movie.")
if st.button("Analyze sentiment", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Enter some text first.")
    else:
        with st.spinner("Analyzing language patterns…"):
            try:
                response = httpx.post(f"{os.getenv('API_URL', 'http://localhost:8000')}/predict", json={"text": text}, timeout=30)
                response.raise_for_status()
                result = response.json()
                st.session_state.history.insert(0, {**result, "at": datetime.now().strftime("%H:%M")})
                st.success(f"{result['sentiment']} — {result['confidence']:.0%} confidence")
                st.progress(result["confidence"])
            except httpx.HTTPError as exc:
                st.error(f"The API is unavailable: {exc}")
if st.session_state.history:
    st.subheader("Prediction history")
    st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)
