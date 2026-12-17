from pathlib import Path

import streamlit as st

from mongoquery.config import STYLES_PATH


def apply_custom_css(path: Path = STYLES_PATH) -> None:
    st.markdown(f"<style>{path.read_text()}</style>", unsafe_allow_html=True)
