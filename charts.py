"""What the pages' charts share: each comes with what it shows in words."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    import pandas as pd


def described(chart, summary: str, table: "pd.DataFrame") -> None:
    """A chart with what it shows in words, for those who cannot see it: its summary as
    the description a screen reader reads and as a caption, and its data as a table."""
    st.altair_chart(chart.properties(description=summary), width="stretch")
    st.caption(summary)
    with st.expander("Show the data", icon=":material/table:"):
        st.dataframe(table, hide_index=True, width="stretch")
