"""
Reusable Streamlit UI components shared across pages.
"""

from __future__ import annotations

import streamlit as st

from config.settings import COLORS


def render_page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    """Render a consistent page header with title and optional subtitle."""
    full_title = f"{icon} {title}" if icon else title
    st.markdown(f"## {full_title}")
    if subtitle:
        st.markdown(f"<p style='color:{COLORS['muted']};margin-top:-12px;'>{subtitle}</p>", unsafe_allow_html=True)
    st.divider()


def render_metric_row(metrics: list[dict]) -> None:
    """
    Render a row of st.metric cards.
    Each dict should have: label, value, delta (optional), help (optional).
    """
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        with col:
            col.metric(
                label=m.get("label", ""),
                value=m.get("value", ""),
                delta=m.get("delta"),
                help=m.get("help"),
            )


def render_info_card(title: str, content: str, icon: str = "ℹ️") -> None:
    """Render a styled info card using st.info."""
    st.info(f"**{icon} {title}**\n\n{content}")


def render_success_box(message: str) -> None:
    """Render a styled success message."""
    st.success(f"✅ {message}")


def render_warning_box(message: str) -> None:
    """Render a styled warning message."""
    st.warning(f"⚠️ {message}")


def render_error_box(message: str) -> None:
    """Render a styled error message."""
    st.error(f"❌ {message}")


def render_kpi_banner(items: list[dict]) -> None:
    """
    Render a row of KPI-style stat boxes.
    Each dict should have: label, value, color (optional, css color string).
    """
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        color = item.get("color", COLORS["primary"])
        col.markdown(
            f"""
            <div style="
                background: {COLORS['card_bg']};
                border-left: 4px solid {color};
                border-radius: 8px;
                padding: 16px 20px;
                margin-bottom: 4px;
            ">
                <div style="font-size:0.85rem;color:{COLORS['muted']};margin-bottom:4px;">
                    {item.get('label','')}
                </div>
                <div style="font-size:1.6rem;font-weight:700;color:{color};">
                    {item.get('value','')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_badge_row(badges: list[str]) -> None:
    """Render a horizontal row of pill badges."""
    html = " ".join(
        f"<span style='"
        f"background:{COLORS['card_bg']};border:1px solid {COLORS['primary']};"
        f"color:{COLORS['primary']};border-radius:20px;padding:4px 12px;"
        f"font-size:0.82rem;margin:3px;display:inline-block;'>{b}</span>"
        for b in badges
    )
    st.markdown(html, unsafe_allow_html=True)


def render_section_divider(label: str = "") -> None:
    """Thin divider with optional centred label."""
    if label:
        st.markdown(
            f"<div style='text-align:center;color:{COLORS['muted']};margin:12px 0;'>"
            f"━━━━━━  {label}  ━━━━━━</div>",
            unsafe_allow_html=True,
        )
    else:
        st.divider()
