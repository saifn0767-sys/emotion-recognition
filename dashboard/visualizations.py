import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

EMOTIONS = ["anger", "contempt", "disgust", "fear", "happy", "sad", "surprise"]

# Same palette as the app's prediction card (formal glass design, no emoji).
EMOTION_COLORS = {
    "anger": "#ff7b6e",
    "contempt": "#c4b5fd",
    "disgust": "#4ade80",
    "fear": "#5b8cff",
    "happy": "#ffd166",
    "sad": "#7aa7ff",
    "surprise": "#ff9f6e",
}


def _html_bars(series, value_format="{:.0f}"):
    """Coloured horizontal bars matching the app design."""
    if series.empty:
        return
    peak = float(series.max()) or 1.0
    rows = "".join(
        '<div style="display:grid;grid-template-columns:88px 1fr 52px;'
        'align-items:center;gap:.6rem;margin:.42rem 0;font-size:.88rem;'
        'color:#ffffff">'
        f'<span style="text-transform:capitalize">{name}</span>'
        '<div style="background:rgba(255,255,255,.17);border-radius:999px;'
        'height:10px;overflow:hidden">'
        f'<div style="width:{float(value) / peak * 100:.1f}%;height:100%;'
        f'border-radius:999px;background:{EMOTION_COLORS.get(name, "#ffffff")}">'
        "</div></div>"
        f'<span style="text-align:right">{value_format.format(value)}</span></div>'
        for name, value in series.items()
    )
    st.markdown(
        '<div style="background:rgba(255,255,255,.09);'
        'border:1px solid rgba(255,255,255,.2);border-radius:16px;'
        f'padding:1rem 1.15rem">{rows}</div>',
        unsafe_allow_html=True,
    )


def show_dashboard(df):
    """Show the analytics dashboard for logged predictions.

    Keeps the same ``show_dashboard(df)`` entry point used by
    ``streamlit_app.py``. ``df`` is the frame returned by
    ``database.db.read_logs()``: id, captured_at, session_id,
    dominant_emotion, confidence, plus one column per emotion.
    """
    if df is None or df.empty:
        st.info("No predictions have been logged yet. Start the camera to collect data.")
        return

    required = {"dominant_emotion", "confidence", "captured_at"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Dashboard data is missing columns: {', '.join(sorted(missing))}")
        return

    df = df.copy()
    df["captured_at"] = pd.to_datetime(df["captured_at"], errors="coerce")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df = df.dropna(subset=["dominant_emotion"])
    if df.empty:
        st.info("No predictions have been logged yet.")
        return

    # ---------- Filters ----------
    with st.expander("Filters", expanded=True):  # styled by app CSS
        f1, f2, f3 = st.columns(3)

        emotions = sorted(df["dominant_emotion"].astype(str).unique().tolist())
        with f1:
            selected_emotions = st.multiselect(
                "Emotions", options=emotions, default=emotions,
                key="dashboard_emotions",
            )

        with f2:
            min_conf = st.slider(
                "Minimum confidence", 0.0, 1.0, 0.0, 0.05,
                key="dashboard_min_conf",
            )

        with f3:
            sessions = []
            if "session_id" in df.columns:
                sessions = sorted(df["session_id"].astype(str).unique().tolist())
            selected_sessions = st.multiselect(
                "Sessions", options=sessions, default=sessions,
                key="dashboard_sessions",
            ) if sessions else []

        valid_dates = df["captured_at"].dropna()
        if not valid_dates.empty:
            start_date, end_date = valid_dates.min().date(), valid_dates.max().date()
            date_range = st.date_input(
                "Date range", value=(start_date, end_date),
                min_value=start_date, max_value=end_date,
                key="dashboard_dates",
            )
        else:
            date_range = None

    filtered = df[df["dominant_emotion"].astype(str).isin(selected_emotions)]
    filtered = filtered[filtered["confidence"].fillna(0) >= min_conf]
    if selected_sessions:
        filtered = filtered[filtered["session_id"].astype(str).isin(selected_sessions)]
    if date_range and len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        filtered = filtered[
            (filtered["captured_at"] >= start)
            & (filtered["captured_at"] < end + pd.Timedelta(days=1))
        ]

    if filtered.empty:
        st.warning("No records match the selected filters.")
        return

    # ---------- Metrics ----------
    total = len(filtered)
    top = filtered["dominant_emotion"].mode()
    top_label = str(top.iat[0]).title() if not top.empty else "N/A"
    avg = float(filtered["confidence"].mean())
    median = float(filtered["confidence"].median())
    low_rate = float((filtered["confidence"] < 0.5).mean())
    n_sessions = int(filtered["session_id"].nunique()) if "session_id" in filtered.columns else 0

    a, b, c, d = st.columns(4)
    a.metric("Predictions logged", f"{total:,}")
    b.metric("Sessions", f"{n_sessions:,}" if n_sessions else "N/A")
    c.metric("Most frequent expression", top_label)
    d.metric("Mean predicted probability", f"{avg:.1%}")

    e, f, g, h = st.columns(4)
    e.metric("Median probability", f"{median:.1%}")
    f.metric("Low-confidence (<50%)", f"{low_rate:.1%}")
    first = filtered["captured_at"].min()
    last = filtered["captured_at"].max()
    g.metric("First record", first.strftime("%Y-%m-%d") if pd.notna(first) else "N/A")
    h.metric("Last record", last.strftime("%Y-%m-%d") if pd.notna(last) else "N/A")

    # ---------- Distribution ----------
    st.subheader("Expression distribution")
    _html_bars(filtered["dominant_emotion"].value_counts())

    # Mean probability per emotion, when the per-emotion columns exist.
    emotion_cols = [c for c in EMOTIONS if c in filtered.columns]
    if emotion_cols:
        st.subheader("Mean probability per expression")
        means = filtered[emotion_cols].mean().sort_values(ascending=False)
        _html_bars(means, value_format="{:.1%}")

    # ---------- Over time ----------
    timed = filtered.dropna(subset=["captured_at"]).sort_values("captured_at")
    if not timed.empty:
        st.subheader("Predictions over time (per expression, daily)")
        daily = (
            timed.assign(date=timed["captured_at"].dt.date)
            .groupby(["date", "dominant_emotion"])
            .size()
            .unstack(fill_value=0)
        )
        if len(daily) > 1:
            st.area_chart(daily, color=[EMOTION_COLORS.get(c, "#ffffff") for c in daily.columns])
        else:
            st.bar_chart(daily, color=[EMOTION_COLORS.get(c, "#ffffff") for c in daily.columns])

        st.subheader("Mean probability over time (daily)")
        daily_conf = timed.set_index("captured_at")["confidence"].resample("D").mean()
        if len(daily_conf.dropna()) > 1:
            st.line_chart(daily_conf, color="#7ef0d4")
        else:
            st.line_chart(timed.set_index("captured_at")["confidence"], color="#7ef0d4")

    # ---------- Histogram ----------
    st.subheader("Probability histogram")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.hist(
        filtered["confidence"].dropna(), bins=10,
        color="#8b7cf0", edgecolor="white", linewidth=0.7, alpha=0.92,
    )
    ax.axvline(avg, color="#7ef0d4", linestyle="--", linewidth=1.7,
               label=f"Mean {avg:.1%}")
    ax.set_xlabel("Predicted class probability", color="white")
    ax.set_ylabel("Frequency", color="white")
    ax.set_xlim(0, 1)
    ax.tick_params(colors="white")
    ax.grid(axis="y", color="white", alpha=0.18)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("white")
        spine.set_alpha(0.35)
    legend = ax.legend(frameon=False)
    for text in legend.get_texts():
        text.set_color("white")
    st.pyplot(fig)
    plt.close(fig)

    # ---------- Recent records + export ----------
    st.subheader("Recent records")
    recent = filtered.sort_values("captured_at", ascending=False).head(200)
    st.dataframe(
        recent,
        use_container_width=True,
        hide_index=True,
        column_config={
            "confidence": st.column_config.ProgressColumn(
                "Confidence", min_value=0.0, max_value=1.0, format="%.1%%"
            )
        }
        if "confidence" in recent.columns
        else None,
    )
    st.download_button(
        "Download filtered data (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="emotion_predictions.csv",
        mime="text/csv",
        key="dashboard_download_csv",
    )
