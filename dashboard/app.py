"""Browse the test-drive results: one run at a time, all three methods.

    pip install -e ".[dashboard]"
    streamlit run dashboard/app.py

Everything comes from the committed ``results/`` folder, so neither KITTI nor PyTorch is needed.
"""

from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from navfusion.data.kitti_loader import TEST_DRIVES
from navfusion.visualization import style
from navfusion.visualization.plot_results import METHODS, PATTERN_TITLES, Run, load_run

RESULTS = Path(os.environ.get("NAVFUSION_RESULTS", Path(__file__).parents[1] / "results"))
LABELS = {key: label for key, label, _ in METHODS}
COLOURS = {label: colour for _, label, colour in METHODS}
DRIVE_LABELS = {TEST_DRIVES[0]: "0020 (residential)", TEST_DRIVES[1]: "0042 (highway)"}
MAP_PX = 400


@st.cache_data
def load_metrics(results: Path) -> pd.DataFrame:
    return pd.read_csv(results / "metrics.csv")


def long_table(run: Run, methods: list[str], columns: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per sample and method, as the charts need it; samples without estimate dropped."""
    frames = [
        pd.DataFrame({"t": run.t, "Method": LABELS[m], "Error": run.error(m),
                      "East": run.tracks[m][:, 0], "North": run.tracks[m][:, 1], **columns})
        for m in methods
    ]
    return pd.concat(frames).dropna(subset=["East"])


def colour_scale(methods: list[str]) -> alt.Color:
    names = [LABELS[m] for m in methods]
    return alt.Color("Method:N", title=None, legend=alt.Legend(orient="top"),
                     scale=alt.Scale(domain=names, range=[COLOURS[n] for n in names]))


def map_chart(run: Run, methods: list[str], a: int, b: int, whole_drive: bool) -> alt.LayerChart:
    """Bird's-eye view with equal scales on both axes."""
    shown = np.arange(len(run.t)) if whole_drive else np.arange(max(a - 50, 0),
                                                                min(b + 20, len(run.t)))
    points = np.vstack([run.truth[shown, :2], *(run.tracks[m][shown, :2] for m in methods)])
    low, high = np.nanmin(points, axis=0), np.nanmax(points, axis=0)
    centre, half = (low + high) / 2, 0.54 * max(high - low) + 2.0
    x = alt.X("East:Q", title="East [m]",
              scale=alt.Scale(domain=[centre[0] - half, centre[0] + half], nice=False))
    y = alt.Y("North:Q", title="North [m]",
              scale=alt.Scale(domain=[centre[1] - half, centre[1] + half], nice=False))
    truth = pd.DataFrame(run.truth[shown, :2], columns=["East", "North"]).assign(t=run.t[shown])
    tracks = long_table(run, methods, {}) if methods else None
    layers = [alt.Chart(truth).mark_line(color=style.TRUTH, opacity=0.2, strokeWidth=7, clip=True)
              .encode(x, y, order="t:Q")]
    if tracks is not None:
        inside = tracks["t"].between(run.t[shown[0]], run.t[shown[-1]])
        layers.append(
            alt.Chart(tracks[inside]).mark_line(strokeWidth=2, clip=True).encode(
                x, y, colour_scale(methods), order="t:Q",
                tooltip=["Method", alt.Tooltip("t:Q", title="Time [s]", format=".1f"),
                         alt.Tooltip("Error:Q", title="Error [m]", format=".2f")]))
    marks = pd.DataFrame({"East": run.truth[[a, b], 0], "North": run.truth[[a, b], 1],
                          "Event": ["GPS lost", "GPS returns"]})
    layers.append(alt.Chart(marks).mark_point(size=90, filled=True, color=style.INK, opacity=1)
                  .encode(x, y, tooltip=["Event"]))
    layers.append(alt.Chart(marks).mark_text(align="left", dx=9, dy=-9, color=style.INK)
                  .encode(x, y, text="Event"))
    # "pad" sizes the plotting area itself. The default would fit the axes and legend into the
    # same box, which shrinks height and width differently and distorts the map.
    return alt.layer(*layers).properties(width=MAP_PX, height=MAP_PX,
                                         autosize=alt.AutoSizeParams(type="pad"))


def error_chart(run: Run, methods: list[str]) -> alt.LayerChart:
    """Position error over time with every outage shaded, and a crosshair that reads all methods."""
    data = long_table(run, methods, {})
    x = alt.X("t:Q", title="Time [s]", scale=alt.Scale(domain=[0, float(run.t[-1])], nice=False))
    outages = pd.DataFrame(run.outages, columns=["start", "end"])
    shade = alt.Chart(outages).mark_rect(color=style.OUTAGE_SHADE, opacity=1).encode(
        alt.X("start:Q", title="Time [s]"), x2="end:Q")
    lines = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x, alt.Y("Error:Q", title="Position error [m]"), colour_scale(methods),
        detail="segment:N",
    ).transform_calculate(segment="datum.Method")
    names = [LABELS[m] for m in methods]
    nearest = alt.selection_point(nearest=True, on="pointermove", fields=["t"], empty=False)
    rule = (
        alt.Chart(data).transform_pivot("Method", value="Error", groupby=["t"])
        .mark_rule(color=style.INK_MUTED).encode(
            x, opacity=alt.condition(nearest, alt.value(0.6), alt.value(0)),
            tooltip=[alt.Tooltip("t:Q", title="Time [s]", format=".1f"),
                     *(alt.Tooltip(f"{n}:Q", title=f"{n} [m]", format=".2f") for n in names)])
        .add_params(nearest)
    )
    return alt.layer(shade, lines, rule).properties(height=MAP_PX + 60)


def main() -> None:
    st.set_page_config(page_title="NavFusion", layout="wide")
    st.title("NavFusion: what happens when GPS disappears")
    st.markdown("Position estimates for two KITTI drives through simulated GPS outages. The "
                "filters were never tuned on these drives. The sensor errors are simulated, and "
                "so are GPS velocity and wheel speed, which only the aided EKF uses.")
    metrics = load_metrics(RESULTS)

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 0.7, 2.2])
    drive = c1.selectbox("Drive", TEST_DRIVES, index=1, format_func=DRIVE_LABELS.get)
    pattern = c2.selectbox("GPS outages", list(PATTERN_TITLES), index=2,
                           format_func=PATTERN_TITLES.get)
    seeds = sorted(metrics.loc[metrics["drive"] == drive, "seed"].unique())
    seed = c3.selectbox("Noise seed", seeds)
    methods = c4.pills("Methods", list(LABELS), selection_mode="multi", default=list(LABELS),
                       format_func=LABELS.get)
    methods = [m for m in LABELS if m in methods]  # fixed order, whatever the click order
    if not methods:
        st.info("Pick at least one method.")
        st.stop()

    run = load_run(RESULTS, drive, pattern, int(seed))
    ranges = run.ranges()
    selected = metrics.query("drive == @drive and pattern == @pattern and seed == @seed")
    selected = selected.set_index("method")

    plural = "" if len(ranges) == 1 else f", mean of {len(ranges)} outages"
    st.subheader(f"Position error when GPS returns{plural}")
    for column, m in zip(st.columns(len(LABELS)), methods, strict=False):
        column.metric(LABELS[m], f"{selected.loc[m, 'outage_end_error']:.1f} m")

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader("Map")
        whole = st.toggle("Whole drive", value=False)
        i = 0
        if len(ranges) > 1 and not whole:
            i = st.selectbox("Outage", range(len(ranges)), format_func=lambda k: (
                f"{run.outages[k, 0]:.0f}-{run.outages[k, 1]:.0f} s"))
        st.altair_chart(map_chart(run, methods, *ranges[i], whole), width="content")
        st.caption("Wide grey line: ground truth.")
    with right:
        st.subheader("Error over time")
        st.altair_chart(error_chart(run, methods), width="stretch")
        st.caption("Shaded: no GPS. Dead reckoning restarts from the EKF's estimate at each "
                   "outage.")

    st.subheader("All seeds for this drive and outage type")
    columns = {"outage_end_error": "Error at GPS return [m]",
               "outage_ate": "RMS error in outage [m]", "outage_max": "Worst error [m]",
               "outage_yaw_deg": "Heading error [deg]", "outage_nees": "NEES (ideal 2)"}
    group = metrics.query("drive == @drive and pattern == @pattern").groupby("method")
    table = group[list(columns)].mean().loc[methods]
    table = table.rename(index=LABELS, columns=columns).rename_axis("Method")
    st.table(table.style.format("{:.2f}", na_rep="n/a"))
    st.caption("Mean over noise seeds. NEES compares the actual error with the filter's own "
               "uncertainty. Above 2, the filter is overconfident, which the aided EKF often is.")


if __name__ == "__main__":
    main()
