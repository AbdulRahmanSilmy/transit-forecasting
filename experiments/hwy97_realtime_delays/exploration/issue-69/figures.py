"""Draw one issue #69 figure from the cached tables and log it to the exploration run.

``python figures.py --cache <folder> --session <folder> --figure <name>``. The
first call also needs ``--tracking-dir`` to start the MLflow exploration run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from forecasting.exploration_tracking import STATE_FILE, ExplorationSession

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e8e8e8"
WINDOW = "Route 97 direction 0, 39 service days, 2026-09-28 to 2026-11-08, holidays and Nov 1 excluded"
BAND = "Shading / bars: 95% interval from resampling service days."


def style(fig: go.Figure, title: str, subtitle: str) -> go.Figure:
    """Apply the shared look: finding as title, sample as subtitle, quiet grid."""
    fig.update_layout(
        title={
            "text": f"<b>{title}</b><br><span style='font-size:13px;color:{MUTED}'>{subtitle}</span>",
            "x": 0.01,
            "y": 0.96,
            "yanchor": "top",
        },
        font={"family": "Arial", "size": 14, "color": INK},
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={"l": 75, "r": 40, "t": 135, "b": 65},
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0},
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="#bbbbbb",
        ticks="outside",
        tickcolor="#bbbbbb",
    )
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#999999")
    return fig


def line(
    fig: go.Figure,
    x,
    table: pd.DataFrame,
    y: str,
    lo: str | None,
    hi: str | None,
    name: str,
    color: str,
    **kw,
) -> None:
    """Add a line with an optional interval band."""
    where = {k: kw.pop(k) for k in ("row", "col") if k in kw}
    if lo:
        rgba = f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:], 16)},0.16)"
        fig.add_scatter(
            x=[*x, *x[::-1]],
            y=[*table[hi], *table[lo][::-1]],
            mode="lines",
            fill="toself",
            fillcolor=rgba,
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
            **where,
        )
    fig.add_scatter(
        x=x,
        y=table[y],
        name=name,
        mode="lines+markers",
        marker={"size": 8},
        line={"color": color, "width": 2, "dash": kw.pop("dash", "solid")},
        **kw,
        **where,
    )


def correlation_by_gap(read) -> tuple[go.Figure, str]:
    """Correlation of two buses' errors on a segment against the time between them."""
    t = read("gap_all")
    fig = go.Figure()
    x = t["mid"].tolist()
    line(fig, x, t, "r", "lo", "hi", "Same day", BLUE)
    line(
        fig,
        x,
        t,
        "demeaned_same",
        "demeaned_lo",
        "demeaned_hi",
        "Same day, that day's average removed",
        ORANGE,
    )
    line(
        fig,
        x,
        t,
        "cross",
        "cross_lo",
        "cross_hi",
        "Control: another day, same clock gap",
        AQUA,
    )
    fig.add_scatter(
        x=x,
        y=t["rank_same"],
        name="Same day, rank correlation",
        mode="lines",
        line={"color": BLUE, "width": 1.5, "dash": "dot"},
    )
    for row in t.iloc[[0, 2, 4, 7, 10, 14]].itertuples():
        fig.add_annotation(
            x=row.mid,
            y=-0.085,
            text=f"{row.pairs:,}",
            showarrow=False,
            font={"size": 11, "color": MUTED},
        )
    fig.add_annotation(
        x=0,
        y=-0.085,
        xanchor="right",
        text="pairs ",
        showarrow=False,
        font={"size": 11, "color": MUTED},
    )
    fig.update_xaxes(
        title="Minutes from the earlier bus finishing the segment to the later bus entering it",
        dtick=15,
        range=[-8, 170],
    )
    fig.update_yaxes(
        title="Correlation of traversal errors", range=[-0.12, 0.7], dtick=0.1
    )
    return (
        style(
            fig,
            "One bus's slowdown says little about the next unless it is under 10 minutes ahead",
            f"Error = log(actual / recurring forecast), standardised by segment; {t['pairs'].sum():,} same-day pairs, all 13 segments.<br>{WINDOW}. {BAND}",
        ),
        "How alike are two buses' traversal errors on the same segment, by the time between them?",
    )


def correlation_by_segment(read) -> tuple[go.Figure, str]:
    """The link to stop 6 against the other twelve segments."""
    long, other = read("gap_long_link"), read("gap_other_links")
    fig = go.Figure()
    x = long["mid"].tolist()
    line(fig, x, long, "r", "lo", "hi", "Link to stop 6 (longest, about 7 min)", BLUE)
    line(fig, x, other, "r", "lo", "hi", "The other 12 segments", ORANGE)
    for t, color, name in (
        (long, BLUE, "Link to stop 6, control day"),
        (other, ORANGE, "Other 12, control day"),
    ):
        fig.add_scatter(
            x=x,
            y=t["cross"],
            name=name,
            mode="lines",
            line={"color": color, "width": 1.5, "dash": "dot"},
        )
    fig.update_xaxes(
        title="Minutes from the earlier bus finishing the segment to the later bus entering it",
        dtick=15,
        range=[-3, 170],
    )
    fig.update_yaxes(
        title="Correlation of traversal errors", range=[-0.15, 0.85], dtick=0.1
    )
    return (
        style(
            fig,
            "The link to stop 6 remembers a slowdown for over an hour; the other segments barely do",
            f"{long['pairs'].sum():,} pairs on the link to stop 6, {other['pairs'].sum():,} on the others. Dotted: same clock gap, another day.<br>{WINDOW}. {BAND}",
        ),
        "Is the short memory the same on every segment?",
    )


def middle(labels: pd.Series) -> list[float]:
    """Midpoints of '10-15'-style labels."""
    return [np.mean([float(v) for v in str(label).split("-")]) for label in labels]


def own_delay_error(read) -> tuple[go.Figure, str]:
    """Average error of the recurring forecast alone and with the bus's delay error carried."""
    t = read("own")
    fig = go.Figure()
    x = middle(t["ahead"])
    line(fig, x, t, "rec", None, None, "Recurring forecast alone", BLUE)
    line(
        fig,
        x,
        t,
        "shifted",
        None,
        None,
        "Recurring, its steady earliness removed",
        BLUE,
        dash="dot",
    )
    line(
        fig, x, t, "carry", None, None, "Recurring + the bus's delay error now", ORANGE
    )
    for i in (0, 1, 3, 5, 7, 10):
        fig.add_annotation(
            x=x[i],
            y=t["carry"][i],
            text=f"-{100 * t['cut'][i]:.0f}%",
            showarrow=False,
            yshift=-18,
            font={"size": 12, "color": MUTED},
        )
    fig.update_xaxes(
        title="Minutes ahead (recurring forecast's remaining time to the stop)",
        dtick=5,
        range=[0, 58],
    )
    fig.update_yaxes(title="Average absolute error (s)", range=[0, 240])
    return (
        style(
            fig,
            "A bus's own delay halves the error 5-10 min ahead; past 40 min it mostly fixes a steady bias",
            f"Descriptive, not a scored forecast. {t['n'].sum():,} (stop, earlier moment) rows after departure; labels: change from recurring alone.<br>{WINDOW}.",
        ),
        "How long does the bus's own delay error, carried forward, beat the recurring forecast alone?",
    )


def own_delay_parts(read) -> tuple[go.Figure, str]:
    """Seconds of error removed by the late departure and by what happened since."""
    t = read("own")
    fig = go.Figure()
    fig.add_bar(
        x=t["ahead"],
        y=t["rec"] - t["departure_only"],
        name="Knowing how late it left",
        marker={"color": BLUE, "line": {"color": "white", "width": 2}},
    )
    fig.add_bar(
        x=t["ahead"],
        y=t["departure_only"] - t["carry"],
        name="Extra from what happened since leaving",
        marker={"color": ORANGE, "line": {"color": "white", "width": 2}},
    )
    for row in t.itertuples():
        fig.add_annotation(
            x=row.ahead,
            y=row.rec - row.carry,
            yshift=11,
            text=f"{row.rec - row.carry:.0f} s",
            showarrow=False,
            font={"size": 12, "color": MUTED},
        )
    fig.update_layout(barmode="relative", bargap=0.35)
    fig.update_xaxes(title="Minutes ahead", type="category")
    fig.update_yaxes(title="Average error removed (s)", range=[0, 100])
    return (
        style(
            fig,
            "Up close the gain comes from the trip so far; beyond 30 min it is the late departure",
            f"Late-departure part: the recurring chain restarted from the actual departure (it includes timepoint holding). Beyond 40 min nearly every moment is the departure itself.<br>{WINDOW}.",
        ),
        "Does the gain come from leaving late or from delay picked up on the way?",
    )


def holding(read) -> tuple[go.Figure, str]:
    """How much of an extra minute early or late is still there at the next stop."""
    t = read("hold")
    fig = go.Figure()
    for state, color, name in (
        ("late", BLUE, "Arrived over 2 min late"),
        ("early", ORANGE, "Arrived over 30 s early"),
    ):
        g = t.loc[t["state"].eq(state)]
        fig.add_scatter(
            x=g["stop"] + (0.12 if state == "early" else -0.12),
            y=g["kept"],
            name=name,
            mode="markers",
            marker={"size": 11, "color": color},
            error_y={
                "type": "data",
                "symmetric": False,
                "array": g["hi"] - g["kept"],
                "arrayminus": g["kept"] - g["lo"],
                "width": 0,
                "thickness": 2,
            },
        )
    fig.add_hline(
        y=1,
        line={"color": "#999999", "width": 1},
        annotation_text="all of it is kept",
        annotation_position="top left",
        annotation_font_color=MUTED,
    )
    fig.update_xaxes(
        title="Stop the bus arrived at (3, 6, 10 and 12 are timepoints)",
        dtick=1,
        range=[1.5, 13.5],
    )
    fig.update_yaxes(
        title="Share of an extra minute kept at the next stop", range=[-0.7, 1.6]
    )
    return (
        style(
            fig,
            "Lateness carries on in full; early running is wiped out at stops 3, 6 and 10",
            f"Slope of the next stop's delay on this stop's delay, within early or late arrivals; groups under 100 visits left out.<br>{WINDOW}. {BAND}",
        ),
        "Does holding at timepoints wipe out the bus's own delay signal?",
    )


def large_slowdowns(read) -> tuple[go.Figure, str]:
    """Extra lateness left when earlier buses have just lost 4 min or more ahead."""
    after, before = read("flag_after").iloc[2:], read("flag_before").iloc[1:]
    fig = make_subplots(
        1,
        2,
        shared_yaxes=True,
        column_widths=[0.42, 0.58],
        horizontal_spacing=0.03,
        subplot_titles=(
            "After departure (beyond the bus's own delay)",
            "Before departure",
        ),
    )
    for col, t, x in (
        (1, after, middle(after["ahead"])),
        (2, before, before["ahead"].tolist()),
    ):
        show = col == 1
        line(
            fig,
            x,
            t,
            "live",
            "live_lo",
            "live_hi",
            "Earlier buses today lost 4+ min on the segments ahead",
            BLUE,
            row=1,
            col=col,
            showlegend=show,
        )
        line(
            fig,
            x,
            t,
            "without_worst_day",
            None,
            None,
            "Same, without the worst day",
            BLUE,
            dash="dot",
            row=1,
            col=col,
            showlegend=show,
        )
        line(
            fig,
            x,
            t,
            "control",
            "control_lo",
            "control_hi",
            "Control: buses on another day did",
            AQUA,
            row=1,
            col=col,
            showlegend=show,
        )
    fig.update_xaxes(title="Minutes ahead")
    fig.update_yaxes(
        title="Extra lateness vs same hour (s)", range=[-40, 410], row=1, col=1
    )
    fig = style(
        fig,
        "After a big slowdown, buses are still 2 to 4 min later than forecast an hour or more ahead",
        f"Applies to {100 * after['share'].min():.0f}-{100 * after['share'].max():.0f}% of moments after departure and {100 * before['share'].min():.0f}-{100 * before['share'].max():.0f}% before.<br>{WINDOW}. {BAND}",
    )
    fig.update_layout(legend={"y": 1.08}, margin={"t": 165})
    fig.update_annotations(font={"size": 13, "color": INK})
    return (
        fig,
        "When earlier buses have just been badly delayed, how far ahead does that still matter?",
    )


def share_removed(read) -> tuple[go.Figure, str]:
    """Share of the average error each kind of information can remove, all horizons."""
    own, before = read("own"), read("probe_before")
    fig = go.Figure()
    x = middle(own["ahead"])

    def pct(t: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        return t.assign(**{c: 100 * t[c] for c in cols})

    own = pct(
        own,
        [
            "fit_cut",
            "fit_cut_lo",
            "fit_cut_hi",
            "both_cut",
            "both_cut_lo",
            "both_cut_hi",
        ],
    )
    before = pct(before, ["cut", "cut_lo", "cut_hi", "cut_departure_known"])
    line(
        fig,
        x,
        own,
        "fit_cut",
        "fit_cut_lo",
        "fit_cut_hi",
        "After departure: the bus's own delay",
        ORANGE,
    )
    line(
        fig,
        x,
        own,
        "both_cut",
        "both_cut_lo",
        "both_cut_hi",
        "After departure: own delay + earlier buses",
        BLUE,
    )
    line(
        fig,
        before["ahead"].tolist(),
        before,
        "cut",
        "cut_lo",
        "cut_hi",
        "Before departure: earlier buses",
        AQUA,
    )
    line(
        fig,
        before["ahead"].tolist(),
        before,
        "cut_departure_known",
        None,
        None,
        "Before departure: if its late start were known exactly",
        YELLOW,
        dash="dot",
    )
    fig.add_hline(
        y=5,
        line={"color": "#999999", "width": 1, "dash": "dash"},
        annotation_text="5% (the recurring study's smallest useful gain)",
        annotation_position="top right",
        annotation_font_color=MUTED,
    )
    fig.update_xaxes(title="Minutes ahead", dtick=15, range=[0, 153])
    fig.update_yaxes(title="Average error removed (%)", range=[-3, 75])
    fig.update_layout(legend={"entrywidth": 420})
    return (
        style(
            fig,
            "Live information pays off within the trip; before departure, earlier buses remove about 1%",
            f"Straight-line fits to the recurring forecast's error, average bias removed first. Descriptive, not a scored forecast.<br>{WINDOW}. {BAND}",
        ),
        "How much of the recurring forecast's average error can each kind of live information remove?",
    )


def by_period(read) -> tuple[go.Figure, str]:
    """The same shares by time of day and day type."""
    t = read("split")
    names = {
        "am_peak": "Weekday 6-9",
        "midday": "Weekday 9-15",
        "pm_peak": "Weekday 15-18",
        "evening": "Weekday 18-24",
        "weekend": "Weekend",
    }
    t = t.loc[t["group"].isin(names)]
    fig = make_subplots(
        1,
        3,
        horizontal_spacing=0.05,
        shared_yaxes=True,
        subplot_titles=(
            "Own delay, 15-30 min ahead",
            "Earlier buses, 15-30 min ahead,<br>after departure",
            "Earlier buses, 45-75 min ahead,<br>before departure",
        ),
    )
    panels = (
        ("after", "15-30", "own", ORANGE),
        ("after", "15-30", "probe", BLUE),
        ("before", "45-75", "probe", AQUA),
    )
    for col, (phase, ahead, kind, color) in enumerate(panels, 1):
        g = (
            t.loc[t["phase"].eq(phase) & t["ahead"].astype(str).eq(ahead)]
            .set_index("group")
            .loc[list(names)[::-1]]
        )
        value, lo, hi = (100 * g[f"{kind}_{c}"] for c in ("cut", "lo", "hi"))
        fig.add_scatter(
            x=value,
            y=[names[i] for i in g.index],
            mode="markers",
            marker={"size": 11, "color": color},
            showlegend=False,
            error_x={
                "type": "data",
                "symmetric": False,
                "array": hi - value,
                "arrayminus": value - lo,
                "width": 0,
                "thickness": 2,
            },
            row=1,
            col=col,
        )
        fig.add_vline(x=0, line={"color": "#999999", "width": 1}, row=1, col=col)
    fig.update_xaxes(title="Average error removed (%)", range=[-6, 33])
    fig = style(
        fig,
        "Earlier buses clearly help only on weekdays from 9:00 to 18:00; own delay helps at all hours",
        f"Straight-line fits, average bias removed first. 28 weekdays, 11 weekend days.<br>{WINDOW}. {BAND}",
    )
    fig.update_layout(margin={"t": 150, "l": 120})
    fig.update_annotations(font={"size": 13, "color": INK})
    return (
        fig,
        "Does the usefulness of live information vary by time of day and day type?",
    )


FIGURES = {
    f.__name__: f
    for f in (
        correlation_by_gap,
        correlation_by_segment,
        own_delay_error,
        own_delay_parts,
        holding,
        large_slowdowns,
        share_removed,
        by_period,
    )
}


def main() -> None:
    """Draw and log one figure, or record the note for one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--tracking-dir", type=Path)
    parser.add_argument("--figure", required=True, choices=sorted(FIGURES))
    parser.add_argument("--name", help="log under another name, e.g. a corrected _v2")
    parser.add_argument(
        "--no-log", action="store_true", help="only write <session>/<name>.png"
    )
    args = parser.parse_args()
    fig, question = FIGURES[args.figure](
        lambda name: pd.read_parquet(args.cache / f"table_{name}.parquet")
    )
    name = args.name or args.figure
    if args.no_log:
        args.session.mkdir(parents=True, exist_ok=True)
        fig.write_image(args.session / f"{name}.png", width=1100, height=600, scale=2)
        return
    if (args.session / STATE_FILE).exists():
        session = ExplorationSession.load(args.session)
    else:
        session = ExplorationSession.start(
            args.session,
            tracking_dir=args.tracking_dir,
            experiment="hwy97_realtime_delays",
            log_id="issue-69",
            hypothesis="horizon",
            purpose="How many minutes ahead does each kind of live Route 97 information stop helping? Exploration only, no forecast is scored.",
        )
    print(session.log_figure(fig, name, question))


if __name__ == "__main__":
    main()
