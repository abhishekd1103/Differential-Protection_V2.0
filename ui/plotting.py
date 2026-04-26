"""
ui/plotting.py
===============
Plotly chart factories for the Differential Protection Simulator.
All charts share a consistent dark theme.
"""

import numpy as np
import plotly.graph_objects as go


# ─────────────────────────────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(10,14,26,0.95)",
    plot_bgcolor="rgba(13,18,32,0.98)",
    font=dict(color="#aabbcc", family="Inter, sans-serif", size=12),
    xaxis=dict(gridcolor="#1a2742", gridwidth=1, zerolinecolor="#2a3a5a",
               showgrid=True, tickfont=dict(color="#8899aa")),
    yaxis=dict(gridcolor="#1a2742", gridwidth=1, zerolinecolor="#2a3a5a",
               showgrid=True, tickfont=dict(color="#8899aa")),
    legend=dict(bgcolor="rgba(15,22,42,0.9)", bordercolor="#1e3a5f",
                borderwidth=1, font=dict(color="#aabbcc", size=11)),
    margin=dict(l=60, r=30, t=55, b=50),
)

OEM_COLORS = {
    "ABB":        "#FF4444",
    "Siemens":    "#00BBCC",
    "GE":         "#4499FF",
    "Schneider":  "#00DD77",
}


# ─────────────────────────────────────────────────────────────────────
# CHARACTERISTIC PLOT (Idiff vs Ibias with operating point)
# ─────────────────────────────────────────────────────────────────────
def make_characteristic_plot(relay, result: dict, oem_key: str,
                             title_suffix: str = "") -> go.Figure:
    """Bias characteristic plot with shaded operate/restrain regions."""
    ibias_arr = np.linspace(0, 6, 500)
    thresh_arr = relay.characteristic_curve(ibias_arr)
    color = OEM_COLORS.get(oem_key, "#888888")

    fig = go.Figure()

    # OPERATE region (above curve)
    fig.add_trace(go.Scatter(
        x=np.concatenate([ibias_arr, ibias_arr[::-1]]),
        y=np.concatenate([thresh_arr * 4, thresh_arr[::-1]]),
        fill="toself", fillcolor="rgba(255,60,60,0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        name="OPERATE region", hoverinfo="skip",
    ))

    # RESTRAIN region (below curve)
    fig.add_trace(go.Scatter(
        x=np.concatenate([ibias_arr, ibias_arr[::-1]]),
        y=np.concatenate([thresh_arr, np.zeros_like(ibias_arr)]),
        fill="toself", fillcolor="rgba(0,220,100,0.06)",
        line=dict(color="rgba(0,0,0,0)"),
        name="RESTRAIN region", hoverinfo="skip",
    ))

    # Slope characteristic curve
    fig.add_trace(go.Scatter(
        x=ibias_arr, y=thresh_arr,
        mode="lines", line=dict(color=color, width=3),
        name=f"{relay.name} Characteristic",
        hovertemplate="Ibias=%{x:.3f} pu<br>Threshold=%{y:.3f} pu<extra></extra>",
    ))

    # Highset line
    p = relay.params
    if "HighSet" in p:
        fig.add_hline(
            y=p["HighSet"],
            line=dict(color="#FFD60A", width=1.5, dash="dot"),
            annotation_text=f"Highset (instantaneous) = {p['HighSet']} pu",
            annotation_font_color="#FFD60A",
        )

    # Breakpoint markers
    breakpoints = []
    if oem_key == "ABB":
        breakpoints = [(p.get("EndSection1"), "BP1"), (p.get("EndSection2"), "BP2")]
    elif oem_key == "Siemens":
        breakpoints = [(p.get("Breakpoint"), "BP")]
    elif oem_key == "GE":
        breakpoints = [(p.get("Break1"), "B1"), (p.get("Break2"), "B2")]
    elif oem_key == "Schneider":
        breakpoints = [(p.get("IS2"), "IS2")]

    for bp_x, bp_label in breakpoints:
        if bp_x is None:
            continue
        bp_y = relay.slope_characteristic(bp_x)
        fig.add_trace(go.Scatter(
            x=[bp_x], y=[bp_y], mode="markers+text",
            marker=dict(size=10, color=color, symbol="diamond"),
            text=[bp_label], textposition="top right",
            textfont=dict(color=color, size=10),
            showlegend=False,
            hovertemplate=f"{bp_label}: Ibias=%{{x:.2f}}, Thresh=%{{y:.2f}}<extra></extra>",
        ))

    # Operating point
    op_idiff = result["idiff"]
    op_ibias = result["ibias"]
    if result["harmonic_blocked"]:
        op_color, op_sym, op_label = "#FF9500", "star", "OP (BLOCKED)"
    elif result["tripped"]:
        op_color, op_sym, op_label = "#FF2D55", "x", "OP (TRIP)"
    else:
        op_color, op_sym, op_label = "#00DD77", "circle", "OP (RESTRAIN)"

    fig.add_trace(go.Scatter(
        x=[op_ibias], y=[op_idiff],
        mode="markers",
        marker=dict(size=18, color=op_color, symbol=op_sym,
                    line=dict(color="white", width=2)),
        name=op_label,
        hovertemplate=(f"<b>Operating Point</b><br>Ibias=%{{x:.3f}} pu<br>"
                       f"Idiff=%{{y:.3f}} pu<br>Threshold={result['threshold']:.3f} pu"
                       "<extra></extra>"),
    ))

    # Margin line
    fig.add_shape(type="line",
                  x0=op_ibias, x1=op_ibias,
                  y0=result["threshold"], y1=op_idiff,
                  line=dict(color=op_color, width=1.5, dash="dot"))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text=f"<b>{relay.name}</b> — Idiff vs Ibias{title_suffix}",
                   font=dict(size=15, color="#00d4ff"), x=0.5),
        xaxis_title="Ibias / Restraint Current (pu)",
        yaxis_title="Idiff / Differential Current (pu)",
        height=480, hovermode="closest",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────
# OEM COMPARISON PLOT
# ─────────────────────────────────────────────────────────────────────
def make_comparison_plot(items: list) -> go.Figure:
    """items: list of (oem_key, relay, result)."""
    fig = go.Figure()
    ibias_arr = np.linspace(0, 6, 500)

    for oem_key, relay, res in items:
        color = OEM_COLORS.get(oem_key, "#888888")
        thresh_arr = relay.characteristic_curve(ibias_arr)
        fig.add_trace(go.Scatter(
            x=ibias_arr, y=thresh_arr,
            mode="lines", line=dict(color=color, width=2.5),
            name=f"{oem_key}",
            hovertemplate=f"{oem_key}: Ibias=%{{x:.3f}}, Thresh=%{{y:.3f}}<extra></extra>",
        ))

        sym = "x" if res["tripped"] else ("star" if res["harmonic_blocked"] else "circle")
        label = f"{oem_key}: {'TRIP' if res['tripped'] else ('BLKD' if res['harmonic_blocked'] else 'REST')}"
        fig.add_trace(go.Scatter(
            x=[res["ibias"]], y=[res["idiff"]],
            mode="markers",
            marker=dict(size=14, color=color, symbol=sym,
                        line=dict(color="white", width=1.5)),
            name=label,
            hovertemplate=(f"<b>{oem_key}</b><br>Ibias=%{{x:.3f}}, Idiff=%{{y:.3f}}<br>"
                           f"{'TRIP' if res['tripped'] else ('BLOCKED' if res['harmonic_blocked'] else 'RESTRAIN')}"
                           "<extra></extra>"),
        ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="<b>All OEM Characteristics — Comparison</b>",
                   font=dict(size=15, color="#00d4ff"), x=0.5),
        xaxis_title="Ibias (pu)", yaxis_title="Idiff (pu)",
        height=480,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────
# TIME-DOMAIN MULTI-PANEL PLOT
# ─────────────────────────────────────────────────────────────────────
def make_timedomain_plot(t: np.ndarray, I1_wave: np.ndarray, I2_wave: np.ndarray,
                         idiff_t: np.ndarray, ibias_t: np.ndarray,
                         threshold_t: np.ndarray, trip_signal: np.ndarray,
                         oem_color: str = "#00d4ff") -> go.Figure:
    """4-panel time-domain plot: I1/I2, Idiff/threshold, Ibias, Trip signal."""
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=("Primary Currents I₁(t), I₂(t)",
                        "Idiff(t) vs Trip Threshold(t)",
                        "Ibias(t)",
                        "Trip Signal"),
        row_heights=[0.30, 0.28, 0.22, 0.20],
    )

    # I1 and I2 waveforms
    fig.add_trace(go.Scatter(x=t * 1000, y=I1_wave, name="I₁(t)",
                             line=dict(color="#FF6B6B", width=1.5)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=t * 1000, y=I2_wave, name="I₂(t)",
                             line=dict(color="#4ECDC4", width=1.5)),
                  row=1, col=1)

    # Idiff and threshold
    fig.add_trace(go.Scatter(x=t * 1000, y=idiff_t, name="Idiff(t) RMS",
                             line=dict(color=oem_color, width=2)),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=t * 1000, y=threshold_t, name="Threshold(t)",
                             line=dict(color="#FF2D55", width=1.5, dash="dash")),
                  row=2, col=1)

    # Ibias
    fig.add_trace(go.Scatter(x=t * 1000, y=ibias_t, name="Ibias(t)",
                             line=dict(color="#FFD60A", width=2)),
                  row=3, col=1)

    # Trip signal (step function)
    fig.add_trace(go.Scatter(x=t * 1000, y=trip_signal,
                             name="Trip", mode="lines",
                             line=dict(color="#FF2D55", width=2, shape="hv"),
                             fill="tozeroy", fillcolor="rgba(255,45,85,0.3)"),
                  row=4, col=1)

    fig.update_xaxes(gridcolor="#1a2742", title_text="Time (ms)", row=4, col=1)
    for r in range(1, 5):
        fig.update_xaxes(gridcolor="#1a2742", row=r, col=1)
        fig.update_yaxes(gridcolor="#1a2742", row=r, col=1)

    fig.update_yaxes(title_text="pu", row=1, col=1)
    fig.update_yaxes(title_text="pu", row=2, col=1)
    fig.update_yaxes(title_text="pu", row=3, col=1)
    fig.update_yaxes(title_text="0/1", range=[-0.1, 1.2], row=4, col=1)

    fig.update_layout(
        paper_bgcolor="rgba(10,14,26,0.95)",
        plot_bgcolor="rgba(13,18,32,0.98)",
        font=dict(color="#aabbcc", family="Inter, sans-serif", size=11),
        height=720,
        showlegend=True,
        legend=dict(bgcolor="rgba(15,22,42,0.9)", bordercolor="#1e3a5f",
                    borderwidth=1, font=dict(color="#aabbcc", size=10),
                    orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=30, t=70, b=50),
        title=dict(text="<b>Time-Domain Differential Protection Simulation</b>",
                   font=dict(size=15, color="#00d4ff"), x=0.5),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────
# HARMONIC ANALYSIS PLOT
# ─────────────────────────────────────────────────────────────────────
def make_harmonic_plot(h2_threshold: float, oem_color: str = "#00d4ff") -> go.Figure:
    """Visualize 2nd-harmonic block region."""
    h2_pct = np.linspace(0, 60, 200)

    fig = go.Figure()
    fig.add_shape(type="rect",
                  x0=0, x1=h2_threshold * 100, y0=0, y1=1,
                  fillcolor="rgba(0,220,100,0.08)",
                  line=dict(color="rgba(0,0,0,0)"))
    fig.add_shape(type="rect",
                  x0=h2_threshold * 100, x1=60, y0=0, y1=1,
                  fillcolor="rgba(255,149,0,0.10)",
                  line=dict(color="rgba(0,0,0,0)"))
    fig.add_vline(x=h2_threshold * 100,
                  line=dict(color="#FF9500", width=2.5, dash="dash"),
                  annotation_text=f"Block @ {h2_threshold*100:.0f}%",
                  annotation_font_color="#FF9500")

    fig.add_annotation(x=h2_threshold * 100 / 2, y=0.5,
                       text="✅ TRIP ALLOWED",
                       showarrow=False,
                       font=dict(color="#00DD77", size=14))
    fig.add_annotation(x=(h2_threshold * 100 + 60) / 2, y=0.5,
                       text="🔶 BLOCKED",
                       showarrow=False,
                       font=dict(color="#FF9500", size=14))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="<b>2nd Harmonic Restraint Region</b>",
                   font=dict(size=14, color="#00d4ff"), x=0.5),
        xaxis_title="2nd Harmonic Content H₂/H₁ (%)",
        yaxis=dict(visible=False, range=[0, 1]),
        height=200,
    )
    return fig
