"""
ui/app.py
==========
Differential Protection Design & Simulation — main Streamlit application.

Workflow:
  STEP 1 — System & CT Design
  STEP 2 — Relay Settings (OEM-specific)
  STEP 3 — Bias Characteristic Plot
  STEP 4 — RMS Scenario Validation
  STEP 5 — Time-Domain Simulation
  STEP 6 — OEM Comparison & Reference

Run:
    streamlit run ui/app.py        (from project root)
"""

import sys
import os
# Allow imports from project root regardless of where streamlit runs from
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import numpy as np
import pandas as pd

from oem_models import OEM_REGISTRY, get_relay, default_params
from simulation.scenarios import SCENARIO_REGISTRY, SCENARIO_EMOJI, SCENARIO_EXPECTED
from simulation.system_model import (
    transformer_rated_current, parse_ct_ratio,
    matching_factor, ct_class_knee_estimate,
)
from simulation import waveform_generator as wg
from ui.plotting import (
    make_characteristic_plot, make_comparison_plot,
    make_timedomain_plot, make_harmonic_plot, OEM_COLORS,
)


# ═══════════════════════════════════════════════════════════════════
# PAGE CONFIG & STYLES
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Differential Protection Simulator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0e1a 0%, #111827 50%, #0f1729 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b27 100%);
    border-right: 1px solid #1e3a5f;
}
.main-title {
    font-size: 2.0rem; font-weight: 800;
    background: linear-gradient(90deg, #00d4ff, #0099cc, #007acc);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; padding: 6px 0 2px; letter-spacing: 1px;
}
.sub-title { text-align: center; color: #8899aa; font-size: 0.9rem; margin-bottom: 14px; }
.trip-badge {
    background: linear-gradient(135deg, #ff2d55, #cc0022); color: white;
    font-weight: 800; padding: 12px 28px; border-radius: 30px;
    font-size: 1.4rem; text-align: center;
    box-shadow: 0 0 24px rgba(255,45,85,0.5); letter-spacing: 2px;
}
.no-trip-badge {
    background: linear-gradient(135deg, #00cc66, #007a3d); color: white;
    font-weight: 800; padding: 12px 28px; border-radius: 30px;
    font-size: 1.4rem; text-align: center;
    box-shadow: 0 0 24px rgba(0,204,102,0.5); letter-spacing: 2px;
}
.blocked-badge {
    background: linear-gradient(135deg, #ff9500, #cc7000); color: white;
    font-weight: 800; padding: 12px 28px; border-radius: 30px;
    font-size: 1.4rem; text-align: center;
    box-shadow: 0 0 24px rgba(255,149,0,0.5); letter-spacing: 2px;
}
.section-header {
    color: #00d4ff; font-size: 1.05rem; font-weight: 700;
    border-bottom: 2px solid #1e3a5f; padding-bottom: 6px;
    margin: 14px 0 10px;
}
.eq-box {
    background: #0d1520; border-left: 3px solid #00d4ff;
    border-radius: 4px; padding: 10px 16px;
    font-family: monospace; color: #aaddff;
    font-size: 0.9rem; margin: 6px 0;
}
.step-pill {
    display: inline-block; background: #1a2742; border: 1px solid #2a4070;
    color: #99bbdd; padding: 4px 14px; border-radius: 20px;
    font-size: 0.82rem; margin-right: 6px;
}
.step-pill-active {
    background: #00d4ff; color: #0a0e1a; font-weight: 700;
    border-color: #00d4ff;
}
.tip-box {
    background: rgba(0,212,255,0.07); border-left: 3px solid #00d4ff;
    padding: 10px 14px; border-radius: 6px;
    color: #aabbcc; font-size: 0.88rem; margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# SESSION STATE INITIALIZATION
# ═══════════════════════════════════════════════════════════════════
def init_session():
    defaults = {
        # Step 1 — System
        "system_kind":       "Transformer",
        "mva":               40.0,
        "voltage_hv":        132.0,
        "voltage_lv":        33.0,
        "num_windings":      2,
        "vector_group":      "Dyn11",

        # CT details
        "ct_w1_ratio":       "200/1",
        "ct_w2_ratio":       "800/1",
        "ct_class_w1":       "5P20",
        "ct_class_w2":       "5P20",
        "ct_knee_w1":        0.0,    # 0 → auto-estimate
        "ct_knee_w2":        0.0,
        "ct_polarity_w1":    "+",
        "ct_polarity_w2":    "+",

        # Step 2 — OEM & relay
        "oem_key":           "ABB",
        "relay_params":      None,
        "enable_h2_block":   True,
        "enable_h5_block":   False,
        "enable_zero_seq":   True,
        "enable_ct_sat":     False,
        "enable_adaptive":   False,

        # Step 4/5 — Scenario
        "scenario":          "Internal Fault",
        "scenario_mag":      2.5,
        "scenario_h2":       0.35,
        "scenario_cterr":    0.05,
        "scenario_satf":     0.20,

        "page":              "🏠 Home",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session()


# ═══════════════════════════════════════════════════════════════════
# SIDEBAR — NAVIGATION
# ═══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚡ Diff. Protection")
    st.markdown("### Workflow Navigation")
    page = st.radio(
        "Navigate",
        options=[
            "🏠 Home",
            "1️⃣ System & CT Design",
            "2️⃣ Relay Settings",
            "3️⃣ Bias Characteristic",
            "4️⃣ Scenario Validation",
            "5️⃣ Time-Domain Simulation",
            "6️⃣ OEM Comparison",
            "📖 Equations Reference",
        ],
        label_visibility="collapsed",
        key="page",
    )

    st.markdown("---")
    st.markdown("### 📌 Quick Status")
    st.markdown(f"<span class='step-pill'>System: {st.session_state.system_kind}</span>",
                unsafe_allow_html=True)
    st.markdown(f"<span class='step-pill'>OEM: {st.session_state.oem_key}</span>",
                unsafe_allow_html=True)
    st.markdown(f"<span class='step-pill'>{st.session_state.mva} MVA</span>",
                unsafe_allow_html=True)
    st.markdown(f"<span class='step-pill'>{st.session_state.voltage_hv}/{st.session_state.voltage_lv} kV</span>",
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════
st.markdown('<p class="main-title">⚡ DIFFERENTIAL PROTECTION DESIGN & SIMULATION</p>',
            unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Engineering-grade tool · ABB · Siemens · GE · MiCOM relay logic</p>',
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════
# HELPER — build current relay from session state
# ═══════════════════════════════════════════════════════════════════
def build_active_relay():
    oem_key = st.session_state.oem_key
    if st.session_state.relay_params is None:
        st.session_state.relay_params = default_params(oem_key)
    params = dict(st.session_state.relay_params)
    # Add functional toggles
    params["enable_h2"] = st.session_state.enable_h2_block
    params["enable_h5"] = st.session_state.enable_h5_block
    return get_relay(oem_key, params)


def get_scenario_currents():
    sc = st.session_state.scenario
    fn = SCENARIO_REGISTRY[sc]
    kwargs = dict(magnitude=st.session_state.scenario_mag)
    if sc == "Transformer Inrush":
        kwargs["h2_ratio"] = st.session_state.scenario_h2
    elif sc == "External Fault (Through)":
        kwargs["ct_error"] = st.session_state.scenario_cterr
    elif sc == "CT Saturation":
        kwargs["sat_factor"] = st.session_state.scenario_satf
    return fn(**kwargs)


# ═══════════════════════════════════════════════════════════════════
# PAGE: HOME
# ═══════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.markdown("### Welcome to the Differential Protection Simulator")
        st.markdown("""
        This tool helps **power system protection engineers** design, visualize, and validate 
        differential protection settings using OEM-accurate relay models.
        """)

        st.markdown("#### Workflow")
        st.markdown("""
        1. **System & CT Design** — Define transformer/line/bus, voltage levels, CT details
        2. **Relay Settings** — Pick OEM (ABB / Siemens / GE / MiCOM) and configure parameters
        3. **Bias Characteristic** — Visualize the slope curve with operating regions
        4. **Scenario Validation** — Test internal/external faults, inrush, CT saturation
        5. **Time-Domain Simulation** — Watch Idiff/Ibias/Trip evolve sample-by-sample
        6. **OEM Comparison** — Compare how all four relays behave on the same currents
        """)

        st.markdown("#### Supported OEM Relays")
        for key, cls in OEM_REGISTRY.items():
            st.markdown(f"- <span style='color:{OEM_COLORS[key]};'>●</span> "
                        f"**{cls.name}** ({cls.oem_tag})", unsafe_allow_html=True)

        st.markdown('<div class="tip-box">💡 <b>Get started:</b> click '
                    '<b>1️⃣ System & CT Design</b> in the sidebar.</div>',
                    unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE 1 — SYSTEM & CT DESIGN
# ═══════════════════════════════════════════════════════════════════
elif page == "1️⃣ System & CT Design":
    st.markdown("### Step 1 — System & CT Design")
    st.markdown("Define the protected element and its instrument transformers.")

    # ── System inputs
    st.markdown('<p class="section-header">A. System Inputs</p>',
                unsafe_allow_html=True)

    cA, cB, cC = st.columns(3)
    with cA:
        st.session_state.system_kind = st.selectbox(
            "Protected Element",
            ["Transformer", "Generator (87G)", "Bus (87B)", "Line (87L)"],
            index=["Transformer", "Generator (87G)", "Bus (87B)", "Line (87L)"]
                  .index(st.session_state.system_kind),
        )
        st.session_state.mva = st.number_input("Rated Power (MVA)", 0.1, 2000.0,
                                               st.session_state.mva, 1.0)
    with cB:
        st.session_state.voltage_hv = st.number_input("HV Voltage (kV)", 0.4, 800.0,
                                                       st.session_state.voltage_hv, 0.5)
        st.session_state.voltage_lv = st.number_input("LV Voltage (kV)", 0.4, 800.0,
                                                       st.session_state.voltage_lv, 0.5)
    with cC:
        st.session_state.num_windings = st.selectbox("No. of Windings", [2, 3],
                                                     index=[2, 3].index(st.session_state.num_windings))
        st.session_state.vector_group = st.selectbox(
            "Vector Group",
            ["YNyn0", "Dyn1", "Dyn11", "YNd1", "YNd11", "Yyn0", "Other"],
            index=["YNyn0", "Dyn1", "Dyn11", "YNd1", "YNd11", "Yyn0", "Other"]
                  .index(st.session_state.vector_group),
        )

    # ── Compute and display rated currents
    I_rated_hv = transformer_rated_current(st.session_state.mva, st.session_state.voltage_hv)
    I_rated_lv = transformer_rated_current(st.session_state.mva, st.session_state.voltage_lv)

    st.markdown('<p class="section-header">📐 Calculated Rated Currents</p>',
                unsafe_allow_html=True)
    rc1, rc2 = st.columns(2)
    rc1.metric(f"HV Side Rated Current @ {st.session_state.voltage_hv} kV",
               f"{I_rated_hv:.1f} A")
    rc2.metric(f"LV Side Rated Current @ {st.session_state.voltage_lv} kV",
               f"{I_rated_lv:.1f} A")

    st.markdown('<div class="tip-box">Formula: '
                'I<sub>rated</sub> = MVA × 1000 / (√3 × kV)</div>',
                unsafe_allow_html=True)

    # ── CT inputs
    st.markdown('<p class="section-header">B. CT Details</p>',
                unsafe_allow_html=True)
    ct_col1, ct_col2 = st.columns(2)

    with ct_col1:
        st.markdown("**Winding 1 (HV)**")
        st.session_state.ct_w1_ratio = st.text_input(
            "CT Ratio W1 (Primary/Secondary)", st.session_state.ct_w1_ratio,
            help="e.g., 200/1, 1000/5",
        )
        st.session_state.ct_class_w1 = st.selectbox(
            "CT Class W1", ["5P10", "5P20", "5P30", "10P20", "PX", "PR"],
            index=["5P10", "5P20", "5P30", "10P20", "PX", "PR"]
                  .index(st.session_state.ct_class_w1),
        )
        st.session_state.ct_knee_w1 = st.number_input(
            "Knee Point Voltage W1 (V) — 0 to auto-estimate",
            0.0, 5000.0, st.session_state.ct_knee_w1, 5.0,
        )
        st.session_state.ct_polarity_w1 = st.selectbox(
            "Polarity W1", ["+", "−"],
            index=["+", "−"].index(st.session_state.ct_polarity_w1),
        )

    with ct_col2:
        st.markdown("**Winding 2 (LV)**")
        st.session_state.ct_w2_ratio = st.text_input(
            "CT Ratio W2 (Primary/Secondary)", st.session_state.ct_w2_ratio,
        )
        st.session_state.ct_class_w2 = st.selectbox(
            "CT Class W2", ["5P10", "5P20", "5P30", "10P20", "PX", "PR"],
            index=["5P10", "5P20", "5P30", "10P20", "PX", "PR"]
                  .index(st.session_state.ct_class_w2),
        )
        st.session_state.ct_knee_w2 = st.number_input(
            "Knee Point Voltage W2 (V) — 0 to auto-estimate",
            0.0, 5000.0, st.session_state.ct_knee_w2, 5.0,
        )
        st.session_state.ct_polarity_w2 = st.selectbox(
            "Polarity W2", ["+", "−"],
            index=["+", "−"].index(st.session_state.ct_polarity_w2),
        )

    # ── CT analysis output
    st.markdown('<p class="section-header">📊 CT Analysis</p>',
                unsafe_allow_html=True)

    ct1_p, ct1_s = parse_ct_ratio(st.session_state.ct_w1_ratio)
    ct2_p, ct2_s = parse_ct_ratio(st.session_state.ct_w2_ratio)

    knee1 = ct_class_knee_estimate(
        st.session_state.ct_class_w1, ct1_s,
        knee_provided=st.session_state.ct_knee_w1 if st.session_state.ct_knee_w1 > 0 else None
    )
    knee2 = ct_class_knee_estimate(
        st.session_state.ct_class_w2, ct2_s,
        knee_provided=st.session_state.ct_knee_w2 if st.session_state.ct_knee_w2 > 0 else None
    )

    mf = matching_factor(ct1_p, ct2_p,
                         st.session_state.voltage_hv, st.session_state.voltage_lv)

    Isec_w1 = I_rated_hv / max(ct1_p / ct1_s, 1e-6)
    Isec_w2 = I_rated_lv / max(ct2_p / ct2_s, 1e-6)

    df_ct = pd.DataFrame({
        "Quantity": [
            "Primary rated current",
            "CT secondary current at rated load",
            "Estimated knee-point voltage",
            "Magnitude matching factor M(w)",
            "CT margin (CT primary / I rated)",
        ],
        "Winding 1 (HV)": [
            f"{I_rated_hv:.1f} A",
            f"{Isec_w1:.3f} A",
            f"{knee1:.0f} V",
            f"{mf['M_w1']:.4f}",
            f"{ct1_p / max(I_rated_hv, 1e-6):.2f}",
        ],
        "Winding 2 (LV)": [
            f"{I_rated_lv:.1f} A",
            f"{Isec_w2:.3f} A",
            f"{knee2:.0f} V",
            f"{mf['M_w2']:.4f}",
            f"{ct2_p / max(I_rated_lv, 1e-6):.2f}",
        ],
    })
    st.dataframe(df_ct, hide_index=True, use_container_width=True)

    # CT margin warning
    margin_w1 = ct1_p / max(I_rated_hv, 1e-6)
    margin_w2 = ct2_p / max(I_rated_lv, 1e-6)
    if min(margin_w1, margin_w2) < 1.2:
        st.warning(f"⚠ One CT primary rating may be too close to rated current — "
                   f"min margin = {min(margin_w1, margin_w2):.2f}. "
                   "Choose CTs with primary ≥ 1.25 × I_rated for accuracy.")
    else:
        st.success(f"✓ CT margins OK (W1: {margin_w1:.2f}×, W2: {margin_w2:.2f}×)")


# ═══════════════════════════════════════════════════════════════════
# PAGE 2 — RELAY SETTINGS
# ═══════════════════════════════════════════════════════════════════
elif page == "2️⃣ Relay Settings":
    st.markdown("### Step 2 — Relay Settings")
    st.markdown("Choose the OEM relay model and configure protection parameters. "
                "Settings are dynamically generated from each OEM's parameter schema.")

    # ── OEM selection
    st.markdown('<p class="section-header">C. OEM & Relay Model</p>',
                unsafe_allow_html=True)
    oem_key_new = st.selectbox(
        "Relay Manufacturer",
        list(OEM_REGISTRY.keys()),
        index=list(OEM_REGISTRY.keys()).index(st.session_state.oem_key),
        format_func=lambda k: f"{OEM_REGISTRY[k].name}",
    )
    if oem_key_new != st.session_state.oem_key:
        st.session_state.oem_key = oem_key_new
        st.session_state.relay_params = default_params(oem_key_new)

    cls = OEM_REGISTRY[st.session_state.oem_key]
    st.markdown(f"<div class='tip-box'>"
                f"<b style='color:{OEM_COLORS[st.session_state.oem_key]};'>● {cls.name}</b>"
                f" — {cls.__doc__.strip().splitlines()[0] if cls.__doc__ else ''}"
                f"</div>", unsafe_allow_html=True)

    # ── Functional Enable Options
    st.markdown('<p class="section-header">E. Functional Enable Options</p>',
                unsafe_allow_html=True)
    fe1, fe2, fe3 = st.columns(3)
    with fe1:
        st.session_state.enable_h2_block = st.checkbox(
            "🎵 2nd-Harmonic Inrush Restraint",
            value=st.session_state.enable_h2_block,
        )
        st.session_state.enable_h5_block = st.checkbox(
            "🎵 5th-Harmonic Over-Excitation Restraint",
            value=st.session_state.enable_h5_block,
        )
    with fe2:
        st.session_state.enable_ct_sat = st.checkbox(
            "🛡 CT Saturation Detection (Siemens)",
            value=st.session_state.enable_ct_sat,
        )
        st.session_state.enable_adaptive = st.checkbox(
            "🔄 Adaptive Slope (GE T60)",
            value=st.session_state.enable_adaptive,
        )
    with fe3:
        st.session_state.enable_zero_seq = st.checkbox(
            "0️⃣ Zero-Sequence Removal",
            value=st.session_state.enable_zero_seq,
        )

    # ── Dynamic Protection Settings (D)
    st.markdown('<p class="section-header">D. Protection Settings</p>',
                unsafe_allow_html=True)
    st.markdown("Parameters below are dynamically loaded for the selected OEM "
                "(directly from each relay's PARAM_SCHEMA).")

    if st.session_state.relay_params is None:
        st.session_state.relay_params = default_params(st.session_state.oem_key)

    cols = st.columns(2)
    schema = OEM_REGISTRY[st.session_state.oem_key].PARAM_SCHEMA
    new_params = dict(st.session_state.relay_params)

    for i, (key, label, unit, vmin, vmax, default, step) in enumerate(schema):
        col = cols[i % 2]
        current_val = new_params.get(key, default)
        with col:
            label_full = f"{label} ({unit})" if unit not in ("frac", "x") else (
                f"{label} (×)" if unit == "x" else f"{label}"
            )
            new_params[key] = col.slider(
                label_full,
                min_value=float(vmin), max_value=float(vmax),
                value=float(current_val), step=float(step),
                key=f"param_{st.session_state.oem_key}_{key}",
            )

    st.session_state.relay_params = new_params

    # ── Reset button
    if st.button("🔄 Reset to OEM defaults"):
        st.session_state.relay_params = default_params(st.session_state.oem_key)
        st.rerun()

    # ── Quick preview
    relay = build_active_relay()
    st.markdown('<p class="section-header">📋 Active Settings Summary</p>',
                unsafe_allow_html=True)
    df_p = pd.DataFrame({
        "Setting": list(new_params.keys()),
        "Value": [f"{v:.4f}" if isinstance(v, float) else str(v)
                  for v in new_params.values()],
    })
    st.dataframe(df_p, hide_index=True, use_container_width=True)

    st.markdown('<div class="tip-box">✅ Settings saved. Continue to '
                '<b>3️⃣ Bias Characteristic</b> to visualize.</div>',
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE 3 — BIAS CHARACTERISTIC PLOT
# ═══════════════════════════════════════════════════════════════════
elif page == "3️⃣ Bias Characteristic":
    st.markdown("### Step 3 — Bias Characteristic Plot")
    st.markdown("Slope/restraint curve with operate and restrain regions. "
                "Hover over the curve for exact values.")

    relay = build_active_relay()

    # Quick test point
    st.markdown('<p class="section-header">🎯 Test Operating Point</p>',
                unsafe_allow_html=True)
    tcol1, tcol2, tcol3 = st.columns(3)
    with tcol1:
        I1_test = st.number_input("I₁ (compensated, pu)", -10.0, 10.0, 2.0, 0.1)
    with tcol2:
        I2_test = st.number_input("I₂ (compensated, pu)", -10.0, 10.0, 0.1, 0.1)
    with tcol3:
        h2_test = st.number_input("2nd Harmonic (pu)", 0.0, 5.0, 0.05, 0.01)

    result = relay.evaluate(I1_test, I2_test, h2_test)

    # Trip badge
    cb1, cb2, cb3 = st.columns([1, 2, 1])
    with cb2:
        if result["harmonic_blocked"]:
            st.markdown('<div class="blocked-badge">🟠 BLOCKED — Harmonic Restraint</div>',
                        unsafe_allow_html=True)
        elif result["tripped"]:
            st.markdown('<div class="trip-badge">⚠️ TRIP</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="no-trip-badge">✅ RESTRAIN</div>',
                        unsafe_allow_html=True)

    # Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Idiff (pu)", f"{result['idiff']:.4f}")
    m2.metric("Ibias (pu)", f"{result['ibias']:.4f}")
    m3.metric("Threshold (pu)", f"{result['threshold']:.4f}")
    m4.metric("Margin (pu)", f"{result['margin']:+.4f}")

    # Plot
    fig = make_characteristic_plot(relay, result, st.session_state.oem_key)
    st.plotly_chart(fig, use_container_width=True)

    # Equation reference
    st.markdown('<p class="section-header">📐 Equations Used (this OEM)</p>',
                unsafe_allow_html=True)
    oem = st.session_state.oem_key
    if oem == "ABB":
        st.markdown('<div class="eq-box">'
                    'Idiff = |I_W1_ref + I_W2_ref|<br>'
                    'Ibias = (|I_W1_ref| + |I_W2_ref|) / 2<br>'
                    'Section 1 (Ibias ≤ BP1):  Idiff > IdMin<br>'
                    'Section 2 (BP1 < Ibias ≤ BP2):  Idiff > IdMin + Slope2·(Ibias − BP1)<br>'
                    'Section 3 (Ibias > BP2):  Idiff > T(BP2) + Slope3·(Ibias − BP2)'
                    '</div>', unsafe_allow_html=True)
    elif oem == "Siemens":
        st.markdown('<div class="eq-box">'
                    'Idiff = |Σ Ik_comp|<br>'
                    'Irest ≈ Σ|Ik_comp| / 2 (stabilising)<br>'
                    'Region 1: Idiff > IS1 + Slope1·Ibias<br>'
                    'Region 2: Idiff > T(BP) + Slope2·(Ibias − BP)<br>'
                    'CT Sat: threshold × CT_sat_factor'
                    '</div>', unsafe_allow_html=True)
    elif oem == "GE":
        st.markdown('<div class="eq-box">'
                    'Idiff = |I1_COMP + I2_COMP|<br>'
                    'Irest = max(|I1_COMP|, |I2_COMP|)  ← MAX-OF<br>'
                    'Slope = Idiff / Irest × 100%<br>'
                    'Irest < B1: Idiff > S1·Irest<br>'
                    'B1 ≤ Irest ≤ B2: blended slope<br>'
                    'Irest > B2: Idiff > S2·Irest (≈ 90–98%)'
                    '</div>', unsafe_allow_html=True)
    elif oem == "Schneider":
        st.markdown('<div class="eq-box">'
                    'Idiff = |I1 − I2| (after compensation)<br>'
                    'Ibias = (|I1| + |I2|) / 2<br>'
                    'Slope 1 (Ibias ≤ IS2): Idiff > k1·Ibias + IS1<br>'
                    'Slope 2 (Ibias > IS2): Idiff > k2·Ibias − (k2 − k1)·IS2 + IS1'
                    '</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE 4 — SCENARIO VALIDATION (RMS)
# ═══════════════════════════════════════════════════════════════════
elif page == "4️⃣ Scenario Validation":
    st.markdown("### Step 4 — Scenario Validation")
    st.markdown("Test all five power-system scenarios with the configured relay. "
                "Decision is based on RMS values and applied harmonic restraint.")

    relay = build_active_relay()

    # Scenario selector
    sc1, sc2 = st.columns([1, 2])
    with sc1:
        st.markdown('<p class="section-header">🎬 Active Scenario</p>',
                    unsafe_allow_html=True)
        st.session_state.scenario = st.selectbox(
            "Scenario",
            list(SCENARIO_REGISTRY.keys()),
            index=list(SCENARIO_REGISTRY.keys()).index(st.session_state.scenario),
            format_func=lambda x: f"{SCENARIO_EMOJI[x]} {x}",
        )
        st.session_state.scenario_mag = st.slider(
            "Current magnitude (pu)", 0.1, 10.0, st.session_state.scenario_mag, 0.1
        )
        if st.session_state.scenario == "Transformer Inrush":
            st.session_state.scenario_h2 = st.slider("2nd harmonic ratio (H2/H1)",
                                                     0.05, 0.60,
                                                     st.session_state.scenario_h2, 0.01)
        elif st.session_state.scenario == "External Fault (Through)":
            st.session_state.scenario_cterr = st.slider("CT measurement error",
                                                        0.01, 0.20,
                                                        st.session_state.scenario_cterr, 0.005)
        elif st.session_state.scenario == "CT Saturation":
            st.session_state.scenario_satf = st.slider("CT saturation factor",
                                                       0.10, 0.80,
                                                       st.session_state.scenario_satf, 0.05)

    I1, I2, h2, h5 = get_scenario_currents()
    result = relay.evaluate(I1, I2, h2, h5)

    expected = SCENARIO_EXPECTED[st.session_state.scenario]
    actual = ("BLOCKED" if result["harmonic_blocked"]
              else ("TRIP" if result["tripped"] else "RESTRAIN"))
    matches = (expected == actual)

    with sc2:
        st.markdown('<p class="section-header">⚡ Result</p>',
                    unsafe_allow_html=True)
        if result["harmonic_blocked"]:
            st.markdown('<div class="blocked-badge">🟠 BLOCKED</div>',
                        unsafe_allow_html=True)
        elif result["tripped"]:
            st.markdown('<div class="trip-badge">⚠️ TRIP</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="no-trip-badge">✅ RESTRAIN</div>',
                        unsafe_allow_html=True)

        st.markdown(f"<br>**Expected:** `{expected}` &nbsp;&nbsp;|&nbsp;&nbsp; "
                    f"**Actual:** `{actual}` &nbsp; "
                    f"{'✅ MATCH' if matches else '❌ MISMATCH'}",
                    unsafe_allow_html=True)
        st.markdown(f"**Reason:** {result['reason']}")

    # Metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("I₁ (pu)", f"{I1:.3f}")
    m2.metric("I₂ (pu)", f"{I2:.3f}")
    m3.metric("Idiff (pu)", f"{result['idiff']:.3f}")
    m4.metric("Ibias (pu)", f"{result['ibias']:.3f}")
    m5.metric("Threshold (pu)", f"{result['threshold']:.3f}")

    # Operating-point plot
    fig = make_characteristic_plot(relay, result, st.session_state.oem_key,
                                    title_suffix=f" — {st.session_state.scenario}")
    st.plotly_chart(fig, use_container_width=True)

    # ── All scenarios summary table
    st.markdown('<p class="section-header">📊 All Scenarios — Validation Matrix</p>',
                unsafe_allow_html=True)

    rows = []
    for sc_name, sc_fn in SCENARIO_REGISTRY.items():
        if sc_name == "Transformer Inrush":
            kwargs = dict(magnitude=5.0, h2_ratio=0.35)
        elif sc_name == "External Fault (Through)":
            kwargs = dict(magnitude=3.0, ct_error=0.05)
        elif sc_name == "CT Saturation":
            kwargs = dict(magnitude=4.0, sat_factor=0.20)
        elif sc_name == "Internal Fault":
            kwargs = dict(magnitude=2.5)
        else:
            kwargs = dict(magnitude=1.0)
        _I1, _I2, _h2, _h5 = sc_fn(**kwargs)
        _r = relay.evaluate(_I1, _I2, _h2, _h5)
        _actual = ("BLOCKED" if _r["harmonic_blocked"]
                   else ("TRIP" if _r["tripped"] else "RESTRAIN"))
        _exp = SCENARIO_EXPECTED[sc_name]
        match = "✅" if _exp == _actual else "❌"
        rows.append({
            "Scenario": f"{SCENARIO_EMOJI[sc_name]} {sc_name}",
            "I₁ (pu)": f"{_I1:.2f}",
            "I₂ (pu)": f"{_I2:.2f}",
            "Idiff (pu)": f"{_r['idiff']:.3f}",
            "Ibias (pu)": f"{_r['ibias']:.3f}",
            "Threshold (pu)": f"{_r['threshold']:.3f}",
            "Expected": _exp,
            "Actual": _actual,
            "Match": match,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE 5 — TIME-DOMAIN SIMULATION
# ═══════════════════════════════════════════════════════════════════
elif page == "5️⃣ Time-Domain Simulation":
    st.markdown("### Step 5 — Time-Domain Simulation")
    st.markdown("Realistic waveform-based simulation: current samples → sliding RMS → "
                "Idiff(t)/Ibias(t)/Trip signal evolution.")

    relay = build_active_relay()

    cs1, cs2 = st.columns([1, 2])
    with cs1:
        st.markdown('<p class="section-header">⚙ Simulation Settings</p>',
                    unsafe_allow_html=True)
        sim_scenario = st.selectbox(
            "Scenario",
            list(SCENARIO_REGISTRY.keys()),
            index=list(SCENARIO_REGISTRY.keys()).index(st.session_state.scenario),
            format_func=lambda x: f"{SCENARIO_EMOJI[x]} {x}",
            key="sim_scenario_sel",
        )
        sim_mag = st.slider("Peak magnitude (pu)", 0.5, 10.0, 3.0, 0.1)
        duration_ms = st.slider("Simulation duration (ms)", 50, 500, 200, 10)
        fs = st.select_slider("Sampling frequency (Hz)",
                              options=[1000, 2000, 4000, 5000, 8000, 10000],
                              value=5000)
        freq = st.selectbox("System frequency (Hz)", [50.0, 60.0], index=0)
        h2_inrush = st.slider("Inrush 2nd harmonic ratio",
                              0.05, 0.60, 0.35, 0.01,
                              disabled=(sim_scenario != "Transformer Inrush"))
        sat_severity = st.slider("CT saturation severity",
                                 0.0, 1.0, 0.7, 0.05,
                                 disabled=(sim_scenario != "CT Saturation"))

    # ── Generate waveforms
    t = wg.generate_time_axis(duration_s=duration_ms / 1000.0, fs=fs)

    if sim_scenario == "Internal Fault":
        I1_wave = wg.fault_waveform(t, magnitude=sim_mag, freq=freq,
                                    fault_start=0.04, dc_offset=0.5 * sim_mag)
        I2_wave = wg.sinusoid(t, 0.05 * sim_mag, freq)  # small back-feed
    elif sim_scenario == "External Fault (Through)":
        I1_wave = wg.fault_waveform(t, magnitude=sim_mag, freq=freq,
                                    fault_start=0.04, dc_offset=0.3 * sim_mag)
        # I2 mirrors I1 but slightly smaller (through-fault) and reversed polarity
        I2_wave = -wg.fault_waveform(t, magnitude=sim_mag * 0.95, freq=freq,
                                     fault_start=0.04, dc_offset=0.3 * sim_mag)
    elif sim_scenario == "Transformer Inrush":
        I1_wave = wg.inrush_waveform(t, magnitude=sim_mag, freq=freq,
                                     h2_ratio=h2_inrush)
        I2_wave = np.zeros_like(t)  # no secondary current during energization
    elif sim_scenario == "CT Saturation":
        # Both terminals see large through-fault; CT2 saturates
        I1_wave = wg.fault_waveform(t, magnitude=sim_mag, freq=freq,
                                    fault_start=0.04, dc_offset=0.5 * sim_mag)
        I2_full = -wg.fault_waveform(t, magnitude=sim_mag, freq=freq,
                                     fault_start=0.04, dc_offset=0.5 * sim_mag)
        I2_wave = wg.apply_ct_saturation(I2_full, knee_pu=1.5, severity=sat_severity)
    else:  # Normal Load
        I1_wave = wg.sinusoid(t, sim_mag, freq)
        I2_wave = -wg.sinusoid(t, sim_mag * 0.99, freq)

    # ── Compute RMS-equivalent envelopes per-cycle
    I1_rms = wg.fundamental_per_cycle(I1_wave, fs=fs, freq=freq)
    I2_rms = wg.fundamental_per_cycle(I2_wave, fs=fs, freq=freq)
    # Sign of I2 — track instantaneous polarity by sign of low-pass envelope
    # (use mean of I2_wave over one cycle as polarity indicator for through-fault)
    N = max(int(fs / freq), 4)
    I2_sign = np.sign(np.convolve(I2_wave, np.ones(N) / N, mode="same"))

    # Phase-aware Ibias/Idiff via per-cycle RMS magnitudes with proper sign
    idiff_t = np.zeros_like(t)
    ibias_t = np.zeros_like(t)
    threshold_t = np.zeros_like(t)
    h2_wave = wg.harmonic_per_cycle(I1_wave + I2_wave, harmonic=2, fs=fs,
                                    fundamental_hz=freq)

    for i in range(len(t)):
        I1_eff = I1_rms[i]
        # If I2 is opposing (through fault), use its negative magnitude for sum convention
        I2_eff = I2_sign[i] * I2_rms[i]
        idiff_t[i] = relay.calculate_idiff(I1_eff, I2_eff)
        ibias_t[i] = relay.calculate_ibias(I1_eff, I2_eff)
        threshold_t[i] = relay.slope_characteristic(ibias_t[i])

    # Trip signal — apply harmonic block + threshold cross
    trip_signal = np.zeros_like(t)
    trip_latched = False
    for i in range(len(t)):
        if trip_latched:
            trip_signal[i] = 1.0
            continue
        blocked, _ = relay.special_logic(idiff_t[i], h2_wave[i], 0.0)
        if (not blocked) and (idiff_t[i] > threshold_t[i]):
            trip_latched = True
            trip_signal[i] = 1.0

    # ── Show plot
    with cs2:
        st.markdown('<p class="section-header">📈 Time-Domain Plots</p>',
                    unsafe_allow_html=True)
        # Summary metrics
        idx_stable = int(0.7 * len(t))
        ms1, ms2, ms3, ms4 = st.columns(4)
        ms1.metric("Peak I₁ (pu)", f"{np.max(np.abs(I1_wave)):.2f}")
        ms2.metric("Peak I₂ (pu)", f"{np.max(np.abs(I2_wave)):.2f}")
        ms3.metric("Steady Idiff (pu)", f"{idiff_t[idx_stable]:.3f}")
        if trip_signal.any():
            t_trip_ms = t[np.argmax(trip_signal)] * 1000
            ms4.metric("Trip time", f"{t_trip_ms:.1f} ms",
                       delta="Operated", delta_color="inverse")
        else:
            ms4.metric("Trip time", "—", delta="No trip")

    fig_td = make_timedomain_plot(t, I1_wave, I2_wave, idiff_t, ibias_t,
                                   threshold_t, trip_signal,
                                   oem_color=OEM_COLORS[st.session_state.oem_key])
    st.plotly_chart(fig_td, use_container_width=True)

    st.markdown('<div class="tip-box">📌 Idiff(t) and Ibias(t) are computed via '
                'sliding-window DFT (one-cycle) on the time-domain waveform. '
                'The trip signal latches the first time Idiff exceeds the '
                'threshold without harmonic block.</div>',
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE 6 — OEM COMPARISON
# ═══════════════════════════════════════════════════════════════════
elif page == "6️⃣ OEM Comparison":
    st.markdown("### Step 6 — OEM Comparison")
    st.markdown("Same scenario fed to all four OEMs (with their default settings) "
                "to highlight how each one reacts.")

    sc_choice = st.selectbox(
        "Scenario to compare across OEMs",
        list(SCENARIO_REGISTRY.keys()),
        format_func=lambda x: f"{SCENARIO_EMOJI[x]} {x}",
    )
    mag = st.slider("Magnitude (pu)", 0.5, 8.0, 3.0, 0.1, key="cmp_mag")

    # Build kwargs
    kwargs = dict(magnitude=mag)
    if sc_choice == "Transformer Inrush":
        kwargs["h2_ratio"] = 0.35
    elif sc_choice == "External Fault (Through)":
        kwargs["ct_error"] = 0.05
    elif sc_choice == "CT Saturation":
        kwargs["sat_factor"] = 0.20

    I1, I2, h2, h5 = SCENARIO_REGISTRY[sc_choice](**kwargs)

    # Evaluate all OEMs
    items = []
    rows = []
    for oem_key in OEM_REGISTRY.keys():
        relay = get_relay(oem_key, default_params(oem_key))
        res = relay.evaluate(I1, I2, h2, h5)
        items.append((oem_key, relay, res))
        rows.append({
            "OEM": OEM_REGISTRY[oem_key].name,
            "Bias Method": ("max-of" if oem_key == "GE" else "average"),
            "Idiff (pu)": f"{res['idiff']:.3f}",
            "Ibias (pu)": f"{res['ibias']:.3f}",
            "Threshold (pu)": f"{res['threshold']:.3f}",
            "Margin (pu)": f"{res['margin']:+.3f}",
            "Decision": ("⚠ TRIP" if res["tripped"]
                         else ("🔶 BLOCKED" if res["harmonic_blocked"] else "✅ RESTRAIN")),
        })

    st.markdown(f"**Inputs (per-unit):** I₁ = {I1:.3f},  I₂ = {I2:.3f},  H2 = {h2:.3f}")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    fig_cmp = make_comparison_plot(items)
    st.plotly_chart(fig_cmp, use_container_width=True)

    st.markdown('<p class="section-header">🔑 Key OEM Differences</p>',
                unsafe_allow_html=True)
    feat = pd.DataFrame({
        "Feature": [
            "Idiff formula",
            "Ibias method",
            "Slope regions",
            "Breakpoints",
            "Harmonic restraint",
            "CT saturation",
        ],
        "ABB RET615/670": [
            "Vector sum on HV base",
            "Average magnitude",
            "2-3 (Sections 1/2/3)",
            "EndSection1, EndSection2",
            "2nd + 5th + waveform",
            "High-slope sections + waveform",
        ],
        "Siemens 7UT6": [
            "Vector sum compensated",
            "Average (stabilising)",
            "2 + dynamic CT-sat",
            "Breakpoint",
            "2nd + 3rd/5th OE",
            "Patented detector",
        ],
        "GE T60": [
            "I1_COMP + I2_COMP",
            "max(|I1|, |I2|)",
            "2 slopes + blend",
            "Break1, Break2",
            "Adaptive 2nd (mag + phase)",
            "max-of bias + S2 ≈ 98%",
        ],
        "MiCOM P63x": [
            "|I1 − I2| compensated",
            "Average magnitude",
            "2 slopes (K1, K2)",
            "IS2",
            "2nd per-phase",
            "High K2 + IS2",
        ],
    })
    st.dataframe(feat, hide_index=True, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE 7 — EQUATIONS REFERENCE
# ═══════════════════════════════════════════════════════════════════
elif page == "📖 Equations Reference":
    st.markdown("### Equations Reference")
    st.markdown("All equations from the Differential Protection Report.")

    eq_tabs = st.tabs(["Universal", "ABB", "Siemens", "GE T60", "MiCOM"])

    with eq_tabs[0]:
        st.markdown("#### Universal differential protection (Report § 2 & 3)")
        st.latex(r"I_{diff} = I_1 + I_2 \quad\text{(sign of }I_2\text{ reflects polarity)}")
        st.latex(r"I_{bias} = \frac{|I_1| + |I_2|}{2} \quad\text{or}\quad \max(|I_1|, |I_2|)")
        st.latex(r"\text{Trip:} \quad I_{diff} > S(I_{bias}) \cdot I_{bias} + I_{pickup}")
        st.markdown("**Dual-slope characteristic (§ 3.1):**")
        st.latex(r"I_{bias} \le I_{BP}: \quad I_{diff} > I_{pickup} + S_1 \cdot I_{bias}")
        st.latex(r"I_{bias} > I_{BP}: \quad I_{diff} > I_{pickup} + S_1 \cdot I_{BP} + S_2 \cdot (I_{bias} - I_{BP})")

    with eq_tabs[1]:
        st.markdown("#### ABB RET615 / RET670 (§ 4.1)")
        st.latex(r"I_{diff} = |I_{W1,ref} + I_{W2,ref}|")
        st.latex(r"I_{bias} = \frac{|I_{W1,ref}| + |I_{W2,ref}|}{2}")
        st.markdown("**Three-section characteristic:**")
        st.latex(r"\text{Sec 1:} \quad I_{diff} > I_{dMin}")
        st.latex(r"\text{Sec 2:} \quad I_{diff} > I_{dMin} + S_2(I_{bias} - IBP_1)")
        st.latex(r"\text{Sec 3:} \quad I_{diff} > T_{IBP_2} + S_3(I_{bias} - IBP_2)")

    with eq_tabs[2]:
        st.markdown("#### Siemens SIPROTEC 7UT6 (§ 4.2)")
        st.latex(r"I_{diff} = \left|\sum_k I_{k,comp}\right|")
        st.latex(r"I_{rest} \approx \frac{\sum_k |I_{k,comp}|}{2}")
        st.markdown("**Dual-slope + CT saturation enhancement:**")
        st.latex(r"T_{eff} = T_{base} \times k_{sat}")

    with eq_tabs[3]:
        st.markdown("#### GE Multilin T60 (§ 4.3)")
        st.latex(r"M(w) = \frac{CT_{prim}(w) \cdot V_{nom}(w)}{CT_{prim}(w_{ref}) \cdot V_{nom}(w_{ref})}")
        st.latex(r"I_{diff} = |I_{1,COMP} + I_{2,COMP}|")
        st.latex(r"I_{rest} = \max(|I_{1,COMP}|, |I_{2,COMP}|) \quad \text{(MAX-OF)}")
        st.latex(r"\text{Slope} = \frac{I_{diff}}{I_{rest}} \times 100\%")

    with eq_tabs[4]:
        st.markdown("#### Schneider/Alstom MiCOM P63x (§ 4.4)")
        st.latex(r"I_{diff} = |I_1 - I_2|")
        st.latex(r"I_{bias} = \frac{|I_1| + |I_2|}{2}")
        st.latex(r"\text{Slope 1:} \quad |I_{diff}| > k_1 |I_{bias}| + IS_1")
        st.latex(r"\text{Slope 2:} \quad |I_{diff}| > k_2 |I_{bias}| - (k_2 - k_1) IS_2 + IS_1")


# ═══════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#445566; font-size:0.8rem;">'
    '⚡ Differential Protection Simulator · OEM-accurate (ABB · Siemens · GE · MiCOM) · '
    'For engineering design and validation</p>',
    unsafe_allow_html=True,
)
