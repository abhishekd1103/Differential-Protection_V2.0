# ⚡ Differential Protection Design & Simulation

OEM-accurate transformer/line/bus differential protection design and simulation tool, built as an engineering-grade Streamlit application.

Implements relay logic for **ABB RET615/670**, **Siemens SIPROTEC 7UT6**, **GE Multilin T60**, and **Schneider/Alstom MiCOM P63x** based directly on each OEM's published equations and parameter schemas.

---

## 🎯 What this tool does

| Workflow Step | What you do |
|---|---|
| 1️⃣ **System & CT Design** | Define protected element, voltages, MVA, winding count, CT ratios, CT class, knee-point voltage, polarity |
| 2️⃣ **Relay Settings** | Pick OEM, configure protection parameters (IdMin/Slope/K1/K2/etc.), enable harmonic restraint, CT-saturation detection |
| 3️⃣ **Bias Characteristic** | Plot Idiff vs Ibias slope curve with operate/restrain shaded regions and operating-point overlay |
| 4️⃣ **Scenario Validation** | Test internal/external faults, inrush, CT saturation, normal load — verify expected vs actual decision |
| 5️⃣ **Time-Domain Simulation** | Generate realistic waveforms (DC offset, harmonics, CT clipping); watch Idiff(t)/Ibias(t)/trip signal evolve |
| 6️⃣ **OEM Comparison** | Same currents → all 4 relays → side-by-side characteristic + decision matrix |

---

## 📂 Project Structure

```
diff_protection_app/
├── main.py                          ← entry point (streamlit run main.py)
├── requirements.txt
├── README.md
│
├── core/                            ← Calculation engine
│   ├── __init__.py
│   ├── differential_engine.py       ← BaseRelay abstract class
│   ├── slope_logic.py               ← Piecewise / dual / triple / GE-blended / MiCOM slopes
│   └── harmonic_restraint.py        ← 2nd/5th harmonic blocking + DFT extraction
│
├── oem_models/                      ← OEM-specific relay implementations
│   ├── __init__.py                  ← OEM_REGISTRY (factory)
│   ├── abb.py                       ← ABB RET615/670 (3-section slope)
│   ├── siemens.py                   ← Siemens 7UT6 (dual + CT-sat factor)
│   ├── ge.py                        ← GE T60 (max-of bias, blended slope)
│   └── schneider.py                 ← MiCOM P63x (K1/K2/IS1/IS2)
│
├── simulation/                      ← Scenarios & waveforms
│   ├── __init__.py
│   ├── scenarios.py                 ← RMS scenario builders
│   ├── waveform_generator.py        ← Time-domain waveforms (inrush, fault, CT-sat)
│   └── system_model.py              ← Transformer rated I, CT ratios, knee-point estimate
│
└── ui/                              ← Streamlit UI
    ├── __init__.py
    ├── app.py                       ← Main multi-page app
    └── plotting.py                  ← Plotly chart factories (themed)
```

---

## 🚀 Running the App

### Option 1 — pip install
```bash
pip install -r requirements.txt
streamlit run main.py
```

### Option 2 — virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate              # macOS / Linux
# venv\Scripts\activate               # Windows
pip install -r requirements.txt
streamlit run main.py
```

The app will open at `http://localhost:8501`.

---

## 🧪 Sample Test Cases (Built-in)

| Scenario | Default Inputs | Expected Decision |
|---|---|---|
| **Internal Fault** | I₁ = 2.5 pu, I₂ = +0.125 pu | ⚠ **TRIP** |
| **External Fault (Through)** | I₁ = 3.0, I₂ = −2.85 (5% CT error) | ✅ **RESTRAIN** |
| **Transformer Inrush** | I₁ = 5.0, I₂ = 0, H₂ = 35% of fundamental | 🔶 **BLOCKED** (harmonic) |
| **CT Saturation** | I₁ = 4.0, I₂ = −2.4 (40% sat) | ✅ **RESTRAIN** (slope security) |
| **Normal Load** | I₁ = 1.0, I₂ = −0.99 | ✅ **RESTRAIN** |

All five run automatically on the **Step 4 → Scenario Validation** page with a pass/fail matrix.

---

## 🔌 Adding a New OEM

1. Create `oem_models/your_oem.py`:

```python
from core.differential_engine import BaseRelay
from core.slope_logic import dual_slope

class YourRelay(BaseRelay):
    name = "Your OEM Model"
    color = "#AB12CD"
    oem_tag = "YourOEM"

    PARAM_SCHEMA = [
        # (key, label, unit, min, max, default, step)
        ("Pickup", "Pickup", "pu", 0.05, 0.5, 0.20, 0.01),
        ("Slope1", "Slope 1", "%", 10, 60, 25, 1),
        ("Slope2", "Slope 2", "%", 30, 100, 60, 1),
        ("BP",     "Breakpoint", "pu", 0.5, 4.0, 1.5, 0.05),
        ("HighSet","Highset", "pu", 3, 30, 8, 0.5),
        ("H2_threshold","2nd Harmonic Threshold","frac",0.05,0.40,0.15,0.01),
    ]

    def calculate_idiff(self, I1, I2):
        return abs(I1 + I2)

    def calculate_ibias(self, I1, I2):
        return (abs(I1) + abs(I2)) / 2.0

    def slope_characteristic(self, ibias):
        p = self.params
        return dual_slope(ibias, p["Pickup"], p["Slope1"]/100, p["Slope2"]/100, p["BP"])
```

2. Register in `oem_models/__init__.py`:

```python
from oem_models.your_oem import YourRelay
OEM_REGISTRY["YourOEM"] = YourRelay
```

The UI auto-discovers and renders sliders from `PARAM_SCHEMA`.

---

## 🧩 Architecture Highlights

- **Strategy pattern**: every OEM is a subclass of `BaseRelay`. The UI doesn't know OEM internals — it just calls `relay.evaluate(I1, I2, h2)`.
- **PARAM_SCHEMA**: each OEM publishes its own UI metadata (key, label, unit, range, default, step). `app.py` renders sliders dynamically — no hardcoded UI per OEM.
- **Polarity convention**: I1, I2 are "currents into the protected zone". Positive = entering, negative = exiting. This keeps Idiff = |I1 + I2| valid for *all* OEMs (MiCOM's "I1 - I2" maps to the same physical magnitude).
- **Time-domain pipeline**: waveform → sliding 1-cycle DFT → fundamental(t) and 2nd-harmonic(t) → relay evaluator per sample → trip signal latch.
- **Session state**: settings persist across pages; user can configure the system, then jump between visualization, scenarios, and time-domain simulation without re-entering data.

---

## 📚 Engineering Reference

All equations sourced from the **Differential Protection Report** (provided as reference). Key sections:

- § 2 — Mathematical model (universal)
- § 3 — Multi-slope characteristics (dual / triple)
- § 4.1 — ABB RET615/670
- § 4.2 — Siemens SIPROTEC 7UT6
- § 4.3 — GE Multilin T60
- § 4.4 — Schneider/Alstom MiCOM P63x
- § 6 — Simulation guidelines and edge cases

The **📖 Equations Reference** page in the app renders all formulas with LaTeX.

---

## ⚠ Engineering Disclaimer

This tool implements published OEM relay logic for **engineering design and validation studies**. Final relay setting calculations and commissioning must be performed using the actual relay's manufacturer software (PCM600, DIGSI, EnerVista, MiCOM S1) with site-specific data including CT performance tests, transformer factory test reports, and tap-changer ranges.
