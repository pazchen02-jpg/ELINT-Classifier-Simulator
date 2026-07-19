# 🔍 ELINT Signal Classifier & Simulator

A real-time Digital Signal Processing (DSP) simulation and Electronic Intelligence (ELINT) classification dashboard. This application provides automated "blind" signal parametric analysis, classifying complex waveforms based on their statistical features, phase dynamics, and temporal behavior.

The system is designed to simulate tactical RF environments, inject channel degradation profiles, and visually analyze pulsed and continuous signals—making it an ideal tool for analyzing radar footprints and Time Division Multiple Access (TDMA) topologies.

---

## 🚀 Key Features

* **High-Fidelity Waveform Generation**: Synthesizes custom RF signal profiles:
  * **FMCW Radar**: Pulsed linear frequency modulation (Chirp) with adjustable sweep bandwidth, PRI, and pulse width.
  * **Barrage Jammer**: Continuous, broadband Additive White Gaussian Noise (AWGN) profile.
  * **FM Radio**: Continuous analog frequency modulation utilizing an integrated low-frequency message carrier.
  * **BPSK**: Digital Phase-Shift Keying displaying discrete 180-degree phase transitions.
* **Tactical Channel Emulator**: Models real-world RF environments via selectable Signal-to-Noise Ratio (SNR) levels and Frequency Offsets ($f_{\Delta}$).
* **Blind Feature Extraction & Decision Tree Classification**: 
  * Real-time Peak-to-Average Power Ratio (PAPR) analysis for continuous vs. pulsed signal separation.
  * Dynamic $-10\text{ dB}$ spectrum down-drop bandwidth estimation.
  * Phase unwrap and frequency derivative tracking for deterministic Chirp identification.
* **Advanced Visualization Suite**: 
  * **Time Domain (Power Envelope)**: Squaring magnitude ($|IQ|^2$) over dynamic frames to inspect pulse widths, PRI consistency, and TDMA time slots.
  * **Frequency Domain (Power Spectral Density)**: High-resolution FFT-shift mapping in dB scaling.

---

## 🛠️ Architecture & Signal Flow

[ User Parameters ] ──> [ SignalGenerator ]
│
▼ (Pure Waveform)
[ Channel Effects ] (Add AWGN & Freq Offset)
│
▼ (Degraded IQ Vector)
[ SignalClassifier ] ──> [ Parameter Extraction ]
│                          │
▼                          ▼
[ Decision Tree ]         [ Power & PSD Engine ]
│                          │
└───────────┬──────────────┘
▼
[ Streamlit UI ]

## 📦 Project Structure

* **`signal_generator.py`**: Defines the `SignalGenerator` class responsible for synthesizing analytical IQ discrete data arrays and computing linear channel noise adjustments.
* **`signal_classifier.py`**: Defines the `SignalClassifier` class containing algorithmic blocks for feature extraction (PAPR, bandwidth, phase variance, and chirp detection matrix).
* **`app.py`**: Web application controller powered by Streamlit, orchestrating simulation runs, handling UI states, and generating scientific plots via Matplotlib.

---

## ⚙️ Core Signal Equations

### 1. FMCW Chirp Generation
Inside the active pulse period ($t_{wrapped} \le \tau$), the instantaneous phase changes quadratically according to the frequency sweep rate ($K = \frac{\Delta f}{\tau}$):

$$x_{FMCW}(t) = e^{j \pi K t_{wrapped}^2}$$

### 2. Time-Domain Power Envelope
To bypass raw phase noise overlay and reveal deterministic TDMA slots and duty cycles, the time-domain UI tracks the linear power envelope:

$$P_{linear}(t) = |I(t) + jQ(t)|^2 = I(t)^2 + Q(t)^2$$

### 3. Peak-to-Average Power Ratio (PAPR)
Used as the fundamental structural divider separating continuous profiles from burst/pulsed transmissions:

$$\text{PAPR}_{\text{dB}} = 10 \log_{10} \left( \frac{\max(|x(t)|^2)}{\frac{1}{N}\sum |x(t)|^2} \right)$$

---

## 🚦 Getting Started

### Prerequisites
Make sure you have Python 3.8+ installed along with the required math and UI frameworks.

### Installation
Install the dependencies using pip:
```bash
pip install numpy streamlit matplotlib

streamlit run app.py