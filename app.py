import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ייבוא המחלקות שכתבנו בקבצים הקודמים
from signal_generator import SignalGenerator
from signal_classifier import SignalClassifier

# הגדרת תצורת דף רחבה ב-Streamlit
st.set_page_config(layout="wide", page_title="ELINT Classifier & Simulator")

st.title("🔍 ELINT Signal Classifier & Simulator")
st.subheader("RF ")
st.write("---")

# --- תפריט צד: השליטה בסימולטור ---
st.sidebar.header("⚙️ settings")

# בחירת סוג האות לייצור
signal_choice = st.sidebar.selectbox(
    "create a signal",
    ("Barrage Jammer", "Sweep Jammer", "FMCW Radar", "FM Radio", "BPSK")
)

# הגדרות ערוץ כלליות
sample_rate = st.sidebar.number_input("Sample Rate[Hz]:", min_value=100000, max_value=10000000, value=2000000, step=100000)
duration = st.sidebar.slider("duration(sec):", min_value=0.01, max_value=0.5, value=0.1, step=0.01)
snr_db = st.sidebar.slider("(SNR) [dB]:", min_value=-10, max_value=30, value=15, step=1)
freq_offset = st.sidebar.slider("(Frequency Offset) [Hz]:", min_value=-50000, max_value=50000, value=0, step=1000)

# הגדרות ספציפיות למכ"ם (יופיעו רק אם נבחר מכ"ם)
sweep_bw = 0
if signal_choice == "FMCW Radar":
    st.sidebar.subheader("🎯Radar settings")
    sweep_bw = st.sidebar.number_input("Sweep[Hz]:", min_value=10000, max_value=2000000, value=500000, step=50000)
    pulse_width = st.sidebar.slider("Pulse Width [sec]:", min_value=0.001, max_value=0.05, value=0.01, step=0.001)
    pri = st.sidebar.slider("PRI [sec]:", min_value=0.01, max_value=0.1, value=0.03, step=0.005)
# --- הפעלת הסימולציה והניתוח בלחיצת כפתור ---
if st.sidebar.button("signal createion 🚀", use_container_width=True):
    # 1. אתחול מחולל האותות והזנת הפרמטרים
    gen = SignalGenerator()
    gen.sample_rate = sample_rate
    gen.duration_sec = duration
    gen.snr_db = snr_db
    gen.freq_offset_hz = freq_offset

    # 2. יצירת האות הנבחר
    if signal_choice == "Barrage Jammer":
        iq_raw, metadata = gen.generate_jamming_signal()
    
    elif signal_choice == "FM Radio":
        iq_raw, metadata = gen.generate_fm_radio()
    
    elif signal_choice == "BPSK":
        iq_raw, metadata = gen.generate_bpsk()

    elif signal_choice == "Sweep Jammer":
        iq_raw, metadata = gen.generate_sweep_jamming(f_min=-400000, f_max=400000, sweep_time_sec=0.005)
    else:
        gen.sweep_bw_hz = sweep_bw
        gen.pulse_width_sec = pulse_width
        gen.pri_sec = pri
        iq_raw, metadata = gen.generate_fmcw_radar()
    
    # 3. הזרקת השפעות ערוץ (רעש והיסט תדר)
    iq_noisy = gen.add_channel_effects()
    
    # 4. העברת האות למסווג האותות ה"עיוור"
    classifier = SignalClassifier(iq_noisy, sample_rate)
    results = classifier.classify()

    # --- הצגת מדדי הפלט על המסך ---
    st.subheader("📊System Results (Classifier Metrics)")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("classification", results["classification"])
    col2.metric("bandwidth", f"{results['bandwidth_hz']/1e3:.2f} kHz")
    col3.metric("PAPR", f"{results['papr_db']:.2f} dB")
    col4.metric("Signal ID", "Continuous" if results["is_continuous"] else "Pulsed")

    st.write("---")
    st.subheader("📈Signal Visualization)")

    # --- יצירת גרפים ב-Matplotlib ---
    col_graph1, col_graph2 = st.columns(2)

    with col_graph1:
        st.write("📊 Signal in Time Domain (Power Envelope)")
        fig_time, ax_time = plt.subplots(figsize=(6, 4))
        
        # 1. מציגים את כל האות כדי לראות את מבנה הפולסים / TDMA Slots
        # (אם האות ארוך מדי, אפשר להגביל למשל ל-200,000 דגימות, אבל לא ל-5000)
        display_samples = len(iq_noisy) 
        
        # 2. חישוב ציר הזמן במילשניות
        t_axis = (np.arange(display_samples) / sample_rate) * 1000
        
        # 3. חישוב הספק האות (Power Envelope = |IQ|^2)
        power_envelope = np.abs(iq_noisy[:display_samples])**2
        
        # שרטוט הספק האות בזמן
        ax_time.plot(t_axis, power_envelope, color='cyan', linewidth=1, label='Power Envelope')
        
        ax_time.set_xlabel("Time [ms]")
        ax_time.set_ylabel("Power (Linear)")
        ax_time.grid(True, alpha=0.3)
        
        # התאמת גבולות ציר ה-X למשך האות האמיתי
        ax_time.set_xlim(0, t_axis[-1])
        
        st.pyplot(fig_time)

    with col_graph2:
        st.write("Spectrum Domain (Power Spectral Density)")
        fig_freq, ax_freq = plt.subplots(figsize=(6, 4))
        
        # חישוב FFT מוגדל לצורך הצגת גרף הספקטרום
        fft_data = np.fft.fftshift(np.fft.fft(iq_noisy))
        freq_axis = np.fft.fftshift(np.fft.fftfreq(len(iq_noisy), 1/sample_rate))
        psd = np.abs(fft_data)**2
        psd_db = 10 * np.log10(psd + 1e-12)
        
        ax_freq.plot(freq_axis / 1e3, psd_db, color='magenta')
        ax_freq.set_xlabel("Frequency [kHz]")
        ax_freq.set_ylabel("Power [dB]")
        ax_freq.grid(True, alpha=0.3)
        st.pyplot(fig_freq)

else:
    st.info("Please pick settings and press 'create signal' to run the simulation.")