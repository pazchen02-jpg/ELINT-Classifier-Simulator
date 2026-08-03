import numpy as np

class SignalClassifier:
    def __init__(self, iq_data, sample_rate):
        self.iq_data = iq_data
        self.sample_rate = sample_rate
        
        # משתנים שישמרו את המדדים שנחשב
        self.papr_db = None
        self.bandwidth_hz = None
        self.is_continuous = None
        
    def calculate_papr(self):
        """
        מחשב את היחס בין עוצמת השיא לעוצמה הממוצעת (PAPR).
        משמש לזיהוי האם האות רציף (חוסם/רדיו) או פולסי (מכ"ם).
        """
        amplitude = np.abs(self.iq_data)
        peak_power = np.max(amplitude**2)
        mean_power = np.mean(amplitude**2)
        
        # הגנה מפני חלוקה באפס
        if mean_power == 0:
            return 0.0
            
        papr_linear = peak_power / mean_power
        self.papr_db = 10 * np.log10(papr_linear)
        
        # קביעת רציפות: אות פולסי מאופיין בפיקים גבוהים ביחס לממוצע (PAPR גבוה)
        # נגדיר סף ראשוני של 5 dB (ניתן לכיוונון בהמשך)
        self.is_continuous = self.papr_db < 5.0
        return self.papr_db
    
    def estimate_bandwidth_10db(self):
        """
        מחשב את רוחב הפס של האות לפי שיטת ירידה של 10dB מהשיא בספקטרום
        """
        N = len(self.iq_data)
        # 1. מעבר למישור התדר (FFT) וחישוב עוצמת הספקטרום (PSD)
        fft_data = np.fft.fft(self.iq_data)
        fft_shifted = np.fft.fftshift(fft_data)
        psd = np.abs(fft_shifted)**2
        psd_db = 10 * np.log10(psd + 1e-12) # תוספת קטנה למניעת log(0)
        
        # 2. מציאת עוצמת השיא והסף (10dB מתחתיה)
        peak_val = np.max(psd_db)
        threshold_db = peak_val - 10.0
        
        # 3. מציאת האינדקסים שעוברים את הסף
        indices_above_threshold = np.where(psd_db > threshold_db)[0]
        
        if len(indices_above_threshold) > 0:
            idx_start = indices_above_threshold[0]
            idx_end = indices_above_threshold[-1]
            
            # תרגום אינדקסים לרוחב פס בהרץ לפי קצב הדגימה
            bins_width = idx_end - idx_start
            self.bandwidth_hz = (bins_width / N) * self.sample_rate
        else:
            self.bandwidth_hz = 0.0
            
        return self.bandwidth_hz
    
    def classify(self):
        """
        מריץ את עץ ההחלטות על סמך המדדים ומחזיר את האבחנה הסופית
        """
        # הרצת החישובים
        self.calculate_papr()
        self.estimate_bandwidth_10db()
        # 1. חילוץ הפאזה
        phase = np.angle(self.iq_data)

       # נפתח את הפאזה ונחשב תדר רגעי
        inst_freq = np.diff(np.unwrap(phase))

        # נחשב את קצב שינוי התדר (נגזרת שנייה)
        freq_derivative = np.diff(inst_freq)

        # נבדוק את השונות של קצב שינוי התדר (בדיקת יציבות השינוי)
        # באות ליניארי השונות של הנגזרת תהיה קטנה מאוד
        freq_variance = np.var(freq_derivative)

        # נגדיר סף המזהה האם יש כאן שינוי תדר ליניארי מאורגן (Chirp)
        # אם השונות קטנה מסף מסוים, זה סימן לצי'רפ אמיתי ולא לרעש אקראי
        is_chirp = freq_variance < 0.5  # סף ראשוני שניתן לכיול
        
        # --- זיהוי BPSK מבוסס פאזה רגעית בלבד ---
        # אות BPSK מתאפיין בקפיצות חדות של פאזה, אך בין לבין הפאזה שלו נשארת קבועה 
        # (או על 0 או על pi). לכן השונות של התדר הרגעי (קצב שינוי הפאזה)
        # תהיה קרובה מאוד לאפס ברוב הזמן, למעט רגעי הקפיצה.
        # בנוסף, נחשב את השונות של הפאזה עצמה כדי לוודא שיש בה שינויים אך הם מוגדרים.
        phase_variance = np.var(phase)
        # לוגיקת עץ ההחלטות
        
        if self.is_continuous:
            # אות רציף ורחב פס (תופס חלק משמעותי מרוחב הפס הנמדד, נניח מעל 30%)
            if self.bandwidth_hz > (self.sample_rate * 0.3):
                classification = "Barrage Jammer"

            elif 50e3 <= self.bandwidth_hz <= 300e3:
                # אם רוחב הפס הנמדד הוא צר ובטווח של רדיו FM מסחרי
                classification = "FM Radio"

            elif phase_variance > 0.1 and np.var(inst_freq) < 1.5:
                # באות BPSK יש שונות פאזה מורגשת (בגלל הקפיצות) אך התדר הרגעי יציב יחסית
                classification = "BPSK Signal"

            elif is_chirp and self.bandwidth_hz > 50e3:
                # אות רציף בעל שינוי תדר ליניארי ורוחב פס משמעותי -> Sweep Jammer!
                classification = "Sweep Jammer"

            else:
                classification = "Continuous Transmission"
        else:
            # אות פולסי - נבדוק אם הוא מתאים למכ"ם
            # בהמשך נוסיף כאן בדיקה של נגזרת התדר (Chirp Detector) לזיהוי FMCW
            if self.bandwidth_hz > 1e3: # רוחב פס מינימלי משמעותי
                classification = "FMCW Radar"
            else:
                classification = "Pulsed Interference / Unknown Burst"
                
        return {
            "classification": classification,
            "papr_db": self.papr_db,
            "bandwidth_hz": self.bandwidth_hz,
            "is_continuous": self.is_continuous
        }