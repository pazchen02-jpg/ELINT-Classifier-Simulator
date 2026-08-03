import numpy as np

class SignalGenerator():
    def __init__(self):
        # נתוני ערוץ ואות גולמי
        self.iq_data = None
        self.sample_rate = None
        self.duration_sec = None
        self.snr_db = None
        self.freq_offset_hz = None

        # פרמטרים ספציפיים למכ"ם FMCW
        self.sweep_bw_hz = None
        self.pri_sec = None
        self.pulse_width_sec = None

    def add_channel_effects(self):
        N = len(self.iq_data)
        t = np.arange(N) / self.sample_rate

        # 1. הוספת היסט תדר (אם קיים)
        if self.freq_offset_hz != 0:
            offset_signal = np.exp(1j * 2 * np.pi * self.freq_offset_hz * t)
            self.iq_data = self.iq_data * offset_signal

        # 2. חישוב והוספת רעש לבן (AWGN) לפי ה-SNR המבוקש
        signal_power = np.mean(np.abs(self.iq_data)**2)
        snr_linear = 10**(self.snr_db / 10)
        noise_power = signal_power / snr_linear  

        # יצירת רעש מרוכב (חלק ממשי וחלק מדומה)
        noise = np.sqrt(noise_power / 2) * (np.random.normal(0, 1, N) + 1j * np.random.normal(0, 1, N))

        # עדכון ה-iq_data הפנימי של המחלקה כדי שיכיל גם את הרעש
        self.iq_data = self.iq_data + noise
        
        return self.iq_data
    
    def generate_jamming_signal(self):
        N = int(self.sample_rate * self.duration_sec)
        # חוסם קלאסי הוא פשוט רעש אחיד על פני כל רוחב הפס המיוצר
        self.iq_data = (np.random.normal(0, 1, N) + 1j * np.random.normal(0, 1, N))

        metadata = {
            "signal_type" : "Barrage Jammer",
            "sample_rate" : self.sample_rate,
            "is_continuous" : True
        }

        return self.iq_data, metadata
    
    def generate_fmcw_radar(self):
        # מייצר אות מכ"ם FMCW פולסי (Chirp משתנה ליניארית בזמן)
        N = int(self.sample_rate * self.duration_sec)
        t = np.arange(N) / self.sample_rate
        self.iq_data = np.zeros(N, dtype=np.complex64)

        # חישוב משתני הצי'רפ
        # slope (K) = bandwidth / pulse_width
        slope = self.sweep_bw_hz / self.pulse_width_sec

        # רצים על ציר הזמן ומייצרים פולסים מחזוריים לפי ה-PRI
        for i, t_val in enumerate(t):
            t_wrapped = t_val % self.pri_sec # זמן בתוך המחזור הנוכחי

            if t_wrapped <= self.pulse_width_sec:
                # אנחנו בתוך הפולס (ON) - מייצרים Chirp ליניארי
                self.iq_data[i] = np.exp(1j * np.pi * slope * (t_wrapped**2))
            else:
                # אנחנו בין פולסים (OFF) - שקט מוחלט
                self.iq_data[i] = 0.0 + 0.01j
            
        metadata = {
            "signal_type": "FMCW Radar",
            "sample_rate": self.sample_rate,
            "is_continuous": False,
            "sweep_bandwidth": self.sweep_bw_hz
        }

        return self.iq_data, metadata
    
    def generate_fm_radio(self):
        """
        מייצר אות רדיו FM אנלוגי רציף
        אות המידע (השמע) הוא גל סינוס בתדר פנימי נמוך המאפנן את גל הנושא
        """
        N = int(self.sample_rate * self.duration_sec)
        t = np.arange(N) / self.sample_rate
        
        # הגדרת אות המידע (למשל טון של 1 kHz שמדמה קול/מוזיקה)
        f_message = 1000 # 1 kHz
        message_integral = -np.cos(2 * np.pi * f_message * t) / (2 * np.pi * f_message)
        
        # רגישות האפנון (Frequency Deviation) - נניח 75 kHz כמו ברדיו מסחרי אמיתי
        freq_deviation = 75000 
        
        # יצירת האות המאופנן (הפאזה היא האינטגרל של המידע)
        phase = 2 * np.pi * freq_deviation * message_integral
        self.iq_data = np.exp(1j * phase)
        
        metadata = {
            "signal_type": "FM Radio",
            "sample_rate": self.sample_rate,
            "is_continuous": True
        }
        return self.iq_data, metadata
    
    def generate_bpsk(self):
        """
        מייצר אות BPSK דיגיטלי.
        הפאזה קופצת ב-180 מעלות (פלוס 1 או מינוס 1) בכל החלפת ביט.
        """
        N = int(self.sample_rate * self.duration_sec)
        
        # הגדרת קצב הביטים (למשל 20,000 ביטים בשנייה - 20 kbps)
        bit_rate = 20000 
        samples_per_bit = int(self.sample_rate / bit_rate)
        num_bits = int(N / samples_per_bit) + 1
        
        # 1. יצירת ביטים אקראיים (0 או 1)
        bits = np.random.randint(0, 2, num_bits)
        
        # 2. מיפוי BPSK: ביט 1 הופך ל- 1+, ביט 0 הופך ל- 1- (בדיוק כמו הנוסחה שלך!)
        bpsk_symbols = np.where(bits == 1, 1.0, -1.0)
        
        # 3. הרחבת הסמלים לציר הזמן (Upsampling / Hold)
        iq_encoded = np.repeat(bpsk_symbols, samples_per_bit)[:N]
        
        # המרה לטיפוס קומפלקסי (כרגע הכל על ציר I, וציר Q הוא אפס)
        self.iq_data = iq_encoded.astype(complex)
        
        metadata = {
            "signal_type": "BPSK",
            "sample_rate": self.sample_rate,
            "is_continuous": True
        }
        return self.iq_data, metadata
    

    def generate_sweep_jamming(self, f_min=-400000, f_max=400000, sweep_time_sec=0.005, freq_noise_std=0.0):
        """
        מייצר אות חסימה סורק (Sweep Jammer) רציף.
        התדר משתנה ליניארית מ-f_min ל-f_max בכל מחזור סריקה (sweep_time_sec).
        """
        N = int(self.sample_rate * self.duration_sec)
        dt = 1.0 / self.sample_rate
        t = np.arange(N) * dt
        
        # 1. חישוב קצב שינוי התדר (Chirp Rate - gamma)
        delta_f = f_max - f_min
        gamma = delta_f / sweep_time_sec
        
        # 2. חישוב התדר הרגעי לכל נקודת זמן
        t_mod = t % sweep_time_sec
        f_t = f_min + gamma * t_mod
        
        # 3. הוספת רעש תדר (אם הוגדר) כדי "ללכלך" את ה-Sweep ולסגור חורים בספקטרום
        if freq_noise_std > 0:
            noise = np.random.normal(0, freq_noise_std, size=N)
            f_t += noise
        
        # 4. מעבר מתדר לפאזה מצטברת באמצעות אינטגרל נומרי
        phase = 2 * np.pi * np.cumsum(f_t) * dt
        
        # 5. יצירת האות הקומפלקסי (IQ Baseband)
        self.iq_data = np.exp(1j * phase)

        metadata = {
            "signal_type": "Sweep Jammer",
            "sample_rate": self.sample_rate,
            "is_continuous": True
        }
       
        return self.iq_data, metadata
