import os

# Đường dẫn thư mục
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = "After_Adjustment"
OUTPUT_PATH = os.path.join(BASE_DIR, OUTPUT_FOLDER)
os.makedirs(OUTPUT_PATH, exist_ok=True)

# --- THÔNG SỐ ÂM THANH MẶC ĐỊNH ---
DEFAULT_SAMPLE_RATE = 44100

# --- THÔNG SỐ TOÁN HỌC CHO THUẬT TOÁN DSP (utils_dsp.py) ---
# Tần số cắt (Cut-off Frequencies) tính bằng Hz
BASS_CUTOFF_HZ = 200     # Dưới 200Hz tính là Bass
TREBLE_CUTOFF_HZ = 3000  # Trên 3000Hz tính là Treble

# Hệ số khuếch đại cho bộ lọc FFT
GAIN_MULTIPLIER = 0.5    # Dùng để scale giá trị slider (0-10) vào hệ số toán học