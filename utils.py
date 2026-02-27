"""
Thư viện chứa các thuật toán Xử lý Tín hiệu Số (DSP) tự triển khai.
1. Thuật toán Nội suy tuyến tính (Linear Interpolation) để đổi tốc độ.
2. Thuật toán Biến đổi Fourier nhanh (FFT) để lọc dải tần số (Equalizer).
"""

import numpy as np

def resample_linear(samples, orig_rate, target_rate):
    """
    Thuật toán: Nội suy tuyến tính (Linear Interpolation Resampling)
    Mục đích: Thay đổi sample rate (tốc độ phát) mà không dùng thư viện có sẵn.
    
    Toán học: 
    - Để tìm giá trị tại một điểm thời gian không nguyên (fractional index) x,
      ta lấy trung bình có trọng số của 2 điểm gần nhất: x_floor và x_ceil.
    - Công thức: y = (1 - w) * y[floor] + w * y[ceil]
    """
    if orig_rate == target_rate:
        return samples
        
    # Tính tỷ lệ thay đổi
    ratio = target_rate / orig_rate
    new_length = int(len(samples) * ratio)
    
    # Tạo mảng chỉ số thời gian cho file mới (sẽ chứa số thập phân)
    old_indices = np.arange(new_length) / ratio
    
    # Tìm 2 điểm nguyên gần nhất bao quanh điểm thập phân
    x_floor = np.floor(old_indices).astype(int)
    x_ceil = np.minimum(x_floor + 1, len(samples) - 1)
    
    # Trọng số nội suy (phần thập phân)
    weight = old_indices - x_floor
    
    # Khớp shape nếu là âm thanh Stereo (2 kênh)
    if len(samples.shape) == 2:
        weight = weight[:, np.newaxis]
        
    # Áp dụng công thức toán học nội suy
    resampled = (1 - weight) * samples[x_floor] + weight * samples[x_ceil]
    
    return resampled.astype(samples.dtype)

def apply_equalizer_fft(samples, sample_rate, bass_gain_ui, treble_gain_ui):
    """
    Thuật toán: Biến đổi miền tần số bằng FFT (Fast Fourier Transform).
    Mục đích: Tăng/giảm Bass và Treble bằng cách nhân hệ số trực tiếp vào dải tần.
    
    Toán học:
    1. X(f) = FFT(x(t)) -> Chuyển từ miền thời gian sang miền tần số.
    2. H(f) = Ma trận hệ số khuếch đại (Gain Mask).
    3. Y(f) = X(f) * H(f) -> Lọc tần số.
    4. y(t) = IFFT(Y(f)) -> Chuyển ngược về miền thời gian.
    """
    # 1. Chuyển đổi sang miền tần số (FFT)
    # Dùng rfft (Real FFT) vì tín hiệu âm thanh là số thực, giúp tính toán nhanh gấp đôi
    X_freq = np.fft.rfft(samples, axis=0)
    
    # Tạo trục tần số (Hz) để biết bin nào là Bass, bin nào là Treble
    freqs = np.fft.rfftfreq(len(samples), d=1.0/sample_rate)
    
    # 2. Tạo ma trận Bộ lọc H(f) (Khởi tạo mặc định = 1.0, tức là giữ nguyên)
    gain_mask = np.ones_like(freqs, dtype=np.float32)
    
    # --- Áp dụng thuật toán Lọc thông thấp (Low-pass) cho Bass ---
    # Bass thường nằm dưới dải 200 Hz
    if bass_gain_ui > 0:
        bass_indices = freqs <= 200
        # Tăng hệ số amplitude tại các tần số này
        # (bass_gain_ui là số từ 0-10 trên slider, nhân 0.5 để scale vừa phải)
        gain_mask[bass_indices] += (bass_gain_ui * 0.5)
        
    # --- Áp dụng thuật toán Lọc thông cao (High-pass) cho Treble ---
    # Treble thường nằm trên dải 3000 Hz
    if treble_gain_ui > 0:
        treble_indices = freqs >= 3000
        gain_mask[treble_indices] += (treble_gain_ui * 0.5)
        
    # Khớp shape nếu là Stereo (2 kênh)
    if len(samples.shape) == 2:
        gain_mask = gain_mask[:, np.newaxis]
        
    # 3. Nhân chập ma trận (Áp dụng bộ lọc)
    Y_freq_filtered = X_freq * gain_mask
    
    # 4. Chuyển ngược lại miền thời gian (Inverse FFT)
    filtered_samples = np.fft.irfft(Y_freq_filtered, n=len(samples), axis=0)
    
    return filtered_samples.astype(samples.dtype)