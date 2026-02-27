import tkinter as tk
from tkinter import filedialog, messagebox
from pydub import AudioSegment
import numpy as np
import sounddevice as sd
import threading
import os
import time

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.ticker as ticker

import config
import utils

# --- PHẦN 1: THUẬT TOÁN XỬ LÝ (DSP CORE) ---
def process_audio_data(segment, speed=1.0, bass_gain=0.0, treble_gain=0.0):
    samples = np.array(segment.get_array_of_samples())
    
    if segment.sample_width == 2:
        samples = samples.astype(np.float32) / 32768.0
    elif segment.sample_width == 4:
        samples = samples.astype(np.float32) / 2147483648.0
        
    if segment.channels == 2:
        samples = samples.reshape((-1, 2))

    orig_rate = segment.frame_rate
    target_rate = orig_rate 

    if speed != 1.0:
        target_rate = int(orig_rate / speed)
        samples = utils.resample_linear(samples, orig_rate, target_rate)

    if bass_gain > 0 or treble_gain > 0:
        samples = utils.apply_equalizer_fft(
            samples, 
            sample_rate=target_rate, 
            bass_gain_ui=bass_gain, 
            treble_gain_ui=treble_gain
        )

    final_frame_rate = 44100
    if speed != 1.0:
        final_frame_rate = int(target_rate * speed)

    samples_int = (samples * 32767).astype(np.int16)
    processed_pydub_segment = segment._spawn(samples_int.tobytes(), overrides={
        "frame_rate": final_frame_rate
    })

    return samples, final_frame_rate, processed_pydub_segment

# --- PHẦN 2: GIAO DIỆN & QUẢN LÝ TIMELINE (GUI) ---
class AudioMixerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Multimedia Audio Mixer (Timeline Editor)")
        self.root.geometry("600x980") 
        
        self.original_audio = None      
        self.processed_pydub_segment = None 
        self.audio_data = None          
        self.fs = 44100                 
        
        self.playback_stream = None
        self.current_frame = 0
        self.is_playing = False
        self.playhead_job = None
        self.is_processing = False 
        
        self.total_seconds = 0
        self.total_time_str = "00:00.00"

        self.timeline_segments = [] 

        tk.Label(root, text="PHÒNG THU ÂM & MIX NHẠC", font=("Arial", 16, "bold"), fg="#D32F2F").pack(pady=5)

        self.btn_load = tk.Button(root, text="📂 1. Chọn File Nhạc Gốc", command=self.load_file, bg="#ddd", height=2)
        self.btn_load.pack(pady=5, fill="x", padx=50)
        self.lbl_status = tk.Label(root, text="Chưa có file", fg="red")
        self.lbl_status.pack()

        # Khu vực Sóng âm & Thời gian
        frame_waveform = tk.LabelFrame(root, text="Phân tích Sóng âm & Thời gian", padx=5, pady=5)
        frame_waveform.pack(pady=5, padx=20, fill="x")
        
        self.frame_lcd = tk.Frame(frame_waveform, bg="#0a0a0a", bd=3, relief="sunken")
        self.frame_lcd.pack(fill="x", pady=(0, 10), padx=10)
        self.frame_lcd.grid_columnconfigure(0, weight=1)
        self.frame_lcd.grid_columnconfigure(4, weight=1)

        tk.Label(self.frame_lcd, text="TIME", font=("Arial", 7, "bold"), fg="#555", bg="#0a0a0a").grid(row=0, column=1, sticky="sw", padx=5)
        self.lbl_time_curr = tk.Label(self.frame_lcd, text="00:00.00", font=("Consolas", 28, "bold"), fg="#00FF00", bg="#0a0a0a")
        self.lbl_time_curr.grid(row=0, column=2, pady=5)
        tk.Label(self.frame_lcd, text=" / ", font=("Consolas", 18, "bold"), fg="#444", bg="#0a0a0a").grid(row=0, column=3)
        self.lbl_time_total = tk.Label(self.frame_lcd, text="00:00.00", font=("Consolas", 16, "bold"), fg="#888", bg="#0a0a0a")
        self.lbl_time_total.grid(row=0, column=4, sticky="w", pady=5)

        self.fig, self.ax = plt.subplots(figsize=(6, 2.0), dpi=100) 
        self.fig.patch.set_facecolor('#f0f0f0') 
        self.ax.set_facecolor('#1e1e1e') 
        self.ax.set_yticks([]) 
        self.ax.xaxis.tick_top() 
        self.ax.spines['top'].set_color('#888') 
        self.ax.spines['bottom'].set_visible(False)
        self.ax.spines['left'].set_visible(False)
        self.ax.spines['right'].set_visible(False)
        self.ax.tick_params(axis='x', which='both', colors='#888', labelsize=8, direction='out')
        self.ax.tick_params(axis='x', which='major', length=6, width=1.5) 
        self.ax.tick_params(axis='x', which='minor', length=3, width=1)   

        self.line, = self.ax.plot([], [], color='#00d8ff', linewidth=0.5) 
        self.playhead = self.ax.axvline(x=0, color='red', linewidth=1.5) 
        self.playhead.set_visible(False)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=frame_waveform)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="x")

        # =========================================================
        # --- BẢNG ĐIỀU KHIỂN ĐÃ ĐƯỢC CHỈNH LẠI BỐ CỤC (FIX UI) ---
        # =========================================================
        frame_controls = tk.LabelFrame(root, text="Bảng thông số", padx=10, pady=5)
        frame_controls.pack(pady=5, padx=20, fill="x")

        # Tạo một frame con nằm giữa để giữ cấu trúc lưới (Grid)
        frame_center = tk.Frame(frame_controls)
        frame_center.pack(pady=5)

        # Hàng 1: Volume
        tk.Label(frame_center, text="🔊 LIVE VOLUME (%)", font=("Arial", 9, "bold"), fg="blue").grid(row=0, column=0, sticky="e", padx=10, pady=5)
        self.scale_volume = tk.Scale(frame_center, from_=0, to=150, resolution=1, orient="horizontal", length=350)
        self.scale_volume.set(50) 
        self.scale_volume.grid(row=0, column=1, sticky="w")

        # Hàng 2: Speed
        tk.Label(frame_center, text="Tốc độ (Speed):", font=("Arial", 9)).grid(row=1, column=0, sticky="e", padx=10, pady=5)
        self.scale_speed = tk.Scale(frame_center, from_=0.5, to=2.0, resolution=0.1, orient="horizontal", length=350)
        self.scale_speed.set(1.0)
        self.scale_speed.grid(row=1, column=1, sticky="w")

        # Hàng 3: Bass
        tk.Label(frame_center, text="Bass Boost:", font=("Arial", 9)).grid(row=2, column=0, sticky="e", padx=10, pady=5)
        self.scale_bass = tk.Scale(frame_center, from_=0, to=10, orient="horizontal", length=350)
        self.scale_bass.set(0)
        self.scale_bass.grid(row=2, column=1, sticky="w")

        # Hàng 4: Treble
        tk.Label(frame_center, text="Treble Boost:", font=("Arial", 9)).grid(row=3, column=0, sticky="e", padx=10, pady=5)
        self.scale_treble = tk.Scale(frame_center, from_=0, to=10, orient="horizontal", length=350)
        self.scale_treble.set(0)
        self.scale_treble.grid(row=3, column=1, sticky="w")

        # Hàng 5: Timeline
        tk.Label(frame_center, text="Quản lý đoạn:", font=("Arial", 9, "bold")).grid(row=4, column=0, sticky="e", padx=10, pady=10)
        
        frame_time = tk.Frame(frame_center)
        frame_time.grid(row=4, column=1, sticky="w", pady=10)
        
        tk.Label(frame_time, text="Từ giây:").pack(side="left")
        self.entry_start = tk.Entry(frame_time, width=8)
        self.entry_start.pack(side="left", padx=(2, 15))
        
        tk.Label(frame_time, text="Đến giây:").pack(side="left")
        self.entry_end = tk.Entry(frame_time, width=8)
        self.entry_end.pack(side="left", padx=(2, 15))
        
        self.btn_add_segment = tk.Button(frame_time, text="➕ Thêm vào Timeline", command=self.add_segment, bg="#673AB7", fg="white", font=("Arial", 8, "bold"))
        self.btn_add_segment.pack(side="left")

        # ---------------------------------------------------------

        # Danh sách các hiệu ứng đã thêm
        self.listbox_segments = tk.Listbox(frame_controls, height=4, width=70)
        self.listbox_segments.pack(pady=5)
        
        self.btn_remove_segment = tk.Button(frame_controls, text="❌ Xóa đoạn đã chọn", command=self.remove_segment)
        self.btn_remove_segment.pack()

        # Khu vực Nút chức năng chính
        frame_actions = tk.Frame(root)
        frame_actions.pack(pady=10)

        self.btn_apply = tk.Button(frame_actions, text="🛠 2. Áp dụng Tất cả", command=self.apply_effects, bg="#FF9800", fg="white", font=("Arial", 9, "bold"), width=18, height=2, state="disabled")
        self.btn_apply.grid(row=0, column=0, padx=5, pady=5)

        self.btn_play = tk.Button(frame_actions, text="▶️ 3. Phát Nhạc", command=self.play_audio, bg="#4CAF50", fg="white", font=("Arial", 9, "bold"), width=18, height=2, state="disabled")
        self.btn_play.grid(row=0, column=1, padx=5, pady=5)

        self.btn_stop = tk.Button(frame_actions, text="⏹ Dừng", command=self.stop_audio, bg="#f44336", fg="white", font=("Arial", 9, "bold"), width=18, height=2, state="disabled")
        self.btn_stop.grid(row=1, column=0, padx=5, pady=5)

        self.btn_export = tk.Button(frame_actions, text="💾 4. Xuất File", command=self.export_file, bg="#2196F3", fg="white", font=("Arial", 9, "bold"), width=18, height=2, state="disabled")
        self.btn_export.grid(row=1, column=1, padx=5, pady=5)

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    # --- CÁC HÀM QUẢN LÝ TIMELINE ---
    def add_segment(self):
        try:
            start_val = float(self.entry_start.get())
            end_val = float(self.entry_end.get())
            
            if start_val >= end_val:
                messagebox.showwarning("Lỗi", "Thời gian kết thúc phải lớn hơn thời gian bắt đầu!")
                return
                
            if self.total_seconds > 0 and end_val > self.total_seconds:
                messagebox.showwarning("Lỗi", f"Bài hát chỉ dài {self.total_seconds:.1f} giây!")
                return

            # Kiểm tra xem có bị đè lên đoạn đã tạo không
            for seg in self.timeline_segments:
                if max(start_val, seg['start']) < min(end_val, seg['end']):
                    messagebox.showwarning("Trùng lặp", f"Đoạn thời gian này bị trùng lặp với đoạn từ {seg['start']}s đến {seg['end']}s!")
                    return

            speed_val = self.scale_speed.get()
            bass_val = self.scale_bass.get()
            treble_val = self.scale_treble.get()

            segment_data = {
                'start': start_val,
                'end': end_val,
                'speed': speed_val,
                'bass': bass_val,
                'treble': treble_val
            }
            self.timeline_segments.append(segment_data)
            
            self.timeline_segments = sorted(self.timeline_segments, key=lambda x: x['start'])
            self.update_listbox()
            
        except ValueError:
            messagebox.showwarning("Lỗi", "Vui lòng nhập số giây hợp lệ!")

    def remove_segment(self):
        selected = self.listbox_segments.curselection()
        if selected:
            idx = selected[0]
            del self.timeline_segments[idx]
            self.update_listbox()

    def update_listbox(self):
        self.listbox_segments.delete(0, tk.END)
        for i, seg in enumerate(self.timeline_segments):
            text = f"[{seg['start']}s - {seg['end']}s] | Speed: {seg['speed']} | Bass: {seg['bass']} | Treble: {seg['treble']}"
            self.listbox_segments.insert(tk.END, text)

    # --- KHÓA UI ---
    def lock_ui_for_processing(self):
        self.btn_load.config(state="disabled")
        self.btn_apply.config(state="disabled")
        self.btn_play.config(state="disabled")
        self.btn_stop.config(state="disabled")
        self.btn_export.config(state="disabled")
        self.btn_add_segment.config(state="disabled")
        self.btn_remove_segment.config(state="disabled")

    def lock_ui_for_playing(self):
        self.btn_load.config(state="disabled")
        self.btn_apply.config(state="disabled")
        self.btn_play.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.btn_export.config(state="disabled")
        self.btn_add_segment.config(state="disabled")
        self.btn_remove_segment.config(state="disabled")

    def unlock_ui_idle(self):
        self.btn_load.config(state="normal")
        self.btn_apply.config(state="normal" if self.original_audio else "disabled")
        self.btn_play.config(state="normal" if self.audio_data is not None else "disabled")
        self.btn_stop.config(state="disabled")
        self.btn_export.config(state="normal" if self.processed_pydub_segment else "disabled")
        self.btn_add_segment.config(state="normal")
        self.btn_remove_segment.config(state="normal")

    # --- TIỆN ÍCH ---
    def format_time_ms(self, seconds):
        m, s = divmod(int(seconds), 60)
        ms = int((seconds - int(seconds)) * 100) 
        return f"{m:02d}:{s:02d}.{ms:02d}"

    def ruler_formatter(self, x, pos):
        m, s = divmod(int(x), 60)
        if m > 0: return f"{m}:{s:02d}"
        else: return f"{s}"

    def draw_waveform(self, audio_data, fs):
        mono_data = audio_data[:, 0] if len(audio_data.shape) > 1 else audio_data
        max_points = 3000
        factor = max(1, len(mono_data) // max_points)
        downsampled = mono_data[::factor]
        
        self.total_seconds = len(mono_data) / fs
        times = np.linspace(0, self.total_seconds, len(downsampled))
        
        self.total_time_str = self.format_time_ms(self.total_seconds)
        self.lbl_time_curr.config(text="00:00.00")
        self.lbl_time_total.config(text=self.total_time_str)
        
        self.line.set_data(times, downsampled)
        self.ax.set_xlim(0, max(times) if len(times) > 0 else 1)
        
        if self.total_seconds > 180:   
            major_interval, minor_interval = 60, 15
        elif self.total_seconds > 60:  
            major_interval, minor_interval = 30, 10
        else:                          
            major_interval, minor_interval = 15, 5

        self.ax.xaxis.set_major_locator(ticker.MultipleLocator(major_interval))
        self.ax.xaxis.set_minor_locator(ticker.MultipleLocator(minor_interval))
        self.ax.xaxis.set_major_formatter(ticker.FuncFormatter(self.ruler_formatter))
        
        max_amp = np.max(np.abs(downsampled)) if len(downsampled) > 0 else 1.0
        self.ax.set_ylim(-max_amp * 1.1, max_amp * 1.1)
        
        self.playhead.set_xdata([0, 0])
        self.playhead.set_visible(True)
        self.canvas.draw()

    def update_playhead_ui(self):
        if self.is_playing and self.audio_data is not None:
            current_time = self.current_frame / self.fs
            self.playhead.set_xdata([current_time, current_time])
            self.canvas.draw_idle() 
            current_time_str = self.format_time_ms(current_time)
            self.lbl_time_curr.config(text=current_time_str)
            self.playhead_job = self.root.after(50, self.update_playhead_ui)

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.mp3 *.wav")])
        if file_path:
            try:
                self.lbl_status.config(text="Đang tải...", fg="blue")
                self.root.update()
                
                self.original_audio = AudioSegment.from_file(file_path)
                self.stop_audio()
                self.processed_pydub_segment = None
                self.audio_data = None
                
                self.total_seconds = len(self.original_audio) / 1000.0
                
                self.timeline_segments.clear()
                self.update_listbox()
                self.entry_start.delete(0, tk.END)
                self.entry_end.delete(0, tk.END)
                
                self.playhead.set_visible(False)
                self.line.set_data([], [])
                self.canvas.draw()
                
                self.lbl_time_curr.config(text="00:00.00")
                self.lbl_time_total.config(text=self.format_time_ms(self.total_seconds))
                
                self.lbl_status.config(text=f"Đã tải: {os.path.basename(file_path)}", fg="green")
                self.unlock_ui_idle()
                
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không tải được file.\nChi tiết: {e}")

    # --- THUẬT TOÁN STITCHING ---
    def apply_effects(self):
        if not self.original_audio: return
        self.is_processing = True 
        self.stop_audio() 
        self.lock_ui_for_processing() 
        
        self.lbl_status.config(text="Đang cắt ghép và xử lý DSP (Xin chờ)...", fg="orange")
        self.root.update()

        t = threading.Thread(target=self._run_process_thread, daemon=True)
        t.start()

    def _run_process_thread(self):
        try:
            if not self.timeline_segments:
                speed = self.scale_speed.get()
                bass = self.scale_bass.get()
                treble = self.scale_treble.get()
                data, rate, segment = process_audio_data(self.original_audio, speed, bass, treble)
                self.audio_data = data
                self.fs = rate
                self.processed_pydub_segment = segment
            else:
                final_segment = AudioSegment.empty()
                current_time_ms = 0
                
                for seg in self.timeline_segments:
                    start_ms = int(seg['start'] * 1000)
                    end_ms = int(seg['end'] * 1000)
                    
                    if start_ms > current_time_ms:
                        gap_chunk = self.original_audio[current_time_ms:start_ms]
                        gap_chunk = gap_chunk.set_frame_rate(44100)
                        final_segment += gap_chunk
                        
                    chunk = self.original_audio[start_ms:end_ms]
                    _, _, processed_chunk = process_audio_data(chunk, seg['speed'], seg['bass'], seg['treble'])
                    final_segment += processed_chunk
                    
                    current_time_ms = end_ms
                    
                total_ms = len(self.original_audio)
                if current_time_ms < total_ms:
                    gap_chunk = self.original_audio[current_time_ms:total_ms]
                    gap_chunk = gap_chunk.set_frame_rate(44100)
                    final_segment += gap_chunk
                    
                self.processed_pydub_segment = final_segment
                
                samples = np.array(final_segment.get_array_of_samples())
                if final_segment.sample_width == 2:
                    samples = samples.astype(np.float32) / 32768.0
                elif final_segment.sample_width == 4:
                    samples = samples.astype(np.float32) / 2147483648.0
                if final_segment.channels == 2:
                    samples = samples.reshape((-1, 2))
                    
                self.audio_data = samples
                self.fs = 44100

            self.root.after(0, self._on_process_complete)
            
        except Exception as e:
            print(f"Lỗi thread: {e}")
            self.root.after(0, lambda: self.lbl_status.config(text="Lỗi xử lý!", fg="red"))
            self.root.after(0, self._on_process_fail)

    def _on_process_fail(self):
        self.is_processing = False
        self.unlock_ui_idle()

    def _on_process_complete(self):
        self.lbl_status.config(text="Xử lý thành công! Đang vẽ sóng âm...", fg="blue")
        self.root.update()
        self.draw_waveform(self.audio_data, self.fs)
        self.lbl_status.config(text="Sẵn sàng phát nhạc!", fg="green")
        self.is_processing = False
        self.unlock_ui_idle()

    def play_audio(self):
        if self.audio_data is None: return
        self.stop_audio()
        self.current_frame = 0
        self.is_playing = True
        self.lock_ui_for_playing()
        
        try:
            self.playback_stream = sd.OutputStream(
                samplerate=self.fs,
                channels=self.audio_data.shape[1] if len(self.audio_data.shape) > 1 else 1,
                callback=self.audio_callback,
                blocksize=1024
            )
            self.playback_stream.start()
            self.lbl_status.config(text="Đang phát nhạc...", fg="blue")
            self.update_playhead_ui()
            threading.Thread(target=self._keep_stream_alive, daemon=True).start()
        except Exception as e:
            messagebox.showerror("Lỗi phát", str(e))
            self.unlock_ui_idle()

    def _keep_stream_alive(self):
        while self.playback_stream and self.playback_stream.active:
            sd.sleep(100)
        if self.is_playing:
            if self.root:
                self.root.after(0, self.stop_audio)

    def audio_callback(self, outdata, frames, time, status):
        if status: print(status)
        chunk_end = self.current_frame + frames
        if chunk_end > len(self.audio_data):
            outdata[:] = 0
            raise sd.CallbackStop()
        data_slice = self.audio_data[self.current_frame:chunk_end]
        vol_percent = self.scale_volume.get()
        current_vol_multiplier = vol_percent / 100.0
        outdata[:] = data_slice * current_vol_multiplier
        self.current_frame += frames

    def export_file(self):
        if self.processed_pydub_segment is None: return
        try:
            os.makedirs(config.OUTPUT_PATH, exist_ok=True)
            timestamp = int(time.time())
            filename = f"remix_{timestamp}.mp3"
            full_path = os.path.join(config.OUTPUT_PATH, filename)
            self.lbl_status.config(text="Đang xuất file...", fg="orange")
            self.root.update()
            self.processed_pydub_segment.export(full_path, format="mp3")
            messagebox.showinfo("Thành công", f"Đã lưu file tại:\n{full_path}")
            self.lbl_status.config(text=f"Đã lưu: {filename}", fg="green")
        except Exception as e:
            messagebox.showerror("Lỗi xuất file", str(e))
            self.lbl_status.config(text="Lỗi xuất file", fg="red")

    def stop_audio(self):
        if self.playback_stream:
            self.playback_stream.stop()
            self.playback_stream.close()
            self.playback_stream = None
        self.is_playing = False
        if self.playhead_job:
            self.root.after_cancel(self.playhead_job)
            self.playhead_job = None
        self.lbl_status.config(text="Đã dừng.", fg="black")
        if not self.is_processing:
            self.unlock_ui_idle()

    def on_closing(self):
        print("Đang dọn dẹp và thoát...")
        self.stop_audio()
        self.root.destroy()
        os._exit(0)

if __name__ == "__main__":
    root = tk.Tk()
    app = AudioMixerApp(root)
    root.mainloop()