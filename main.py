import tkinter as tk
from tkinter import filedialog, messagebox
from pydub import AudioSegment
import numpy as np
import sounddevice as sd
import threading
import os
import time

# --- PHẦN 1: THUẬT TOÁN XỬ LÝ (DSP CORE) ---

def process_audio_data(segment, speed=1.0, bass_gain=0.0, treble_gain=0.0):
    """
    Hàm xử lý âm thanh chính.
    Trả về: (numpy_array, sample_rate, pydub_segment)
    """
    print(f"--> Đang chạy thuật toán: Speed={speed}, Bass={bass_gain}, Treble={treble_gain}")

    # 1. XỬ LÝ TỐC ĐỘ (Resampling)
    if speed != 1.0:
        new_sample_rate = int(segment.frame_rate * speed)
        segment = segment._spawn(segment.raw_data, overrides={"frame_rate": new_sample_rate})
        segment = segment.set_frame_rate(44100)

    # 2. XỬ LÝ BASS (Low-pass Filter)
    if bass_gain != 0:
        bass_part = segment.low_pass_filter(200)
        if bass_gain > 0:
            segment = segment.overlay(bass_part + bass_gain)

    # 3. XỬ LÝ TREBLE (High-pass Filter)
    if treble_gain != 0:
        treble_part = segment.high_pass_filter(3000)
        if treble_gain > 0:
            segment = segment.overlay(treble_part + treble_gain)

    # --- CHUYỂN ĐỔI SANG DẠNG SỐ ĐỂ PHÁT (NUMPY) ---
    samples = np.array(segment.get_array_of_samples())
    
    if segment.sample_width == 2: # 16 bit
        samples = samples.astype(np.float32) / 32768.0
    elif segment.sample_width == 4: # 32 bit
        samples = samples.astype(np.float32) / 2147483648.0
        
    if segment.channels == 2:
        samples = samples.reshape((-1, 2))
    
    return samples, segment.frame_rate, segment

# --- PHẦN 2: GIAO DIỆN (GUI) ---

class AudioMixerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Multimedia Audio Mixer (Full Song Export)")
        self.root.geometry("500x680")
        
        self.original_audio = None      
        self.processed_pydub_segment = None 
        self.audio_data = None          
        self.fs = 44100                 
        
        self.playback_stream = None
        self.current_frame = 0
        self.is_playing = False

        # Tiêu đề
        tk.Label(root, text="PHÒNG THU ÂM & MIX NHẠC", font=("Arial", 16, "bold"), fg="#D32F2F").pack(pady=10)

        # 1. Chọn file
        self.btn_load = tk.Button(root, text="📂 1. Chọn File Nhạc Gốc", command=self.load_file, bg="#ddd", height=2)
        self.btn_load.pack(pady=5, fill="x", padx=50)
        self.lbl_status = tk.Label(root, text="Chưa có file", fg="red")
        self.lbl_status.pack()

        # 2. Bảng điều khiển (Sliders)
        frame_controls = tk.LabelFrame(root, text="Bảng điều khiển", padx=10, pady=10)
        frame_controls.pack(pady=10, padx=20, fill="x")

        # -- Volume --
        tk.Label(frame_controls, text="🔊 LIVE VOLUME", font=("Arial", 10, "bold"), fg="blue").pack()
        self.scale_volume = tk.Scale(frame_controls, from_=0, to=150, resolution=1, orient="horizontal", length=350)
        self.scale_volume.set(50) 
        self.scale_volume.pack(pady=(0, 15))

        # -- Speed --
        tk.Label(frame_controls, text="Tốc độ (Speed) - Cần bấm 'Chỉnh sửa'").pack()
        self.scale_speed = tk.Scale(frame_controls, from_=0.5, to=2.0, resolution=0.1, orient="horizontal", length=350)
        self.scale_speed.set(1.0)
        self.scale_speed.pack()
        
        # -- Bass --
        tk.Label(frame_controls, text="Bass Boost - Cần bấm 'Chỉnh sửa'").pack()
        self.scale_bass = tk.Scale(frame_controls, from_=0, to=10, orient="horizontal", length=350)
        self.scale_bass.set(0)
        self.scale_bass.pack()

        # -- Treble --
        tk.Label(frame_controls, text="Treble Boost - Cần bấm 'Chỉnh sửa'").pack()
        self.scale_treble = tk.Scale(frame_controls, from_=0, to=10, orient="horizontal", length=350)
        self.scale_treble.set(0)
        self.scale_treble.pack()

        # 3. Khu vực 4 Nút Chức Năng
        frame_actions = tk.Frame(root)
        frame_actions.pack(pady=15)

        self.btn_apply = tk.Button(frame_actions, text="🛠 2. Chỉnh sửa\n(Full Bài)", command=self.apply_effects, bg="#FF9800", fg="white", font=("Arial", 9, "bold"), width=15, height=2, state="disabled")
        self.btn_apply.grid(row=0, column=0, padx=5, pady=5)

        self.btn_play = tk.Button(frame_actions, text="▶️ 3. Phát Nhạc\n(Play)", command=self.play_audio, bg="#4CAF50", fg="white", font=("Arial", 9, "bold"), width=15, height=2, state="disabled")
        self.btn_play.grid(row=0, column=1, padx=5, pady=5)

        self.btn_stop = tk.Button(frame_actions, text="⏹ Dừng\n(Stop)", command=self.stop_audio, bg="#f44336", fg="white", font=("Arial", 9, "bold"), width=15, height=2, state="disabled")
        self.btn_stop.grid(row=1, column=0, padx=5, pady=5)

        self.btn_export = tk.Button(frame_actions, text="💾 4. Xuất File\n(.mp3)", command=self.export_file, bg="#2196F3", fg="white", font=("Arial", 9, "bold"), width=15, height=2, state="disabled")
        self.btn_export.grid(row=1, column=1, padx=5, pady=5)

        tk.Label(root, text="Folder xuất file: ./After_Adjustment", font=("Arial", 8, "italic")).pack(side="bottom", pady=5)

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
                
                self.lbl_status.config(text=f"Đã tải: {os.path.basename(file_path)}", fg="green")
                self.btn_apply.config(state="normal")
                self.btn_play.config(state="disabled")
                self.btn_export.config(state="disabled")
                
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không tải được file.\nChi tiết: {e}")

    # --- CHỨC NĂNG 2: CHỈNH SỬA (FULL BÀI) ---
    def apply_effects(self):
        if not self.original_audio: return
        
        self.stop_audio()
        self.lbl_status.config(text="Đang xử lý cả bài (sẽ hơi lâu)...", fg="orange")
        self.btn_apply.config(state="disabled")
        self.root.update()

        speed = self.scale_speed.get()
        bass = self.scale_bass.get()
        treble = self.scale_treble.get()

        # UPDATE: Lấy nguyên bài (Không cắt nữa)
        chunk = self.original_audio 

        t = threading.Thread(target=self._run_process_thread, args=(chunk, speed, bass, treble))
        t.start()

    def _run_process_thread(self, chunk, speed, bass, treble):
        try:
            data, rate, segment = process_audio_data(chunk, speed, bass, treble)
            
            self.audio_data = data
            self.fs = rate
            self.processed_pydub_segment = segment
            
            self.root.after(0, self._on_process_complete)
            
        except Exception as e:
            print(f"Lỗi thread: {e}")
            self.root.after(0, lambda: self.lbl_status.config(text="Lỗi xử lý!", fg="red"))
            self.root.after(0, lambda: self.btn_apply.config(state="normal"))

    def _on_process_complete(self):
        self.lbl_status.config(text="Đã xử lý xong! Sẵn sàng.", fg="green")
        self.btn_apply.config(state="normal")
        self.btn_play.config(state="normal")
        self.btn_export.config(state="normal")

    # --- CHỨC NĂNG 3: PHÁT NHẠC ---
    def play_audio(self):
        if self.audio_data is None: return
        
        self.stop_audio()
        self.current_frame = 0
        self.is_playing = True
        
        try:
            self.playback_stream = sd.OutputStream(
                samplerate=self.fs,
                channels=self.audio_data.shape[1] if len(self.audio_data.shape) > 1 else 1,
                callback=self.audio_callback,
                blocksize=1024
            )
            self.playback_stream.start()
            self.lbl_status.config(text="Đang phát nhạc...", fg="blue")
            self.btn_stop.config(state="normal")
            
            threading.Thread(target=self._keep_stream_alive).start()
            
        except Exception as e:
            messagebox.showerror("Lỗi phát", str(e))

    def _keep_stream_alive(self):
        while self.playback_stream and self.playback_stream.active:
            sd.sleep(100)
        if self.root:
            self.root.after(0, lambda: self.btn_stop.config(state="disabled"))
            self.root.after(0, lambda: self.lbl_status.config(text="Đã dừng.", fg="black"))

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

    # --- CHỨC NĂNG 4: XUẤT FILE (BỎ VOLUME) ---
    def export_file(self):
        if self.processed_pydub_segment is None: return

        try:
            output_folder = "After_Adjustment"
            os.makedirs(output_folder, exist_ok=True)
            
            timestamp = int(time.time())
            filename = f"remix_{timestamp}.mp3"
            full_path = os.path.join(output_folder, filename)

            self.lbl_status.config(text="Đang xuất file...", fg="orange")
            self.root.update()

            # UPDATE: Chỉ xuất file đã xử lý DSP, không chỉnh Volume
            # Dùng trực tiếp object processed_pydub_segment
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
        self.lbl_status.config(text="Đã dừng.", fg="black")

if __name__ == "__main__":
    root = tk.Tk()
    app = AudioMixerApp(root)
    root.mainloop()