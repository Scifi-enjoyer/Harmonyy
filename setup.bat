@echo off
title Cài đặt thư viện cho Audio Mixer
echo ===================================================
echo   DANG CAI DAT THU VIEN CHO PROJECT AUDIO MIXER
echo ===================================================
echo.

:: Kiểm tra xem có Python chưa
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [LOI] Khong tim thay Python! Vui long cai dat Python truoc.
    pause
    exit
)

:: Cài đặt thư viện từ requirements.txt
echo Dang tai va cai dat cac thu vien (pydub, numpy, sounddevice)...
pip install -r requirements.txt

echo.
echo ===================================================
echo [THANG CONG] Da cai dat xong cac thu vien can thiet!
echo.
echo LUU Y QUAN TRONG: 
echo Project nay can ffmpeg.exe va ffprobe.exe de chay.
echo Vui long dam bao 2 file nay dang nam cung thu muc voi file main.py.
echo ===================================================
pause