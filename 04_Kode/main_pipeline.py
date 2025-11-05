import cv2
import numpy as np
import os
import glob
from matplotlib import pyplot as plt

# --- KONFIGURASI PARAMETER GLOBAL (BISA DIUBAH SETELAH FEEDBACK ORANG B) ---
# Berdasarkan eksperimen test_median.py
MEDIAN_KERNEL_SIZE = 5 # Harus ganjil (3, 5, atau 7)

# Berdasarkan eksperimen test_clahe.py
CLAHE_CLIP_LIMIT = 4.0
CLAHE_TILE_SIZE = (8, 8)

# Berdasarkan eksperimen test_fourier.py
FOURIER_CUTOFF_RADIUS = 30 # Radius untuk High-Pass Filter (Sharpening)


# --- FUNGSI UTAMA PIPELINE ---

def apply_fourier_sharpening(img_gray, cutoff_radius):
    """
    Menerapkan High-Pass Filter (HPF) di domain frekuensi untuk mempertajam gambar.
    """
    # 1. Transformasi Fourier
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f) 
    
    rows, cols = img_gray.shape
    crow, ccol = rows // 2 , cols // 2
    
    # 2. Membuat Mask HPF
    # HPF memblokir frekuensi rendah di tengah (area mulus)
    mask = np.ones((rows, cols), np.uint8) 
    # Buat lingkaran hitam di tengah
    mask[crow-cutoff_radius:crow+cutoff_radius, ccol-cutoff_radius:ccol+cutoff_radius] = 0
    
    # 3. Menerapkan Filter
    fshift_hpf = fshift * mask
    
    # 4. Inverse Fourier Transform (kembali ke domain spasial)
    f_ishift = np.fft.ifftshift(fshift_hpf)
    img_back = np.fft.ifft2(f_ishift)
    img_hpf = np.abs(img_back)
    
    # Normalisasi untuk mengembalikan nilai piksel 0-255
    img_hpf = (img_hpf - np.min(img_hpf)) / (np.max(img_hpf) - np.min(img_hpf))
    return np.uint8(img_hpf * 255)


def process_enhancement_pipeline(input_path, output_dir, filename):
    """
    Menjalankan urutan pemrosesan: Median -> CLAHE -> Sharpening.
    """
    
    # 1. Baca Gambar
    img = cv2.imread(input_path)
    if img is None:
        print(f"[SKIP] Gagal memuat {input_path}")
        return

    # --- TAHAP 1: NOISE REDUCTION (Median Filter) ---
    img_denoised = cv2.medianBlur(img, MEDIAN_KERNEL_SIZE)
    print(f"[{filename}] Median Filter {MEDIAN_KERNEL_SIZE}x{MEDIAN_KERNEL_SIZE} Applied.")

    # --- TAHAP 2: CONTRAST ENHANCEMENT (CLAHE) ---
    
    # Konversi ke LAB Color Space
    lab = cv2.cvtColor(img_denoised, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0] # Ambil channel L (Luminance)
    
    # Terapkan CLAHE pada channel L
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE)
    l_clahe = clahe.apply(l_channel)
    
    # Gabungkan channel L yang sudah di-CLAHE kembali ke gambar
    lab[:, :, 0] = l_clahe
    img_clahe_applied = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    print(f"[{filename}] CLAHE (Limit {CLAHE_CLIP_LIMIT}) Applied.")

    # --- TAHAP 3: SHARPENING (Fourier Transform HPF) ---
    
    # Konversi ke Grayscale untuk Fourier
    img_gray = cv2.cvtColor(img_clahe_applied, cv2.COLOR_BGR2GRAY)
    
    # Menerapkan Sharpening
    img_sharpened_gray = apply_fourier_sharpening(img_gray, FOURIER_CUTOFF_RADIUS)
    
    # Gabungkan kembali Sharpened Grayscale (untuk demonstrasi efek)
    # Catatan: Dalam proyek nyata, sharpening sering dilakukan di channel L/V/Y.
    # Namun, karena ini adalah demo, kita tunjukkan efeknya pada Grayscale.
    img_final_bgr = cv2.cvtColor(img_sharpened_gray, cv2.COLOR_GRAY2BGR)
    print(f"[{filename}] Fourier Sharpening (Cutoff {FOURIER_CUTOFF_RADIUS}) Applied.")


    # --- TAHAP 4: PENYIMPANAN HASIL AKHIR ---
    output_filename = f"FINAL_{filename}"
    output_path = os.path.join(output_dir, output_filename)
    cv2.imwrite(output_path, img_final_bgr)
    print(f"-> Selesai! Disimpan di {output_path}")


# --- MAIN EXECUTION ---
if __name__ == "__main__":
    
    # Tentukan path relatif berdasarkan struktur folder Anda
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    INPUT_DIR = os.path.join(BASE_DIR, '..', '01_Data_Input_Terkurasi')
    OUTPUT_DIR = os.path.join(BASE_DIR, '..', '02_Data_Hasil_Eksperimen', '04_Pipeline_Final_Results')
    
    # Pastikan folder output ada
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Tentukan pola file input (cari semua file gambar di dalam folder terkurasi)
    # Kita cari di semua subfolder (01_High_Noise, 02_Low_Contrast, dst.)
    search_path = os.path.join(INPUT_DIR, '**', '*.png')
    image_files = glob.glob(search_path, recursive=True)
    
    if not image_files:
        print("!!! ERROR: Tidak ada file gambar (.png) ditemukan di 01_Data_Input_Terkurasi/. !!!")
        print("!!! Pastikan Orang B sudah mengisi subfolder-subfolder tersebut. !!!")
    else:
        print(f"\n--- Memulai Pipeline untuk {len(image_files)} Gambar ---")
        for file_path in image_files:
            # Ambil hanya nama file-nya
            filename = os.path.basename(file_path) 
            
            # Jalankan proses
            process_enhancement_pipeline(file_path, OUTPUT_DIR, filename)

        print("\n--- SEMUA PROSES PIPELINE SELESAI ---")