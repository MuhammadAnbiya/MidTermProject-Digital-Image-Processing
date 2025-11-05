import cv2
import numpy as np
import matplotlib.pyplot as plt

def process_fourier(image_path, cutoff_radius=30):
    # 1. Membaca gambar dan konversi ke grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Gagal memuat gambar dari {image_path}")
        return

    # 2. Menerapkan Fourier Transform
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f) # Geser DC component ke tengah
    
    rows, cols = img.shape
    crow, ccol = rows // 2 , cols // 2
    
    # 3. Membuat High-Pass Filter (HPF) untuk Sharpening
    # HPF memblokir frekuensi rendah (area mulus/warna dasar)
    # dan membiarkan frekuensi tinggi (tepi/detail/noise).
    mask = np.ones((rows, cols), np.uint8) # Mulai dengan semua 1 (membiarkan semua)
    
    # Buat lingkaran hitam di tengah (Low-Pass filter)
    # Memblokir frekuensi rendah (area mulus)
    mask[crow-cutoff_radius:crow+cutoff_radius, ccol-cutoff_radius:ccol+cutoff_radius] = 0
    
    # 4. Terapkan Filter ke spektrum
    fshift_hpf = fshift * mask
    
    # 5. Inverse Fourier Transform (kembali ke domain spasial)
    f_ishift = np.fft.ifftshift(fshift_hpf)
    img_back = np.fft.ifft2(f_ishift)
    img_hpf = np.abs(img_back)
    
    # Normalisasi hasil untuk tampilan yang benar
    img_hpf = (img_hpf - np.min(img_hpf)) / (np.max(img_hpf) - np.min(img_hpf))
    img_hpf = np.uint8(img_hpf * 255)
    
    # Menampilkan
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"Fourier Transform - HPF (Cutoff: {cutoff_radius})", fontsize=14)

    axes[0].imshow(img, cmap='gray')
    axes[0].set_title("Original (Grayscale)")
    
    axes[1].imshow(img_hpf, cmap='gray')
    axes[1].set_title("Hasil Sharpening (HPF)")
    
    plt.show()
    cv2.imwrite(f"hasil_fourier_{cutoff_radius}.jpg", img_hpf)


if __name__ == "__main__":
    image_to_test = "placeholder.jpg"
    # Uji dengan radius cutoff yang berbeda
    process_fourier(image_to_test, cutoff_radius=20)
    process_fourier(image_to_test, cutoff_radius=40)