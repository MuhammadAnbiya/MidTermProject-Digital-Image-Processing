import cv2
import numpy as np
import matplotlib.pyplot as plt

def process_median(image_path, kernel_size):
    # 1. Membaca gambar
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Gagal memuat gambar dari {image_path}")
        return
        
    # 2. Menerapkan Median Filter
    # Kernel size harus bilangan ganjil (e.g., 3, 5, 7)
    img_filtered = cv2.medianBlur(img, kernel_size)
    
    # Menampilkan perbandingan
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"Median Filter (Kernel {kernel_size}x{kernel_size})", fontsize=14)
    
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    
    axes[1].imshow(cv2.cvtColor(img_filtered, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Hasil Filter")
    
    plt.show()
    
    # Menyimpan hasil sementara
    cv2.imwrite(f"hasil_median_{kernel_size}.jpg", img_filtered)

if __name__ == "__main__":
    # Ganti 'placeholder.jpg' dengan nama file yang disediakan Orang B nanti
    # Saat ini, gunakan gambar uji yang ada di folder yang sama.
    image_to_test = "placeholder.jpg" 
    
    # Uji dengan dua kernel berbeda untuk mendapatkan feedback dari Orang B
    process_median(image_to_test, kernel_size=3)
    process_median(image_to_test, kernel_size=5)