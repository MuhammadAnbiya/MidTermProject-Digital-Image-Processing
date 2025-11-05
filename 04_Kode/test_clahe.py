import cv2
import numpy as np
import matplotlib.pyplot as plt

def process_clahe(image_path, clip_limit=2.0, tile_size=(8, 8)):
    # 1. Membaca gambar
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Gagal memuat gambar dari {image_path}")
        return
        
    # Konversi ke color space LAB (Luminance, a, b)
    # Peningkatan kontras hanya dilakukan pada channel Luminance (L)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0] # Ambil channel L (index 0)
    
    # 2. Menerapkan CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_clahe = clahe.apply(l_channel)
    
    # 3. Gabungkan channel L yang baru dengan channel a dan b yang lama
    lab[:, :, 0] = l_clahe
    img_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    # Menampilkan
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"CLAHE Enhancement (Clip Limit: {clip_limit})", fontsize=14)

    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    
    axes[1].imshow(cv2.cvtColor(img_clahe, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Hasil CLAHE")
    
    plt.show()
    cv2.imwrite(f"hasil_clahe_{clip_limit}.jpg", img_clahe)


if __name__ == "__main__":
    image_to_test = "placeholder.jpg"
    # Uji dengan dua batas klip (clip limit) berbeda
    process_clahe(image_to_test, clip_limit=2.0)
    process_clahe(image_to_test, clip_limit=4.0)