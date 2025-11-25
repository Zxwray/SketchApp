import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

def pencil_sketch_filter(image, blur_strength=21, contrast=1.0):
    """
    Mengubah gambar menjadi sketsa pensil menggunakan metode:
    1. Gaussian blur
    2. Invert
    3. Blend (color dodge) dengan handling yang lebih baik
    """
    # Konversi ke grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Normalisasi gambar untuk menghindari division by zero
    gray = gray.astype(np.float32) / 255.0
    
    # 1. Gaussian blur
    blurred = cv2.GaussianBlur(gray, (blur_strength, blur_strength), 0)
    
    # 2. Invert gambar yang sudah di-blur
    inverted = 1.0 - blurred
    
    # 3. Blend menggunakan color dodge dengan handling yang aman
    epsilon = 1e-7
    sketch = gray / (inverted + epsilon)
    
    # Normalisasi dan kontras
    sketch = np.clip(sketch * contrast, 0, 1)
    
    # Konversi kembali ke 8-bit
    sketch = (sketch * 255).astype(np.uint8)
    
    return sketch

def improved_pencil_sketch(image, blur_strength=21):
    """
    Alternatif metode sketsa yang lebih stabil
    """
    # Konversi ke grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # 1. Invert gambar asli
    inverted_gray = cv2.bitwise_not(gray)
    
    # 2. Gaussian blur pada gambar yang di-invert
    blurred = cv2.GaussianBlur(inverted_gray, (blur_strength, blur_strength), 0)
    
    # 3. Color dodge blend
    sketch = cv2.divide(gray, 255 - blurred, scale=256)
    
    return sketch

def cartoon_filter(image, sigma_color=75, edge_thickness=9):
    """
    Filter kartun yang lebih responsive dengan kontrol yang lebih baik
    """
    # Pastikan gambar dalam format BGR untuk OpenCV
    if len(image.shape) == 3:
        image_bgr = image
    else:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # Bilateral filter dengan parameter yang lebih meaningful
    filtered = cv2.bilateralFilter(
        image_bgr, 
        d=9,  # diameter tetap
        sigmaColor=sigma_color,  # ini yang bikin efek!
        sigmaSpace=75   # nilai tetap
    )
    
    # Edge detection yang lebih baik
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 7)
    
    # Adaptive threshold dengan kontrol thickness
    edges = cv2.adaptiveThreshold(
        gray_blur, 
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 
        edge_thickness,  # kontrol ketebalan edges
        2
    )
    
    # Konversi edges ke BGR untuk digabungkan
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    
    # Gabungkan dengan edges menggunakan bitwise AND
    cartoon = cv2.bitwise_and(filtered, edges_bgr)
    
    return cartoon


def main():
    st.set_page_config(
        page_title="Pencil Sketch Filter App",
        page_icon="✏️",
        layout="wide"
    )
    
    st.title("✏️ Aplikasi Pengubah Gaya Foto Menjadi Sketsa Pensil")
    st.markdown("Unggah foto Anda dan ubah menjadi sketsa pensil atau efek kartun!")
    
    # Sidebar untuk pengaturan
    st.sidebar.title("Pengaturan Filter")
    
    # Pilihan filter
    filter_type = st.sidebar.selectbox(
        "Pilih Jenis Filter:",
        ["Sketsa Pensil (Sederhana)", "Sketsa Pensil (Improved)", "Efek Kartun", "Semua Hasil"]
    )
    
    # Inisialisasi variabel untuk slider
    blur_strength = 21
    contrast = 1.0
    sigma_color = 75
    edge_thickness = 9
    
    # Tampilkan slider berdasarkan pilihan filter
    if filter_type == "Sketsa Pensil (Sederhana)":
        blur_strength = st.sidebar.slider(
            "Kekuatan Blur Sketsa:",
            min_value=3,
            max_value=51,
            value=21,
            step=2,
            help="Mengatur tingkat blur untuk efek sketsa"
        )
        
        contrast = st.sidebar.slider(
            "Kontras Sketsa:",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="Mengatur kontras hasil sketsa"
        )
        
    elif filter_type == "Sketsa Pensil (Improved)":
        blur_strength = st.sidebar.slider(
            "Kekuatan Blur Sketsa:",
            min_value=3,
            max_value=51,
            value=21,
            step=2,
            help="Mengatur tingkat blur untuk efek sketsa"
        )
        
    elif filter_type == "Efek Kartun":
        sigma_color = st.sidebar.slider(
            "Sigma Color (Kartun):",
            min_value=1,
            max_value=200,
            value=75,
            step=1,
            help="Mengatur smoothing warna - efeknya SANGAT terlihat!"
        )
        
        edge_thickness = st.sidebar.slider(
            "Ketebalan Garis (Kartun):",
            min_value=3,
            max_value=15,
            value=9,
            step=2,
            help="Mengatur ketebalan garis outline"
        )
    
    # Untuk mode "Semua Hasil", tampilkan semua slider
    elif filter_type == "Semua Hasil":
        st.sidebar.subheader("Pengaturan Sketsa")
        blur_strength = st.sidebar.slider(
            "Kekuatan Blur Sketsa:",
            min_value=3,
            max_value=51,
            value=21,
            step=2,
            help="Mengatur tingkat blur untuk efek sketsa"
        )
        
        contrast = st.sidebar.slider(
            "Kontras Sketsa:",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="Mengatur kontras hasil sketsa"
        )
        
        st.sidebar.subheader("Pengaturan Kartun")
        sigma_color = st.sidebar.slider(
            "Sigma Color (Kartun):",
            min_value=1,
            max_value=200,
            value=75,
            step=1,
            help="Mengatur smoothing warna - efeknya SANGAT terlihat!"
        )
        
        edge_thickness = st.sidebar.slider(
            "Ketebalan Garis (Kartun):",
            min_value=3,
            max_value=15,
            value=9,
            step=2,
            help="Mengatur ketebalan garis outline"
        )
    
    # Upload gambar
    uploaded_file = st.file_uploader(
        "Pilih gambar...",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Unggah gambar yang ingin diubah menjadi sketsa"
    )
    
    if uploaded_file is not None:
        # Baca gambar
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        # Konversi RGB ke BGR untuk OpenCV
        if len(image_np.shape) == 3:
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Gambar Asli")
            st.image(image, use_container_width=True)
        
        with col2:
            if filter_type == "Sketsa Pensil (Sederhana)":
                sketch_result = pencil_sketch_filter(image_bgr, blur_strength, contrast)
                st.subheader("Hasil Sketsa Pensil (Original)")
                st.image(sketch_result, use_container_width=True, clamp=True)
                
            elif filter_type == "Sketsa Pensil (Improved)":
                sketch_result = improved_pencil_sketch(image_bgr, blur_strength)
                st.subheader("Hasil Sketsa Pensil (Improved)")
                st.image(sketch_result, use_container_width=True, clamp=True)
                
            elif filter_type == "Efek Kartun":
                cartoon_result = cartoon_filter(image_bgr, sigma_color, edge_thickness)
                cartoon_rgb = cv2.cvtColor(cartoon_result, cv2.COLOR_BGR2RGB)
                st.subheader("Hasil Efek Kartun")
                st.image(cartoon_rgb, use_container_width=True)
                
            else:  # Semua hasil
                st.subheader("Perbandingan Semua Hasil")
                
                col2a, col2b = st.columns(2)
                with col2a:
                    sketch_original = pencil_sketch_filter(image_bgr, blur_strength, contrast)
                    st.image(sketch_original, caption="Sketsa Original", use_container_width=True, clamp=True)
                    
                    sketch_improved = improved_pencil_sketch(image_bgr, blur_strength)
                    st.image(sketch_improved, caption="Sketsa Improved", use_container_width=True, clamp=True)
                
                with col2b:
                    cartoon_improved = cartoon_filter(image_bgr, sigma_color, edge_thickness)
                    cartoon_improved_rgb = cv2.cvtColor(cartoon_improved, cv2.COLOR_BGR2RGB)
                    st.image(cartoon_improved_rgb, caption="Kartun Improved", use_container_width=True)
        
        # Tombol download berdasarkan filter type
        if "Sketsa Pensil (Sederhana)" in filter_type or filter_type == "Semua Hasil":
            sketch_result = pencil_sketch_filter(image_bgr, blur_strength, contrast)
            sketch_pil = Image.fromarray(sketch_result)
            buf = io.BytesIO()
            sketch_pil.save(buf, format="PNG")
            st.download_button(
                label="📥 Download Sketsa Pensil",
                data=buf.getvalue(),
                file_name="sketsa_pensil.png",
                mime="image/png"
            )
            
        if "Sketsa Pensil (Improved)" in filter_type or filter_type == "Semua Hasil":
            sketch_result = improved_pencil_sketch(image_bgr, blur_strength)
            sketch_pil = Image.fromarray(sketch_result)
            buf = io.BytesIO()
            sketch_pil.save(buf, format="PNG")
            st.download_button(
                label="📥 Download Sketsa Pensil improved",
                data=buf.getvalue(),
                file_name="sketsa_pensil.png",
                mime="image/png"
            )
        
        if "Kartun" in filter_type or filter_type == "Semua Hasil":
            cartoon_result = cartoon_filter(image_bgr, sigma_color, edge_thickness)
            cartoon_rgb = cv2.cvtColor(cartoon_result, cv2.COLOR_BGR2RGB)
            cartoon_pil = Image.fromarray(cartoon_rgb)
            buf = io.BytesIO()
            cartoon_pil.save(buf, format="PNG")
            st.download_button(
                label="📥 Download Efek Kartun",
                data=buf.getvalue(),
                file_name="efek_kartun.png",
                mime="image/png"
            )
        
        # Informasi teknikal
        with st.expander("ℹ️ Informasi Teknikal"):
            st.markdown(f"""
            **Parameter yang Sekarang Berefek:**
            
            **Untuk Kartun Improved:**
            - `Sigma Color = {sigma_color}` - Mengatur smoothing warna (efek BESAR!)
            - `Edge Thickness = {edge_thickness}` - Mengatur ketebalan garis
            

            **Tips:**
            - Untuk **Kartun**, mainkan `Sigma Color` - ini parameter paling berpengaruh!
            - Nilai `Sigma Color` 1-50 = efek halus, 50-150 = efek medium, 150+ = efek sangat kuat
            """)
    
    else:
        st.info("👆 Silakan unggah gambar untuk memulai proses konversi")

if __name__ == "__main__":
    main()