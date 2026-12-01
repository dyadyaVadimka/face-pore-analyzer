import streamlit as st
import numpy as np
from PIL import Image
from src.segmentation import FaceSkinSegmenter
from src.pipeline import PoreAnalyzerPipeline

st.set_page_config(page_title="AI Pore Mask Analyzer", layout="wide")
st.title("AI Анализ загрязненности пор кожи лица")
st.markdown(
    "Пайплайн: **BiSeNet (Face Parsing)** + **исключение ресниц и ноздрей** + "
    "**ResNet-50 (ONNX Runtime, F1 = 0.9254)**."
)


@st.cache_resource
def load_models():
    segmenter = FaceSkinSegmenter("models/bisenet_face_parsing.onnx")
    analyzer = PoreAnalyzerPipeline("models/pore_resnet50.onnx")
    return segmenter, analyzer


segmenter, analyzer = load_models()

st.sidebar.header("Параметры анализа")
prob_threshold = st.sidebar.slider("Порог уверенности модели", 0.30, 0.90, 0.55, 0.05)
patch_size = st.sidebar.select_slider("Размер окна анализа (px)", options=[64, 96, 128, 160, 224], value=96)
min_skin_ratio = st.sidebar.slider("Мин. доля чистой кожи в окне", 0.60, 1.00, 0.85, 0.05)
eye_dilate = st.sidebar.slider("Расширение зоны глаз (от ресниц)", 0.01, 0.06, 0.025, 0.005)
clogged_idx = st.sidebar.radio(
    "Индекс класса загрязненных пор",
    options=[1, 0],
    format_func=lambda x: "Класс 1 (clogged)" if x == 1 else "Класс 0 (clogged)",
    index=0
)

uploaded_file = st.file_uploader("Загрузите фотографию лица (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(image)

    with st.spinner("Сегментация кожи и анализ текстуры пор..."):
        clean_skin_mask, _ = segmenter.get_clean_skin_mask(
            image_rgb, erosion_px=5, eye_dilate_ratio=eye_dilate
        )
        gray_mask, overlay_rgb, stats = analyzer.analyze(
            image_rgb=image_rgb,
            skin_mask=clean_skin_mask,
            patch_size=patch_size,
            stride=max(24, patch_size // 2),
            min_skin_ratio=min_skin_ratio,
            prob_threshold=prob_threshold,
            clogged_class_idx=clogged_idx,
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Проанализировано фрагментов", stats["patches_analyzed"])
    c2.metric("Доля зоны с загрязненными порами", f"{stats['clogged_percent']}%")
    c3.metric("Исключённые зоны", "Волосы, фон, глаза+ресницы, брови, губы, ноздри")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.image(image_rgb, caption="1. Исходное фото", use_container_width=True)
    with col2:
        st.image(clean_skin_mask, caption="2. Маска чистой кожи (без ресниц и ноздрей)", use_container_width=True)
    with col3:
        st.image(gray_mask, caption="3. Маска загрязненности (Grayscale)", use_container_width=True)
    with col4:
        st.image(overlay_rgb, caption="4. Наложение на фото", use_container_width=True)
