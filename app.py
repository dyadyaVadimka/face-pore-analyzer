import streamlit as st
import numpy as np
from PIL import Image
from src.segmentation import FaceSkinSegmenter
from src.pipeline import PoreAnalyzerPipeline

st.set_page_config(page_title="AI Pore Mask Analyzer", layout="wide")
st.title("AI Анализ загрязненности пор кожи лица")
st.markdown(
    "Пайплайн: **BiSeNet (Face Parsing)** + **настраиваемое исключение ресниц и ноздрей** + "
    "**ResNet-50 (ONNX Runtime, F1 = 0.9254)**."
)

DEFAULT_NOSTRIL_PERCENTILE = 22

if "nostril_percentile" not in st.session_state:
    st.session_state.nostril_percentile = DEFAULT_NOSTRIL_PERCENTILE


def reset_nostril_default():
    st.session_state.nostril_percentile = DEFAULT_NOSTRIL_PERCENTILE


@st.cache_resource
def load_models(version: str = "v2"):
    segmenter = FaceSkinSegmenter("models/bisenet_face_parsing.onnx")
    analyzer = PoreAnalyzerPipeline("models/pore_resnet50.onnx")
    return segmenter, analyzer


segmenter, analyzer = load_models("v2")

st.sidebar.header("1. Сегментация кожи и исключения")
eye_dilate = st.sidebar.slider(
    "Расширение области глаз (исключение ресниц)",
    min_value=0.01,
    max_value=0.15,
    value=0.045,
    step=0.005,
)

st.sidebar.slider(
    "Чувствительность выделения ноздрей (порог темноты, %)",
    min_value=5,
    max_value=50,
    key="nostril_percentile",
    step=1,
)
st.sidebar.button("Сбросить ноздри к настройкам по умолчанию", on_click=reset_nostril_default)

st.sidebar.header("2. Параметры классификатора пор")
prob_threshold = st.sidebar.slider("Порог уверенности модели", 0.30, 0.90, 0.55, 0.05)
patch_size = st.sidebar.select_slider("Размер окна анализа (px)", options=list((64, 96, 128, 160)), value=96)
min_skin_ratio = st.sidebar.slider("Мин. доля чистой кожи в окне", 0.60, 1.00, 0.85, 0.05)
clogged_idx = st.sidebar.radio(
    "Индекс класса загрязненных пор",
    options=list((1, 0)),
    format_func=lambda x: "Класс 1 (clogged)" if x == 1 else "Класс 0 (clogged)",
    index=0,
)

uploaded_file = st.file_uploader("Загрузите фотографию лица (JPG, PNG)", type=list(("jpg", "jpeg", "png")))

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(image)

    with st.spinner("Сегментация кожи и анализ текстуры пор..."):
        clean_skin_mask, _ = segmenter.get_clean_skin_mask(
            image_rgb,
            erosion_px=5,
            eye_dilate_ratio=eye_dilate,
            nostril_percentile=st.session_state.nostril_percentile,
        )
        masks, overlays, stats = analyzer.analyze(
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

    st.subheader("Этап 1. Исходное фото и маска анализируемой кожи")
    s1, s2 = st.columns(2)
    with s1:
        st.image(image_rgb, caption="Исходное фото", use_container_width=True)
    with s2:
        st.image(clean_skin_mask, caption="Маска чистой кожи (глаза+ресницы и ноздри исключены)", use_container_width=True)

    st.subheader("Этап 2. Сравнение масок загрязненности (с фильтром Гаусса vs без)")
    m1, m2 = st.columns(2)
    with m1:
        st.image(masks["gauss"], caption="Маска Вариант А: с фильтром Гаусса", use_container_width=True)
    with m2:
        st.image(masks["no_gauss"], caption="Маска Вариант Б: без фильтра Гаусса", use_container_width=True)

    st.subheader("Этап 3. Сравнение наложений на фото (Красное vs Серое / с Гауссом vs без)")
    o1, o2 = st.columns(2)
    with o1:
        st.image(overlays["red_gauss"], caption="Наложение 1: Красное + фильтр Гаусса", use_container_width=True)
        st.image(overlays["gray_gauss"], caption="Наложение 3: Серое + фильтр Гаусса", use_container_width=True)
    with o2:
        st.image(overlays["red_no_gauss"], caption="Наложение 2: Красное + без фильтра Гаусса", use_container_width=True)
        st.image(overlays["gray_no_gauss"], caption="Наложение 4: Серое + без фильтра Гаусса", use_container_width=True)
