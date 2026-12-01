import os
import streamlit as st
import numpy as np
from PIL import Image
from src.segmentation import FaceSkinSegmenter
from src.pipeline import PoreAnalyzerPipeline

st.set_page_config(page_title="AI Pore Analyzer — Clinical & Research Tool", layout="wide")

st.title("AI Анализ состояния пор кожи лица")
st.markdown(
    "**Инструмент-советчик для врачей-дерматологов**, а также исследовательский комплекс для **оценки эффективности "
    "очищающих средств для кожи (натуральных и синтетических)**."
)

DEFAULT_NOSTRIL_PERCENTILE = 22

if "nostril_percentile" not in st.session_state:
    st.session_state.nostril_percentile = DEFAULT_NOSTRIL_PERCENTILE


def reset_nostril_default():
    st.session_state.nostril_percentile = DEFAULT_NOSTRIL_PERCENTILE


@st.cache_resource
def load_models(version: str = "v5"):
    segmenter = FaceSkinSegmenter("models/bisenet_face_parsing.onnx")
    analyzer = PoreAnalyzerPipeline("models/pore_resnet50.onnx")
    return segmenter, analyzer


segmenter, analyzer = load_models("v5")

# --- Боковая панель ---
st.sidebar.header("1. Режим отображения")
display_mode = st.sidebar.radio(
    "Отображать области с загрязненными порами или области с чистыми порами",
    options=list(("clogged", "clean")),
    format_func=lambda x: (
        "Области с загрязненными порами (clogged)"
        if x == "clogged"
        else "Области с чистыми порами (clean)"
    ),
    index=0,
)

st.sidebar.header("2. Сегментация кожи и исключения")
eye_dilate = st.sidebar.slider(
    "Расширение области глаз (исключение ресниц)",
    min_value=0.01,
    max_value=0.30,
    value=0.15,
    step=0.01,
)

st.sidebar.slider(
    "Чувствительность выделения ноздрей (порог темноты, %)",
    min_value=5,
    max_value=50,
    key="nostril_percentile",
    step=1,
)
st.sidebar.button("Сбросить ноздри к настройкам по умолчанию", on_click=reset_nostril_default)

st.sidebar.header("3. Параметры анализатора пор")
prob_threshold = st.sidebar.slider(
    "Порог уверенности модели",
    min_value=0.10,
    max_value=0.99,
    value=0.90,
    step=0.01,
)

patch_size = st.sidebar.select_slider(
    "Размер окна анализа (px)",
    options=list((64, 80, 96, 112, 128, 144, 160)),
    value=96,
)

min_skin_ratio = st.sidebar.slider(
    "Мин. доля чистой кожи в окне",
    min_value=0.50,
    max_value=1.00,
    value=1.00,
    step=0.05,
)

# --- Методические рекомендации ---
with st.expander("Методические рекомендации по настройке параметров", expanded=False):
    if display_mode == "clogged":
        st.markdown(
            """
            * **Порог уверенности модели:** увеличение пропускает слабые загрязнения и выделяет выраженные участки.
            * **Мин. доля чистой кожи в окне:** при наличии теней или волос увеличивайте до `1.00`.
            * **Размер окна анализа (px):** рекомендуемое значение — `96` px. При уменьшении размера окна ниже рекомендуемого модель начинает ложно срабатывать на тени на крыльях носа, например. При увеличении размера окна выше рекомендуемого вы столкнетесь с тем, что многие участки не будут обработаны из-за геометрии большого окна.
            """
        )
    else:
        st.markdown(
            """
            * **Мягкий скрининг:** уменьшайте порог уверенности модели.
            * **Анализ при наличии волос:** ставьте мин. долю чистой кожи на минимум.
            * **Строгое выделение:** максимизируйте оба параметра.
            """
        )

# --- Выбор источника изображения: готовые примеры или загрузка своего фото ---
examples_dir = "examples"
example_files = sorted([
    f for f in os.listdir(examples_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]) if os.path.exists(examples_dir) else list()

source_options = list(("Готовые примеры (демо)", "Загрузить своё фото")) if example_files else list(("Загрузить своё фото",))
source_mode = st.radio("Источник изображения:", options=source_options, horizontal=True)

image = None

if source_mode == "Готовые примеры (демо)" and example_files:
    st.caption("Выберите один из тестовых снимков, чтобы сразу оценить работу пайплайна:")
    cols_prev = st.columns(min(len(example_files), 4))
    for idx, fname in enumerate(example_files[:4]):
        with cols_prev[idx]:
            st.image(os.path.join(examples_dir, fname), caption=f"Пример {idx + 1}", use_container_width=True)

    selected_example = st.selectbox(
        "Активный пример для анализа:",
        options=example_files,
        format_func=lambda x: f"Пример {example_files.index(x) + 1} ({x})",
    )
    image = Image.open(os.path.join(examples_dir, selected_example)).convert("RGB")
else:
    uploaded_file = st.file_uploader("Загрузите фотографию лица (JPG, PNG)", type=list(("jpg", "jpeg", "png")))
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

# --- Запуск анализа ---
if image is not None:
    image_rgb = np.array(image)

    with st.spinner("Сегментация анатомических зон и анализ состояния пор..."):
        clean_skin_mask, _ = segmenter.get_clean_skin_mask(
            image_rgb,
            erosion_px=5,
            eye_dilate_ratio=eye_dilate,
            nostril_percentile=st.session_state.nostril_percentile,
        )
        overlay_rgb, stats = analyzer.analyze(
            image_rgb=image_rgb,
            skin_mask=clean_skin_mask,
            patch_size=patch_size,
            stride=max(24, patch_size // 2),
            min_skin_ratio=min_skin_ratio,
            prob_threshold=prob_threshold,
            display_mode=display_mode,
            clogged_class_idx=1,
        )

    metric_label = (
        "Доля зоны с загрязненными порами"
        if display_mode == "clogged"
        else "Доля зоны с чистыми порами"
    )
    result_caption = (
        "3. Результат: Загрязненные поры (серый тон)"
        if display_mode == "clogged"
        else "3. Результат: Чистые поры (зелёный градиент)"
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Проанализировано фрагментов", stats["patches_analyzed"])
    c2.metric(metric_label, f"{stats['target_percent']}%")
    c3.metric("Исключённые зоны", "Волосы, фон, глаза+ресницы, брови, губы, ноздри")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(image_rgb, caption="1. Исходное фото", use_container_width=True)
    with col2:
        st.image(
            clean_skin_mask,
            caption="2. Маска области анализа (глаза+ресницы, ноздри и др. исключены)",
            use_container_width=True,
        )
    with col3:
        st.image(overlay_rgb, caption=result_caption, use_container_width=True)
