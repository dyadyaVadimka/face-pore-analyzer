import streamlit as st
import numpy as np
from PIL import Image
from src.segmentation import FaceSkinSegmenter
from src.pipeline import PoreAnalyzerPipeline

st.set_page_config(page_title="AI Pore Analyzer — Clinical & Research Tool", layout="wide")

st.title("AI Анализ состояния пор кожи лица")
st.markdown(
    "**Инструмент-советчик для врачей-дерматологов**, а также исследовательский комплекс для **оценки эффективности "
    "очищающих средств для кожи (натуральных и синтетических)**. Может использоваться специалистами и пользователями "
    "с экспертизой в дерматологии."
)

DEFAULT_NOSTRIL_PERCENTILE = 22

if "nostril_percentile" not in st.session_state:
    st.session_state.nostril_percentile = DEFAULT_NOSTRIL_PERCENTILE


def reset_nostril_default():
    st.session_state.nostril_percentile = DEFAULT_NOSTRIL_PERCENTILE


@st.cache_resource
def load_models(version: str = "v3"):
    segmenter = FaceSkinSegmenter("models/bisenet_face_parsing.onnx")
    analyzer = PoreAnalyzerPipeline("models/pore_resnet50.onnx")
    return segmenter, analyzer


segmenter, analyzer = load_models("v3")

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

# --- Методические рекомендации для дерматологов ---
with st.expander("Методические рекомендации по настройке параметров (для дерматологов и исследователей)", expanded=True):
    if display_mode == "clogged":
        st.markdown(
            """
            **Режим «Области с загрязненными порами (clogged)» (серое наложение):**
            * **Порог уверенности модели:** если увеличивать порог уверенности модели, она будет пропускать слабые загрязнения и выделять только выраженные участки.
            * **Мин. доля чистой кожи в окне:** если нет возможности убрать волосы из кадра и сделать фото без теней, увеличивайте это значение до максимума (`1.00`), чтобы исключить ложные срабатывания на границах.
            * **Размер окна анализа (px):** рекомендуемое значение — **`96` px**, но вы можете подбирать и увеличивать его, если видите ложные срабатывания на неоднородной текстуре кожи.
            """
        )
    else:
        st.markdown(
            """
            **Режим «Области с чистыми порами (clean)» (зелёный градиент — чем более непрозрачный зелёный, тем чище кожа):**
            * **Мягкий скрининг (не замечать слабые загрязнения):** уменьшайте **«Порог уверенности модели»** до минимума, если хотите, чтобы модель не реагировала на слабые загрязнения.
            * **Анализ при наличии волос в кадре:** ставьте **«Мин. доля чистой кожи в окне»** на минимум, чтобы модель оценивала кожу даже через свисающие пряди волос.
            * **Строгое выделение эталонно чистой кожи:** если хотите увидеть только те области, в которых кожа гарантированно чистая, ставьте на максимум оба параметра — **«Порог уверенности модели»** и **«Мин. доля чистой кожи в окне»**.
            """
        )

uploaded_file = st.file_uploader("Загрузите фотографию лица (JPG, PNG)", type=list(("jpg", "jpeg", "png")))

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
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
        "Результат: Наложение загрязненных пор (серый тон)"
        if display_mode == "clogged"
        else "Результат: Наложение чистых пор (зелёный градиент: выше непрозрачность = чище кожа)"
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Проанализировано фрагментов", stats["patches_analyzed"])
    c2.metric(metric_label, f"{stats['target_percent']}%")
    c3.metric("Исключённые зоны", "Волосы, фон, глаза+ресницы, брови, губы, ноздри")

    col1, col2 = st.columns(2)
    with col1:
        st.image(image_rgb, caption="Исходное фото", use_container_width=True)
    with col2:
        st.image(overlay_rgb, caption=result_caption, use_container_width=True)
