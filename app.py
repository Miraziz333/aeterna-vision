import streamlit as st
import requests
from PIL import Image, ImageDraw
import base64
import io

st.set_page_config(page_title="Aeterna Vision | AI Embryology", page_icon="🔬", layout="wide")

st.title("🔬 Aeterna Vision — AI Decision Support for Embryology")
st.markdown(
    "Исследовательский прототип системы поддержки принятия врачебных решений (СППВР) "
    "для автоматической сегментации внутренней клеточной массы (**ICM**) бластоцисты."
)

col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Точность (mAP@50)", "98.1%")
col_m2.metric("Precision", "100%")
col_m3.metric("Recall", "90.0%")
col_m4.metric("Скорость анализа", "14.8 мс")

st.divider()

uploaded_file = st.file_uploader(
    "Загрузите снимок бластоцисты с микроскопа (PNG, JPG)", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    with st.spinner("Нейросеть анализирует структуру эмбриона..."):
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

        api_key = st.secrets["ROBOFLOW_API_KEY"]
        domain = "serverless" + "." + "roboflow" + "." + "com"
        url = f"https://{domain}/aeterna_vision_embryo/1?api_key={api_key}"

        
        response = requests.post(
            url,
            data=img_str,
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        result = response.json()

    annotated_img = image.copy()
    draw = ImageDraw.Draw(annotated_img, "RGBA")
    predictions = result.get("predictions", [])

    for pred in predictions:
        points = [(p["x"], p["y"]) for p in pred.get("points", [])]
        if len(points) >= 3:
            draw.polygon(points, fill=(180, 230, 30, 110), outline=(180, 230, 30, 255))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Исходный снимок")
        st.image(image, use_container_width=True)
    with c2:
        st.subheader("Результат сегментации ИИ")
        st.image(annotated_img, use_container_width=True)

    st.divider()
    if predictions:
        best = max(predictions, key=lambda x: x["confidence"])
        conf = round(best["confidence"] * 100, 1)
        st.success(f"**Обнаружена внутренняя клеточная масса (ICM)** — Уверенность алгоритма: **{conf}%**")
    else:
        st.warning("Клеточная масса (ICM) не обнаружена. Проверьте четкость фокуса снимка.")

st.info(
    "⚖️ **Биоэтический стандарт (Human-in-the-Loop):** Данный алгоритм является вспомогательным "
    "исследовательским инструментом. Окончательную оценку по шкале Гарднера и клиническое решение "
    "принимает исключительно врач-эмбриолог."
)
