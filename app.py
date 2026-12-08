import streamlit as st
import requests
from PIL import Image, ImageDraw
import base64
import io
import math
import os
from datetime import datetime

st.set_page_config(page_title="æ | ÆTERNA Vision", page_icon="🔬", layout="wide")

# Скрываем верхнюю панель Streamlit со значком GitHub и нижний футер
st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}
        .stAppDeployButton {display:none;}
    </style>
""", unsafe_allow_html=True)

# Фирменная шапка экосистемы
st.title("æ | ÆTERNA Vision")
st.caption("Единая платформа компьютерного зрения для клинической и исследовательской микроскопии")

# Вкладки модулей экосистемы
tab_embryo, tab_radio, tab_onco, tab_edu = st.tabs([
    "🧬 ÆTERNA Embryo (Активен)",
    "☢️ RadioBio (В разработке)",
    "🔬 Onco & Hema (В разработке)",
    "🎓 Edu & Smart-Microscope (В разработке)"
])

with tab_radio:
    st.info("**Модуль ÆTERNA RadioBio (Старт: Лето 2027):** Автоматический подсчет микроядер в клетках после облучения для радиобиологии и тестирования радиопротекторов.")

with tab_onco:
    st.info("**Модуль ÆTERNA Onco & Hema (План: 2028):** Морфологический анализ мазков периферической крови и гистологических срезов биопсии.")

with tab_edu:
    st.info("**Модуль ÆTERNA Edu:** Интеграция облачного ИИ с цифровыми USB-камерами школьных и университетских микроскопов.")

with tab_embryo:
    st.subheader("Модуль клинической эмбриологии — ÆTERNA Embryo v1.0")
    st.markdown("Система поддержки принятия врачебных решений (СППВР) для автоматической сегментации и морфометрии внутренней клеточной массы (**ICM**) бластоцисты.")

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Точность (mAP@50)", "98.1%")
    col_m2.metric("Precision", "100%")
    col_m3.metric("Recall", "90.0%")
    col_m4.metric("Скорость анализа", "14.8 мс")

    st.divider()

    # УКАЖИ ЗДЕСЬ ТОЧНЫЕ ИМЕНА 3 СНИМКОВ, КОТОРЫЕ ЗАГРУЗИЛ НА GITHUB:
    DEMO_FILES = {
        "Пример 1 — Отличный эмбрион (Эталон: 3AA | 3-0-0)": "имя_первого_файла.png",
        "Пример 2 — Пограничный эмбрион (Эталон: 2CB | 2-2-1)": "имя_второго_файла.png",
        "Пример 3 — Ранняя / Неопределенная стадия (Эталон: 0-3-3)": "имя_третьего_файла.png"
    

    }

    st.markdown("### 1. Выберите снимок для анализа")
    mode = st.radio(
        "Источник снимка:",
        ["Выбрать встроенный пример (Демо в 1 клик)", "Загрузить собственный снимок с микроскопа"],
        horizontal=True
    )

    image = None
    file_label = "sample.png"

    if mode == "Выбрать встроенный пример (Демо в 1 клик)":
        selected_demo = st.selectbox("Выберите тестовый кадр из открытой базы:", list(DEMO_FILES.keys()))
        demo_path = DEMO_FILES[selected_demo]
        if os.path.exists(demo_path):
            image = Image.open(demo_path).convert("RGB")
            file_label = demo_path
        else:
            st.warning(f"Файл `{demo_path}` не найден в репозитории. Проверьте точное имя файла в списке DEMO_FILES.")
    else:
        uploaded_file = st.file_uploader("Загрузите файл (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            file_label = uploaded_file.name

    if image is not None:
        with st.spinner("Нейросеть анализирует морфометрию эмбриона..."):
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

        img_area = image.width * image.height
        icm_area_pct = 0.0
        compactness = 0.0
        icm_grade_ai = "Не определено"

        for pred in predictions:
            points = [(p["x"], p["y"]) for p in pred.get("points", [])]
            if len(points) >= 3:
                draw.polygon(points, fill=(180, 230, 30, 110), outline=(180, 230, 30, 255))
                
                # Расчет площади полигона (Формула Гаусса) и периметра
                area = 0.0
                perim = 0.0
                n = len(points)
                for i in range(n):
                    x1, y1 = points[i]
                    x2, y2 = points[(i + 1) % n]
                    area += x1 * y2 - x2 * y1
                    perim += math.hypot(x2 - x1, y2 - y1)
                area = abs(area) / 2.0
                
                icm_area_pct = round((area / img_area) * 100, 1)
                if perim > 0:
                    compactness = round((4 * math.pi * area) / (perim ** 2), 2)

                if compactness >= 0.55 and icm_area_pct >= 6.0:
                    icm_grade_ai = "Grade A (Плотная, хорошо сформированная масса)"
                elif icm_area_pct >= 3.0:
                    icm_grade_ai = "Grade B (Умеренная плотность клеток)"
                else:
                    icm_grade_ai = "Grade C (Малое количество клеток)"

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Исходный снимок")
            st.image(image, use_container_width=True)
        with c2:
            st.markdown("#### Сегментация ИИ (Контур ICM)")
            st.image(annotated_img, use_container_width=True)

        st.divider()
        st.markdown("### 2. Морфометрический анализ и шкала Гарднера")

        if predictions:
            best = max(predictions, key=lambda x: x["confidence"])
            conf = round(best["confidence"] * 100, 1)

            r1, r2, r3 = st.columns(3)
            r1.metric("Уверенность нейросети", f"{conf}%")
            r2.metric("Относительная площадь ICM", f"{icm_area_pct}%")
            r3.metric("Индекс компактности (0–1)", f"{compactness}")

            st.success(f"**Ориентировочная оценка ICM (ИИ):** {icm_grade_ai}")

            # Интерактивный выбор врача для финальной формулы Гарднера (Human-in-the-Loop)
            st.markdown("#### Подтверждение параметров врачом-эмбриологом (Human-in-the-Loop)")
            g1, g2, g3 = st.columns(3)
            with g1:
                exp_val = st.selectbox("Стадия расширения полости (EXP):", ["1", "2", "3", "4", "5", "6"], index=2)
            with g2:
                default_icm_idx = 0 if "Grade A" in icm_grade_ai else (1 if "Grade B" in icm_grade_ai else 2)
                icm_val = st.selectbox("Внутренняя клеточная масса (ICM):", ["A", "B", "C"], index=default_icm_idx)
            with g3:
                te_val = st.selectbox("Трофэктодерма (TE):", ["A", "B", "C"], index=1)

            gardner_code = f"{exp_val}{icm_val}{te_val}"
            st.info(f"📋 **Итоговая формула по шкале Гарднера:** **`{gardner_code}`**")

            # Генерация текстового медицинского отчета для скачивания
            report_text = f"""====================================================
æ | ÆTERNA VISION — КЛИНИЧЕСКИЙ ОТЧЕТ (СППВР)
Модуль: ÆTERNA Embryo v1.0
Дата и время анализа: {datetime.now().strftime("%Y-%m-%d %H:%M")}
Файл исследования: {file_label}
====================================================

1. РЕЗУЛЬТАТЫ АВТОМАТИЧЕСКОЙ МОРФОМЕТРИИ (ИИ):
- Детекция ICM: Обнаружена (Уверенность: {conf}%)
- Относительная площадь ICM: {icm_area_pct}% от площади кадра
- Индекс компактности контура: {compactness}
- Предварительная категория ИИ: {icm_grade_ai}

2. ИТОГОВАЯ ОЦЕНКА ПО ШКАЛЕ ГАРДНЕРА (ПОДТВЕРЖДЕНО ВРАЧОМ):
- Стадия расширения (EXP): {exp_val}
- Внутренняя клеточная масса (ICM): {icm_val}
- Трофэктодерма (TE): {te_val}
- Итоговый индекс Гарднера: {gardner_code}

3. БИОЭТИЧЕСКИЙ СТАНДАРТ (HUMAN-IN-THE-LOOP):
Данный отчет сформирован системой поддержки принятия врачебных решений.
Окончательное клиническое решение о переносе или криоконсервации
эмбриона принимает исключительно врач-эмбриолог.
====================================================
"""
            st.download_button(
                label="📥 Скачать протокол исследования (TXT)",
                data=report_text,
                file_name=f"AETERNA_Report_{gardner_code}.txt",
                mime="text/plain"
            )
        else:
            st.warning("Клеточная масса (ICM) не обнаружена. Проверьте четкость фокуса снимка.")

    st.divider()
    st.caption(
        "⚖️ **Биоэтический стандарт ÆTERNA BioEthics (Human-in-the-Loop):** Алгоритм является вспомогательным "
        "исследовательским инструментом. Окончательную оценку по шкале Гарднера и клиническое решение "
        "принимает исключительно врач-эмбриолог."
    )
