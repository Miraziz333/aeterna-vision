import streamlit as st
import requests
from PIL import Image, ImageDraw
import base64
import io
import math
import os
from datetime import datetime

st.set_page_config(page_title="æ | ÆTERNA Vision", page_icon="🔬", layout="wide")

st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}
        .stAppDeployButton {display:none;}
        @keyframes lineGrow {
            0% { transform: scaleY(0); opacity: 0; }
            40% { transform: scaleY(1); opacity: 1; }
            100% { transform: scaleY(1); opacity: 0.6; }
        }
        @keyframes slideLeftSlow {
            0% { transform: translateX(45px); opacity: 0; }
            30% { opacity: 0; }
            100% { transform: translateX(0); opacity: 1; }
        }
        @keyframes slideRightSlow {
            0% { transform: translateX(-45px); opacity: 0; }
            30% { opacity: 0; }
            100% { transform: translateX(0); opacity: 1; }
        }
        @keyframes fadeInSubSlow {
            0% { opacity: 0; transform: translateY(8px); }
            100% { opacity: 0.85; transform: translateY(0); }
        }
        .aeterna-hero { display: flex; align-items: center; gap: 16px; padding: 12px 0 6px 0; }
        .aeterna-ligature { font-size: 48px; font-weight: 800; color: inherit; line-height: 1; animation: slideLeftSlow 2.2s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
        .aeterna-divider { width: 2px; height: 38px; background-color: currentColor; opacity: 0.6; animation: lineGrow 1.2s ease-out forwards; }
        .aeterna-wordmark { font-size: 38px; font-weight: 700; letter-spacing: 2.5px; color: inherit; line-height: 1; animation: slideRightSlow 2.2s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
        .aeterna-sub { font-size: 15px; opacity: 0; margin-bottom: 20px; animation: fadeInSubSlow 1.2s ease-out 1.2s forwards; }
    </style>
    <div class="aeterna-hero">
        <div class="aeterna-ligature">æ</div>
        <div class="aeterna-divider"></div>
        <div class="aeterna-wordmark">ÆTERNA Vision</div>
    </div>
    <div class="aeterna-sub">
        Система поддержки принятия врачебных решений (СППВР) для клинической эмбриологии
    </div>
""", unsafe_allow_html=True)

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Точность сегментации (mAP@50)", "98.1%")
col_m2.metric("Полнота обнаружения (Recall)", "90.0%")
col_m3.metric("Скорость анализа", "14.8 мс")

st.divider()

DEMO_FILES = {
    "— Выберите тестовый снимок из списка —": None,
    "Пример 1 — Отличный эмбрион (Эталон: 3AA | 3-0-0)": "538_01.png",
    "Пример 2 — Пограничный эмбрион (Эталон: 2CB | 2-2-1)": "572_03.png",
    "Пример 3 — Ранняя / Неопределенная стадия (Эталон: 0-3-3)": "577_01.png"
}

st.subheader("1. Выбор снимка бластоцисты")
mode = st.radio(
    "Источник изображения:",
    ["Выбрать встроенный пример (Демо в 1 клик)", "Загрузить собственный снимок с микроскопа"],
    horizontal=True
)

image = None
file_label = "sample.png"

if mode == "Выбрать встроенный пример (Демо в 1 клик)":
    selected_demo = st.selectbox("Тестовые кадры из открытой базы:", list(DEMO_FILES.keys()))
    demo_path = DEMO_FILES[selected_demo]
    if demo_path is not None:
        if os.path.exists(demo_path):
            image = Image.open(demo_path).convert("RGB")
            file_label = demo_path
        else:
            st.warning(f"Файл `{demo_path}` не найден.")
else:
    uploaded_file = st.file_uploader("Загрузите снимок (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        file_label = uploaded_file.name

if image is not None:
    with st.spinner("Нейросеть анализирует внутреннюю клеточную массу (ICM)..."):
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

    if predictions:
        best_pred = max(predictions, key=lambda x: x.get("confidence", 0))
        points = [(p["x"], p["y"]) for p in best_pred.get("points", [])]
        if len(points) >= 3:
            draw.polygon(points, fill=(180, 230, 30, 110), outline=(180, 230, 30, 255))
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

            if compactness >= 0.50 and icm_area_pct >= 6.0:
                icm_grade_ai = "Grade A (Плотная, компактная клеточная масса)"
            elif compactness >= 0.38 and icm_area_pct >= 4.0:
                icm_grade_ai = "Grade B (Умеренно рыхлая клеточная масса)"
            else:
                icm_grade_ai = "Grade C (Рыхлая / малочисленная клеточная масса)"

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Исходный снимок")
        st.image(image, use_container_width=True)
    with c2:
        st.markdown("#### Сегментация ИИ (Контур ICM)")
        st.image(annotated_img, use_container_width=True)

    st.divider()
    st.subheader("2. Автоматический анализ ИИ (Только структура ICM)")

    if predictions:
        best = max(predictions, key=lambda x: x["confidence"])
        conf = round(best["confidence"] * 100, 1)

        r1, r2, r3 = st.columns(3)
        r1.metric("Уверенность нейросети", f"{conf}%")
        r2.metric("Площадь ICM (от кадра)", f"{icm_area_pct}%")
        r3.metric("Индекс компактности (0–1)", f"{compactness}")

        st.success(f"**Предварительная оценка ICM от нейросети:** {icm_grade_ai}")

        st.divider()
        st.subheader("3. Клиническая верификация и правки врача-эмбриолога")
        st.caption(
            "Данный блок заполняется и корректируется врачом вручную (при несогласии с оценкой ИИ по ICM, "
            "а также для ручного ввода стадии расширения EXP и трофэктодермы TE, которые не оцениваются текущей моделью)."
        )

        g1, g2, g3 = st.columns(3)
        with g1:
            exp_val = st.selectbox("Стадия расширения EXP (ввод врача):", ["1", "2", "3", "4", "5", "6"], index=2)
        with g2:
            default_icm_idx = 0 if "Grade A" in icm_grade_ai else (1 if "Grade B" in icm_grade_ai else 2)
            icm_val = st.selectbox("Оценка ICM (подтверждение / правка врача):", ["A", "B", "C"], index=default_icm_idx)
        with g3:
            te_val = st.selectbox("Трофэктодерма TE (ввод врача):", ["A", "B", "C"], index=1)

        gardner_code = f"{exp_val}{icm_val}{te_val}"
        st.info(f"📋 **Подтверждённый врачом индекс по шкале Гарднера:** `{gardner_code}`")

        doctor_name = st.text_input(
            "Врач-эмбриолог (ФИО или ID специалиста):",
            placeholder="Например: д-р Каримов А.Р. / ID-04"
        )
        verified = st.checkbox(
            "Подтверждаю, что оценка проверена врачом вручную (Human-in-the-Loop)."
        )

        now_str = datetime.now().strftime("%d.%m.%Y %H:%M")
        doc_str = doctor_name.strip() if doctor_name.strip() else "Не указан (тест)"

        txt_report = (
            f"ÆTERNA Vision | ПРОТОКОЛ АНАЛИЗА БЛАСТОЦИСТЫ\n"
            f"Дата: {now_str} | Файл: {file_label}\n"
            f"Врач-эмбриолог: {doc_str}\n\n"
            f"1. АВТОМАТИЧЕСКИЙ АНАЛИЗ ИИ (ICM):\n"
            f"- Уверенность: {conf}%\n"
            f"- Площадь ICM: {icm_area_pct}%\n"
            f"- Компактность: {compactness}\n"
            f"- Оценка ИИ: {icm_grade_ai}\n\n"
            f"2. ВЕРИФИКАЦИЯ ВРАЧА (ШКАЛА ГАРДНЕРА):\n"
            f"- EXP: {exp_val} | ICM: {icm_val} | TE: {te_val}\n"
            f"- ИТОГОВЫЙ ИНДЕКС: {gardner_code}\n\n"
            f"3. СТАТУС: Исследовательский прототип СППВР (RUO).\n"
            f"Решение и клиническая ответственность принадлежат врачу."
        )

        if verified:
                    if verified:
            w, h = image.size
            combo = Image.new("RGB", (w * 2 + 16, h), (255, 255, 255))
            combo.paste(image, (0, 0))
            combo.paste(annotated_img, (w + 16, 0))
            img_buf = io.BytesIO()
            combo.save(img_buf, format="PNG")

            b1, b2 = st.columns(2)
            with b1:
                st.download_button(
                    label="📥 Скачать клинический протокол (TXT)",
                    data=txt_report.encode("utf-8"),
                    file_name=f"AETERNA_{gardner_code}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            with b2:
                st.download_button(
                    label="🖼️ Скачать снимок сегментации (До / После PNG)",
                    data=img_buf.getvalue(),
                    file_name=f"AETERNA_ICM_{gardner_code}.png",
                    mime="image/png",
                    use_container_width=True
                )
        else:
            st.warning("Отметьте галочку верификации выше, чтобы скачать протокол и снимок.")







st.divider()
st.caption(
    "🔬 Статус системы: Исследовательский MVP-прототип (v1.0) | Биоэтический протокол ÆTERNA (Human-in-the-Loop). "
    "Демонстрационные снимки являются полностью обезличенными образцами из открытого академического датасета и не содержат "
    "персональных данных пациентов. Система не является зарегистрированным медицинским изделием, оценивает исключительно "
    "морфометрию ICM и не заменяет клиническую экспертизу врача-эмбриолога."
)

