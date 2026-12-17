
import os

import streamlit as st
import requests
from PIL import Image, ImageDraw
from io import BytesIO

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Face Recognition",
    page_icon="👤",
    layout="centered"
)

st.title("Face Recognition System")
st.caption("Система регистрации и распознавания лиц")

register_tab, recognize_tab = st.tabs([
    "Регистрация человека",
    "Распознавание"
])


def draw_faces(image, faces):
    """Рисует рамки вокруг найденных лиц."""
    image = image.copy()
    draw = ImageDraw.Draw(image)

    for face in faces:
        x1, y1, x2, y2 = face["bbox"]

        recognized = face["recognized"]
        color = "green" if recognized else "red"

        name = face["name"] if recognized else "Unknown"

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=4
        )

        draw.text(
            (x1, max(0, y1 - 25)),
            name,
            fill=color,
            stroke_width=1
        )

    return image


# -----------------------------
# Регистрация человека
# -----------------------------

with register_tab:
    st.header("Регистрация")

    name = st.text_input(
        "Имя человека",
        placeholder="Введите имя"
    )

    register_image = st.file_uploader(
        "Выберите фотографию",
        type=["jpg", "jpeg", "png"],
        key="register_image"
    )

    if register_image:
        image = Image.open(
            BytesIO(register_image.getvalue())
        ).convert("RGB")

        st.image(image, caption="Выбранная фотография",
                 use_container_width=True)

    if st.button("Зарегистрировать", type="primary"):
        if not name.strip():
            st.warning("Введите имя человека.")

        elif not register_image:
            st.warning("Выберите фотографию.")

        else:
            try:
                response = requests.post(
                    f"{API_URL}/api/new_person/",
                    data={"name": name.strip()},
                    files={
                        "file": (
                            register_image.name,
                            register_image.getvalue(),
                            register_image.type
                        )
                    },
                    timeout=120
                )

                if response.ok:
                    result = response.json()

                    st.success(result["message"])

                    st.json(result)

                else:
                    st.error(
                        f"Ошибка регистрации: {response.text}"
                    )

            except requests.RequestException as error:
                st.error(f"Не удалось подключиться к API: {error}")


# -----------------------------
# Распознавание человека
# -----------------------------

with recognize_tab:
    st.header("Распознавание")

    search_image = st.file_uploader(
        "Выберите фотографию для поиска",
        type=["jpg", "jpeg", "png"],
        key="search_image"
    )

    if search_image:
        image = Image.open(
            BytesIO(search_image.getvalue())
        ).convert("RGB")

        st.image(image, caption="Исходная фотография",
                 use_container_width=True)

    if st.button("Найти человека", type="primary"):
        if not search_image:
            st.warning("Сначала выберите фотографию.")

        else:
            try:
                response = requests.post(
                    f"{API_URL}/api/get_person/",
                    files={
                        "file": (
                            search_image.name,
                            search_image.getvalue(),
                            search_image.type
                        )
                    },
                    timeout=120
                )

                if response.ok:
                    result = response.json()
                    faces = result["faces"]

                    st.success(result["message"])

                    if not faces:
                        st.info("На фотографии лица не обнаружены.")

                    else:
                        annotated_image = draw_faces(
                            image,
                            faces
                        )

                        st.subheader("Результат распознавания")

                        st.image(
                            annotated_image,
                            caption="Обнаруженные лица",
                            use_container_width=True
                        )

                        for index, face in enumerate(faces, start=1):
                            st.divider()

                            if face["recognized"]:
                                st.success(
                                    f"Лицо {index}: {face['name']}"
                                )
                            else:
                                st.warning(
                                    f"Лицо {index}: неизвестный человек"
                                )

                            st.write(
                                f"Сходство: {face['similarity']:.4f}"
                            )

                else:
                    st.error(
                        f"Ошибка поиска: {response.text}"
                    )

            except requests.RequestException as error:
                st.error(f"Не удалось подключиться к API: {error}")
