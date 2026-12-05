import nltk
import joblib
import streamlit as st
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np
from tensorflow.keras.models import load_model
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')


stop_words = set(stopwords.words("spanish"))

stemmer = SnowballStemmer("spanish")

def preprocesar_texto(texto):

    texto = texto.lower()

    tokens = word_tokenize(texto)

    tokens = [
        palabra
        for palabra in tokens
        if palabra not in stop_words
    ]

    tokens = [
        stemmer.stem(palabra)
        for palabra in tokens
    ]

    return " ".join(tokens)


#Enlazar IA con web
modelo_nlp = joblib.load(
    "modelos/modelo_nlp.pkl"
)

vectorizador = joblib.load(
    "modelos/vectorizador.pkl"
)
modelo_visual = load_model(
    "modelos/modelo_visual.keras"
)

from tensorflow.keras.utils import load_img, img_to_array
import numpy as np

class_names = [
    "Motores",
    "PLC",
    "Sensores"
]

recomendaciones_visuales = {
    "Sensores": "Se identificó un sensor industrial. Verifique las conexiones eléctricas y la alimentación del sensor.",
    "PLC": "Se identificó un PLC. Revise el estado de las entradas y salidas del PLC.",
    "Motores": "Se identificó un motor industrial. Revise alimentación, temperatura y posibles vibraciones."
}

def clasificar_imagen(imagen):
    img = load_img(
        imagen,
        target_size=(224, 224)
    )

    img_array = img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    predicciones = modelo_visual.predict(
        img_array,
        verbose=0
    )
    
    clase_predicha = class_names[
        np.argmax(predicciones)
    ]
    return clase_predicha

#Configuracion de la web
st.title("🤖 Asistente Industrial Inteligente")

st.write(
    "Sistema de apoyo industrial basado en NLP y Visión por Computadora"
)

consulta = st.text_input(
    "Escribe tu consulta:"
)

imagen = st.file_uploader(
    "Sube una imagen",
    type=["jpg", "jpeg", "png"]
)

respuestas = {
    "saludo": "Hola, soy el asistente industrial.",
    "ayuda": "Puedo ayudarte con sensores, PLC, mantenimiento, alarmas y seguridad.",
    "sensor": "Verifique las conexiones eléctricas y la alimentación del sensor.",
    "plc": "Revise el estado de las entradas y salidas del PLC.",
    "mantenimiento": "Consulte el plan de mantenimiento preventivo establecido.",
    "alarma": "Verifique el código de alarma y consulte el manual del equipo.",
    "seguridad": "Utilice siempre el equipo de protección personal antes de intervenir maquinaria.",
    "soporte": "Contacte al departamento de mantenimiento para asistencia técnica.",
    "horario": "El horario de soporte es de 8:00 a 18:00 horas.",
    "despedida": "Gracias por utilizar el asistente industrial."
}

if st.button("Analizar"):

    if not consulta and imagen is None:
        st.warning(
            "Ingrese una consulta o cargue una imagen." )

    if consulta:

        texto_procesado = preprocesar_texto(consulta)

        texto_tfidf = vectorizador.transform(
            [texto_procesado] )

        intencion = modelo_nlp.predict(
            texto_tfidf )[0]

        st.success(
            "Respuesta del asistente" )

        st.write(
            respuestas[intencion] )

if imagen is not None:

    componente = clasificar_imagen(
        imagen
    )

    st.success(
        f"Componente detectado: {componente}"
    )

    st.write(
        recomendaciones_visuales[
            componente
        ]
    )