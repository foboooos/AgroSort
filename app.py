"""Aplicación interactiva y presentación del proyecto AgroSort."""
from base64 import b64encode
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predictor import FruitClassifier, LABEL_ES

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'models' / 'revised_pipeline.joblib'
VALIDATION = ROOT / 'results' / 'validation'
FINAL = ROOT / 'results' / 'final'
LABELS = list(LABEL_ES)

st.set_page_config(page_title='AgroSort', page_icon=str(ROOT / 'icon.png'), layout='wide', initial_sidebar_state='expanded')
# Mantiene el panel al inicio durante la carga hasta que el usuario interactúa.
st.html(
    '<style>' + (ROOT / '.streamlit' / 'agrosort.css').read_text(encoding='utf-8') + '</style>'
    + '''<script>
    (() => {
      document.documentElement.lang = 'es';
      if (window.agroScrollInitialized) return;
      window.agroScrollInitialized = true;
      if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
      if (location.hash) return;

      const reset = () => {
        const panel = document.querySelector('[data-testid="stMain"]');
        if (panel) panel.scrollTop = 0;
        window.scrollTo(0, 0);
      };
      const events = ['wheel', 'touchstart', 'pointerdown', 'keydown'];
      let timer;
      let deadline;
      const stop = () => {
        clearInterval(timer);
        timer = null;
        clearTimeout(deadline);
        events.forEach(event => window.removeEventListener(event, stop));
        window.removeEventListener('pageshow', reset);
      };
      events.forEach(event => window.addEventListener(event, stop, {passive: true}));
      window.addEventListener('pageshow', reset);
      reset();
      timer = setInterval(reset, 50);
      deadline = setTimeout(() => { reset(); stop(); }, 3000);
      document.fonts?.ready.then(() => { if (timer) reset(); });
    })();
    </script>''',
    unsafe_allow_javascript=True,
)

if 'records' not in st.session_state:
    st.session_state.records = []


@st.cache_resource
def load_classifier(path: str, predictor_revision: str):
    return FruitClassifier(Path(path))


def classifier():
    if not MODEL.exists():
        st.error('Falta el modelo revisado. Consulta las instrucciones de generación en README.md.')
        st.stop()
    return load_classifier(str(MODEL), 'fruit-classifier-v5')


def heading(title, subtitle):
    st.markdown(f'<div class="agro-page-title"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def go_to(section):
    st.session_state["section"] = section


def record(name, result, source):
    row = {'fecha': datetime.now().astimezone().isoformat(timespec='seconds'),
           'archivo': name, 'clase': LABEL_ES.get(result.label, result.label),
           'tiempo_ms': round(result.elapsed_ms, 2), 'origen': source}
    st.session_state.records.append(row)
    return row


def csv_bytes(frame):
    safe = frame.copy()
    if 'archivo' in safe:
        safe['archivo'] = safe['archivo'].map(lambda v: "'" + str(v) if str(v).startswith(('=', '+', '-', '@', '\t', '\r')) else v)
    return safe.to_csv(index=False).encode('utf-8-sig')


def show_chart(fig):
    fig.update_layout(font_family='Satoshi, sans-serif', paper_bgcolor='#fffefa', plot_bgcolor='#fffefa', font_color='#20372c', margin=dict(l=24, r=24, t=48, b=24))
    st.plotly_chart(fig, use_container_width=True)


def image_columns(result, content):
    a, b, c = st.columns(3)
    a.image(content, caption='Foto original')
    b.image(cv2.cvtColor(result.image_bgr, cv2.COLOR_BGR2RGB), caption='Imagen ajustada')
    c.image(result.mask, caption='Máscara de la fruta', clamp=True)


def home():
    heading(
        'Clasificación de frutas',
        'AgroSort identifica manzanas, plátanos, naranjas y peras a partir del color y la forma. '
        'Explora el modelo PCA y KNN con una imagen.'
    )
    st.button('Clasificar una foto', type='primary', on_click=go_to, args=('Clasificación individual',))
    st.subheader('Frutas del modelo')
    specimens = [('Manzana', 'apple', 'Apple Red 1'), ('Plátano', 'banana', 'Banana 1'),
                 ('Naranja', 'orange', 'Orange 1'), ('Pera', 'pear', 'Pear 1')]
    cards = []
    for number, (name, filename, source) in enumerate(specimens, 1):
        image = b64encode((ROOT / 'assets' / 'specimens' / (filename + '.jpg')).read_bytes()).decode('ascii')
        cards.append(f'<div class="agro-specimen"><img src="data:image/jpeg;base64,{image}" alt="Ejemplo de {name.lower()} de Fruits-360">'
                     f'<div class="agro-specimen-name">{name}</div>'
                     f'<div class="agro-specimen-meta">{number:02d} / {source}</div></div>')
    st.markdown('<div class="agro-specimens">' + ''.join(cards) + '</div>', unsafe_allow_html=True)
    st.subheader('El problema')
    st.write(
        'En la selección agroindustrial, identificar el tipo de fruta de forma manual requiere atención constante. '
        'En lotes grandes, las diferencias de tamaño, tono y forma entre ejemplares pueden dificultar la identificación '
        'y favorecer errores de clasificación o revisiones adicionales.'
    )
    st.write(
        'La iluminación y el fondo también modifican cómo se ve una fruta en una fotografía. '
        'El reto de AgroSort es extraer características de color y forma que permitan distinguir las cuatro clases '
        'y comprobar cuánto se mantiene ese desempeño al evaluar variedades diferentes.'
    )
    st.subheader('Objetivo')
    st.write(
        'Desarrollar y evaluar un prototipo que clasifique una imagen como manzana, plátano, naranja o pera '
        'a partir de sus características visuales.'
    )
    st.write(
        'Para ello, AgroSort segmenta la fruta, extrae descriptores de color y forma y utiliza KNN para predecir la clase. '
        'El estudio compara configuraciones con y sin PCA mediante exactitud y F1 macro, considerando el efecto de '
        'reducir dimensiones y las limitaciones de la evaluación con imágenes controladas.'
    )
    st.subheader('Datos y alcance')
    st.write('El modelo se desarrolló con el subconjunto de Fruits-360 de 100 × 100 píxeles. La clasificación identifica el tipo de fruta. No evalúa maduración, calidad interna ni seguridad alimentaria.')
    st.markdown('[Fruits-360 oficial](https://github.com/fruits-360/fruits-360-100x100) · Versión 2026.12.14.0 · CC BY-SA 4.0')


def individual():
    heading('Clasificación individual', 'Carga una foto y revisa la región utilizada por el modelo.')
    uploaded = st.file_uploader('Foto de una fruta', type=['jpg', 'jpeg', 'png', 'webp'], key='single_upload')
    if uploaded is None:
        st.caption('Formatos JPG, PNG y WebP. Máximo 15 MB por imagen.')
        st.subheader('Cómo tomar la foto')
        st.markdown('- Usa una sola fruta entera y visible.\n- Colócala sobre un fondo uniforme.\n- Evita frutas cortadas, hojas, sombras intensas y objetos alrededor.')
        return
    content = uploaded.getvalue()
    fingerprint = sha256(content).hexdigest()
    if st.button('Clasificar imagen', type='primary'):
        try:
            result = classifier().classify(content)
            record(uploaded.name, result, 'Individual')
            st.session_state.single_result = (fingerprint, result)
        except ValueError as exc:
            st.session_state.pop('single_result', None)
            st.error(str(exc))
    saved = st.session_state.get('single_result')
    if saved and saved[0] == fingerprint:
        result = saved[1]
        st.metric('Predicción', LABEL_ES.get(result.label, result.label))
        st.caption(f'Tiempo total de procesamiento {result.elapsed_ms:.1f} ms')
        image_columns(result, content)
        st.warning('Revisa la máscara. El modelo se entrenó con frutas individuales enteras. Las frutas cortadas, superpuestas o con hojas pueden producir errores.')


def batch():
    heading('Clasificación por lotes', 'Procesa varias fotos de una fruta cada una y descarga el registro.')
    files = st.file_uploader('Selecciona imágenes', type=['jpg', 'jpeg', 'png', 'webp'], accept_multiple_files=True, key='batch_upload')
    fingerprint = tuple((file.name, sha256(file.getvalue()).hexdigest()) for file in files)
    if st.button('Clasificar lote', type='primary', disabled=not files):
        model = classifier()
        rows, errors = [], []
        progress = st.progress(0)
        for i, file in enumerate(files):
            try:
                result = model.classify(file.getvalue())
                rows.append(record(file.name, result, 'Lote'))
            except ValueError as exc:
                errors.append({'archivo': file.name, 'motivo': str(exc)})
            progress.progress((i + 1) / len(files))
        st.session_state.batch_result = (fingerprint, rows, errors)
    if 'batch_result' in st.session_state and st.session_state.batch_result[0] == fingerprint:
        _, rows, errors = st.session_state.batch_result
        if rows:
            frame = pd.DataFrame(rows)
            st.dataframe(frame, use_container_width=True, hide_index=True)
            st.download_button('Descargar CSV del lote', csv_bytes(frame), 'agrosort_lote.csv', 'text/csv')
        if errors:
            st.warning('Algunas imágenes no pudieron procesarse.')
            st.dataframe(pd.DataFrame(errors), use_container_width=True, hide_index=True)


def statistics():
    heading('Estadísticas de sesión', 'Resumen de las predicciones realizadas en esta sesión.')
    if not st.session_state.records:
        st.info('Todavía no hay clasificaciones. Usa la vista individual o por lotes.')
        return
    frame = pd.DataFrame(st.session_state.records)
    a, b = st.columns(2)
    a.metric('Imágenes clasificadas', len(frame))
    b.metric('Tiempo medio', f"{frame.tiempo_ms.mean():.1f} ms")
    counts = frame['clase'].value_counts().reindex(list(LABEL_ES.values()), fill_value=0).rename_axis('clase').reset_index(name='cantidad')
    show_chart(px.bar(counts, x='clase', y='cantidad', title='Predicciones por clase', color_discrete_sequence=['#315d43']))
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button('Descargar registro de sesión', csv_bytes(frame), 'agrosort_sesion.csv', 'text/csv')
    if st.button('Limpiar registro de sesión'):
        st.session_state.records = []
        st.rerun()
    st.caption('Las estadísticas describen predicciones. La exactitud requiere etiquetas reales.')


def methodology():
    heading('Metodología', 'Flujo de procesamiento y diseño del software.')
    flow, uml, data = st.tabs(['Pipeline', 'Diseño UML', 'Datos'])
    with flow:
        st.write('Cada imagen se transforma en 159 características. El modelo revisado escala color y forma, proyecta con PCA y clasifica con KNN, compensando la frecuencia de las clases en la votación. Una comprobación adicional reconoce una silueta redonda con color naranja intenso.')
        st.graphviz_chart(r"""digraph G {
          graph [rankdir=TB, bgcolor="transparent", nodesep=0.35];
          node [shape=box, style="rounded,filled", fillcolor="#e5f0e4", color="#52745b", fontname="Satoshi"];
          edge [color="#52745b"];
          input [label="Foto de una fruta"];
          resize [label="Ajuste a 100 × 100 con relleno"];
          mask [label="Segmentación en Lab\nMáscara de la fruta"];
          color [label="Color HSV\n152 valores"];
          shape [label="Forma del contorno\n7 valores"];
          vector [label="Vector combinado\n159 valores"];
          scale [label="Escalado y equilibrio"];
          pca [label="PCA\n95 % de varianza"];
          knn [label="KNN con k = 3\nVotos ponderados por clase"];
          color_check [label="Comprobación de color\ny forma"];
          output [label="Etiqueta de fruta", fillcolor="#c3ddad"];
          input -> resize -> mask; mask -> color; mask -> shape;
          color -> vector; shape -> vector; vector -> scale -> pca -> knn -> color_check -> output;
        }""", use_container_width=True)
        st.caption('Durante el entrenamiento se ajustan el escalador, PCA y KNN. La aplicación reutiliza los ajustes guardados.')
    with uml:
        st.graphviz_chart(r"""digraph U {
          graph [rankdir=TB, bgcolor="transparent"];
          node [shape=record, fontname="Satoshi", color="#52745b"];
          app [label="app.py | Interfaz Streamlit"];
          clf [label="FruitClassifier | pipeline | classify(content)"];
          pred [label="Prediction | label\limage_bgr\lmask\lelapsed_ms\l"];
          prep [label="preprocessing | preprocess_image()\lsegment_fruit()\l"];
          feat [label="features | extract_features()\lcolor_features()\lshape_features()\l"];
          model [label="Pipeline scikit-learn | StandardScaler\lWeightedBlocks\lPCA\lPriorWeightedKNN\l"];
          app -> clf; clf -> pred [label="devuelve"]; clf -> prep; clf -> feat; clf -> model;
        }""", use_container_width=True)
    with data:
        st.write('Para este proyecto usamos imágenes de manzanas, plátanos, naranjas y peras de Fruits-360. Son fotos tomadas en condiciones controladas, con cada fruta sobre un fondo blanco. Agrupamos 61 clases en cuatro categorías y dejamos fuera “Orange peeled 1”, porque muestra una naranja pelada.')
        st.dataframe(pd.DataFrame({'Partición':['Training','Test'], 'Imágenes':[35016,11646]}), hide_index=True)
        st.markdown('[Repositorio oficial y licencia CC BY-SA 4.0](https://github.com/fruits-360/fruits-360-100x100)')
        st.caption('Versión 2026.12.14.0. La validación reservó subclases completas de Training.')


def experiments():
    heading('Experimentación', 'Resultados reproducibles de validación y evaluación final local.')
    if not (VALIDATION / 'validation_metrics.csv').exists() or not (FINAL / 'evaluation.json').exists():
        st.info('Genera los resultados siguiendo las instrucciones de README.md para ver esta sección.')
        return
    import json
    metrics = pd.read_csv(VALIDATION / 'validation_metrics.csv')
    report = json.loads((FINAL / 'evaluation.json').read_text(encoding='utf-8'))
    val, final, pca = st.tabs(['Validación', 'Evaluación final', 'PCA'])
    with val:
        import json
        revised_path = ROOT / 'results' / 'revised' / 'validation.json'
        if revised_path.exists():
            revised = json.loads(revised_path.read_text(encoding='utf-8'))
            st.subheader('Modelo revisado en la aplicación')
            a, b = st.columns(2)
            a.metric('Exactitud en validación', f"{revised['scores']['accuracy']:.2%}")
            b.metric('F1 macro en validación', f"{revised['scores']['f1_macro']:.2%}")
            st.caption('Selección exploratoria sobre la misma validación por subclases. No hay evaluación con fotos domésticas.')
        st.subheader('Experimentos iniciales')
        st.write('Se compararon 64 combinaciones de características, PCA y valores de k. La selección priorizó F1 macro.')
        best = metrics.sort_values(['f1_macro','accuracy'], ascending=False).groupby('config', sort=False).head(1)
        show_chart(px.bar(best.sort_values('f1_macro'), x='f1_macro', y='config', orientation='h', title='Mejor F1 macro por configuración'))
        st.dataframe(best[['config','k','dimensions','f1_macro','accuracy']], hide_index=True, use_container_width=True)
        st.caption('La comparación se amplió después de observar los primeros resultados de la misma validación. La selección es exploratoria.')
    with final:
        st.caption('Evaluación del modelo inicial del estudio académico. La aplicación utiliza el modelo revisado.')
        a,b = st.columns(2)
        a.metric('Exactitud', f"{report['scores']['accuracy']:.2%}")
        b.metric('F1 macro', f"{report['scores']['f1_macro']:.2%}")
        labels = [LABEL_ES[x] for x in report['labels']]
        fig = go.Figure(go.Heatmap(z=report['confusion_matrix'], x=labels, y=labels, colorscale='Greens', text=report['confusion_matrix'], texttemplate='%{text}'))
        fig.update_layout(title='Matriz de confusión', xaxis_title='Predicción', yaxis_title='Etiqueta real')
        show_chart(fig)
        st.dataframe(pd.read_csv(FINAL / 'test_per_class.csv'), hide_index=True, use_container_width=True)
        st.caption(f"{report['test_processed']} imágenes procesadas. Lectura y extracción {report['test_preprocessing_s']:.2f} s. Predicción del lote {report['test_prediction_s']:.2f} s.")
    with pca:
        st.caption('PCA del modelo inicial del estudio académico.')
        st.metric('Componentes del modelo final', report['pca_components'])
        st.metric('Varianza explicada', f"{report['explained_variance']:.2%}")
        image = FINAL / 'pca_final.png'
        if image.exists(): st.image(str(image), caption='Proyección y varianza acumulada de Training')


def conclusions():
    heading('Conclusiones', 'Alcance de los resultados y próximos pasos.')
    st.write('El modelo combina color y forma, usa PCA y clasifica con KNN. El modelo inicial del estudio obtuvo cerca de 99,6 % de exactitud en Test, que comparte las 61 subclases con Training.')
    st.warning('El modelo revisado obtuvo F1 macro de 68,0 % en validación por subclases, frente a 60,6 % del inicial. La selección fue exploratoria y falta evaluar fotos domésticas.')
    st.write('Para ampliar el estudio conviene evaluar fotografías propias con etiquetas, fondos e iluminación variados, y medir el modelo completo con un conjunto externo independiente.')
    st.subheader('Referencias')
    st.markdown("""- [Mihai Oltean, Fruits-360](https://github.com/fruits-360/fruits-360-100x100)
- [Muresan y Oltean, Fruit recognition from images using deep learning](https://www.researchgate.net/publication/321475443_Fruit_recognition_from_images_using_deep_learning)
- [Documentación de PCA en scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)""")


icon = b64encode((ROOT / 'icon.png').read_bytes()).decode('ascii')
st.sidebar.markdown(
    f'<div class="agro-brand"><img class="agro-mark" src="data:image/png;base64,{icon}" alt="">'
    '<span class="agro-brand-name">AgroSort</span></div>', unsafe_allow_html=True)
page = st.sidebar.radio('', ['Inicio', 'Clasificación individual', 'Lotes', 'Estadísticas', 'Metodología', 'Experimentación', 'Conclusiones'], key='section')
views = {'Inicio':home, 'Clasificación individual':individual, 'Lotes':batch, 'Estadísticas':statistics,
         'Metodología':methodology, 'Experimentación':experiments, 'Conclusiones':conclusions}
views[page]()
