# AgroSort

Prototipo académico para clasificar manzanas, plátanos, naranjas y peras con visión por computador, PCA y KNN.

## Estructura

- `data/raw/`: copia local del dataset original, excluida de Git.
- `data/processed/`: tablas y artefactos derivados, excluidos de Git.
- `notebooks/`: exploración y experimentación.
- `src/`: módulos reutilizables de procesamiento, características, PCA, clasificación y evaluación.
- `models/`: modelo final incluido para ejecutar la aplicación y modelos intermedios locales.
- `results/`: métricas y figuras reproducibles. Los resúmenes usados por la aplicación se incluyen en Git.
- `assets/`: diagramas y recursos de presentación.
- `tests/`: pruebas unitarias y de integración.

## Entorno local (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En Linux/macOS, usar

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Dataset

Se usó la versión oficial Fruits-360 100x100 y se conservaron las particiones `Training` y `Test` originales. La procedencia, versión y selección están documentadas en `data/README.md` y los conteos en `data/manifest.csv`.


## Experimentos locales con PCA y KNN

Con las características generadas, ejecutar desde la raíz del proyecto

```powershell
python -m src.experiments
```

El comando compara valores de `k` 3, 5, 7 y 9. Ajusta el escalador y PCA solo con la partición de entrenamiento. Los resultados se guardan en `results/validation/` y el modelo seleccionado en `models/validation_selected.joblib`. El notebook `notebooks/03_experimentacion.ipynb` presenta las gráficas y las métricas.

La ejecución local comparó 64 combinaciones. Se seleccionó el mayor F1 macro en validación. La configuración elegida combina color y forma con pesos que compensan sus distintas cantidades de columnas, retiene el 90 % de varianza mediante PCA y usa KNN con `k=3`. PCA produjo 44 componentes y explicó aproximadamente el 90,16 % de la varianza de entrenamiento.

En validación se obtuvo exactitud 0,663 y F1 macro 0,606. La sensibilidad para plátano fue 0,345 y para naranja 0,396. Estas clases requieren especial atención. La comparación con color y forma equilibrados sin PCA obtuvo F1 macro 0,582.

La ampliación de configuraciones se decidió después de observar una primera comparación sobre la misma validación. La selección es exploratoria y puede favorecer configuraciones adaptadas a esa partición. `Test` sigue reservado. Los tiempos registrados corresponden a este equipo y excluyen la lectura y segmentación de imágenes. El procesamiento y los experimentos se realizaron localmente.

## Modelo y evaluación final local

La configuración seleccionada se reajustó con las 35.016 imágenes de `Training`. El modelo se guarda en `models/final_pipeline.joblib`. Incluye el escalador, el equilibrio entre color y forma, PCA y KNN.

La evaluación de las 11.646 imágenes de `Test` quedó en `results/final/`. El modelo obtuvo exactitud 0,99596 y F1 macro 0,99732. PCA retuvo 38 componentes y explicó el 90,24 % de la varianza de entrenamiento. Los detalles por clase y la matriz de confusión están en el informe JSON y el CSV de esa carpeta. El notebook `notebooks/04_evaluacion_final.ipynb` presenta las gráficas.

La validación reservó subclases completas y obtuvo un F1 macro de 0,606. Las 61 subclases de `Test` también aparecen en `Training` y las imágenes de una misma fruta pueden ser muy similares. La diferencia entre evaluaciones limita las conclusiones sobre variedades nuevas y fotos domésticas. La configuración se mantuvo fija después de observar `Test`.

El procesamiento de `Test` tardó 13,73 s y la predicción del lote 0,62 s en este equipo. La predicción individual se midió con 32 vectores de entrenamiento y tuvo una mediana de 4,29 ms. Estos tiempos de predicción excluyen lectura y segmentación de imágenes.

El comando `python -m src.final_evaluation` genera el modelo y la evaluación cuando aún no existen. Para reproducir la ejecución en otra ubicación se pueden indicar `--model` y `--results`. El comando conserva los resultados existentes por defecto.

## Aplicación Streamlit

Con el entorno virtual activo, ejecutar desde la raíz del proyecto

```powershell
python -m streamlit run app.py
```

La aplicación abre en el navegador local. Permite clasificar una foto o un lote, descargar registros CSV y consultar estadísticas de la sesión. Las imágenes se procesan en memoria y los registros se conservan durante la sesión de Streamlit.

El video de presentación está en `docs/video-presentación.mp4` en la copia local y se excluye de Git por su tamaño; entrégalo como archivo separado o mediante el medio que indique el curso.

### Modelo revisado de la aplicación

La aplicación usa `models/revised_pipeline.joblib`. El modelo combina las características de Fruits-360 con imágenes de entrenamiento de FruitSeg30, conserva el 95 % de la varianza con PCA y utiliza KNN con nueve vecinos y votos compensados por frecuencia de clase. FruitSeg30 aporta imágenes segmentadas por máscara, compuestas sobre fondo blanco antes de extraer las mismas características que usa la aplicación. Los detalles de procedencia, licencia, mapeo y conteos están en `data/README.md`.

La predicción aplica además salvaguardas basadas en las características: descarta una predicción de naranja cuando casi no hay píxeles del tono naranja, corrige algunas siluetas de pera que el modelo etiqueta como manzana o plátano y reconoce una manzana roja cuando una predicción de pera coincide con rojo saturado y una silueta redondeada. Una señal naranja intensa y redondeada puede prevalecer sobre KNN. Estas reglas forman parte de la inferencia y también se aplican al generar el informe.

La validación por subclases reservadas de Fruits-360 y la partición de FruitSeg30 se informan por separado en `results/revised/validation.json`. FruitSeg30 tiene 65 imágenes en su partición de evaluación y debe interpretarse como evidencia complementaria acotada, no como garantía de precisión para fotos domésticas. La selección de parámetros fue exploratoria; el resultado de Test publicado corresponde al modelo inicial y no debe atribuirse al modelo revisado.

Para regenerar el modelo revisado, las características de Training y el conjunto complementario deben estar preparados localmente. El archivo parquet de FruitSeg30 no se versiona en Git. Con el entorno activo, ejecutar

```powershell
python -m src.revised_model
```

El informe queda en `results/revised/validation.json`. Para fotografías propias, use una sola fruta entera sobre fondo uniforme, sin hojas ni objetos superpuestos. Una foto con fruta cortada o varias frutas puede producir una clasificación incorrecta.

Las secciones académicas presentan los objetivos, el origen de los datos, el pipeline, el diseño UML, los resultados y las limitaciones. La clasificación admite JPG, PNG y WebP de hasta 15 MB por imagen. Funciona mejor con una fruta entera sobre un fondo uniforme.

Para ejecutar la aplicación se incluyen el modelo final y los resúmenes necesarios de `results/`. El dataset original y las predicciones individuales permanecen fuera de Git. Si se necesitan regenerar los artefactos, seguir las etapas de extracción, experimentación y evaluación descritas arriba. El modelo requiere las versiones de `requirements.txt`.
