# Datos de AgroSort

Fuente: [Fruits-360 100x100](https://github.com/fruits-360/fruits-360-100x100), repositorio oficial. El dataset declara licencia CC BY-SA 4.0; citar a Mihai Oltean y conservar atribución/licencia al redistribuir derivados.

- Versión del dataset observada en el README del commit descargado: `2026.12.14.0`.
- Commit de origen: `4a3e02797b3c954df5e694d521017fb6d0191152`.
- Subconjunto: carpetas de manzanas, plátanos, naranjas y peras en las particiones oficiales `Training` y `Test`.
- `Orange peeled 1` se excluyó porque el objetivo inicial es fruta entera y esa clase no representa una naranja entera.
- Conteos por subclase, partición y etiqueta general: `manifest.csv`.
- Las imágenes originales se conservan sin cambios. Las características derivadas se guardan en `data/processed/`.

Las etiquetas de carpeta se agrupan por prefijo para obtener cuatro clases generales (`Apple`, `Banana`, `Orange`, `Pear`). La selección incluye las subvariedades publicadas con esos prefijos, incluidas las carpetas numéricas. Las imágenes de Fruits-360 tienen fondo blanco y se capturaron en condiciones controladas; el conjunto sirve para desarrollar y comparar el método, pero no demuestra generalización a condiciones industriales.

Los datos están en `data/raw/fruits360-source/` como clon parcial disperso (sparse checkout). Para reproducirlo desde la raíz del proyecto en PowerShell, usar el manifiesto versionado para seleccionar las carpetas exactas y fijar el commit de esta ejecución:

```powershell
$datasetPath = 'data/raw/fruits360-source'
git clone --filter=blob:none --no-checkout https://github.com/fruits-360/fruits-360-100x100.git $datasetPath
Push-Location $datasetPath
git sparse-checkout init --cone
$folders = Import-Csv ..\..\manifest.csv | ForEach-Object { "$($_.split)/$($_.class_folder)" } | Sort-Object -Unique
git sparse-checkout set $folders
git checkout 4a3e02797b3c954df5e694d521017fb6d0191152
Pop-Location
```

En Linux/macOS, usar el equivalente de `git sparse-checkout` o descargar únicamente las carpetas listadas en `manifest.csv` desde el mismo commit. No agregar las imágenes a Git del proyecto. Si se actualiza el repositorio, volver a registrar versión, commit y conteos.


## Complemento de imágenes con máscaras

AgroSort utiliza además el subconjunto de cuatro clases de FruitSeg30. La fuente oficial es [FruitSeg30 en Mendeley Data](https://data.mendeley.com/datasets/vkht8pfsp3/3), versión 3, DOI `10.17632/vkht8pfsp3.3`, licencia CC BY 4.0. Citar a Shamrat et al. (2024), *FruitSeg30_Segmentation dataset & mask annotations*, Data in Brief 56, 110821.

El parquet público reempaquetado por AgML se conserva en `data/raw/fruitseg30/train-00000-of-00001.parquet` y no se agrega a Git. Para volver a descargarlo, guardar este archivo en esa ruta:

```text
https://huggingface.co/datasets/Project-AgML/fruitseg30_segmentation/resolve/main/data/train-00000-of-00001.parquet
```

El importador toma las subclases Apple Gala y Apple Golden Delicious como `Apple`, más Banana, Orange y White Pear. Sus máscaras se usan para componer cada fruta sobre blanco; después se aplican el mismo ajuste de tamaño, segmentación y extracción de características que en la inferencia. El archivo fuente contiene 122 manzanas, 82 plátanos, 83 naranjas y 41 peras. Se reserva una partición estratificada del 20 % para informar una evaluación complementaria. No se mezcla con la validación reservada de Fruits-360.

La licencia requiere atribución al redistribuir el conjunto o derivados. El archivo original y los datos procesados permanecen fuera de Git.

## Matriz de características y validación

Desde la raíz del proyecto, con el entorno virtual activo, ejecutar

```powershell
python -m src.build_features
```

En Linux se utiliza el mismo comando después de activar `.venv/bin/activate`. El comando lee únicamente `Training`, aplica la segmentación y genera los archivos en `data/processed/`.

- `training_features.npz` contiene la matriz `X` y los nombres de sus 159 columnas.
- `training_index.csv` conserva el orden de las filas, la ruta de cada imagen, su etiqueta y su partición.
- `segmentation_failures.csv` registra imágenes que no pudieron procesarse.
- `feature_metadata.json` guarda la semilla, las subclases de validación y la procedencia.

Se reservan subclases completas por etiqueta usando la semilla 42. Así se reduce el riesgo de compartir imágenes muy parecidas entre entrenamiento y validación. La validación evalúa variedades reservadas y puede ser más difícil que una división aleatoria de imágenes. No garantiza independencia entre todas las capturas.

En esta ejecución se procesaron 35.016 imágenes sin fallos detectados. La partición contiene 27.937 imágenes de entrenamiento y 7.079 de validación. `Test` permanece reservado. La ausencia de fallos detectados no garantiza que todas las máscaras sean correctas.
