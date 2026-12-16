# Fotos propias para ampliar el entrenamiento

Guarda aquí fotos con etiqueta conocida. El entrenamiento las incorpora al modelo de despliegue y las añade al ajuste usado para medir la validación de Fruits-360.

```text
data/custom/
├── Apple/
├── Banana/
├── Orange/
└── Pear/
```

Usa esos nombres exactos para las carpetas. Se aceptan imágenes JPG, JPEG, PNG y WebP. Cada foto debe mostrar principalmente una fruta entera. Incluye variación realista de iluminación, distancia, fondo y posición. Evita imágenes cortadas, varias frutas superpuestas, hojas que cubran gran parte de la fruta, marcas de agua y archivos duplicados.

Para corregir los errores actuales, agrega varias fotos de manzanas que se confundieron con peras y naranjas que se confundieron con peras. Añade también fotos de peras con aspecto o color parecido para que el clasificador aprenda el límite entre las clases. Mantén las etiquetas correctas y procura incluir más de una fruta física por clase.

Las fotografías son datos de entrenamiento y pueden revelar información del entorno. Esta carpeta se excluye de Git de forma predeterminada; el modelo regenerado y el informe sí se guardan en `models/` y `results/revised/`.

Después de agregar las fotos, activa `.venv` y ejecuta desde la raíz:

```powershell
python -m src.revised_model
```

El informe resultante muestra cuántos ejemplos propios se incorporaron por clase. La validación reportada sigue usando solo las subclases reservadas de Fruits-360, por lo que no mide directamente el rendimiento en estas fotos domésticas. Conviene conservar nuevas fotos etiquetadas como un conjunto propio y probarlas por separado.
