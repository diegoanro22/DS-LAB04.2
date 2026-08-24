# EDA y conjunto de predictores

El análisis se ejecuta desde las celdas de Ejercicio 3 de `Lab4P2.ipynb` una vez
que los ejercicios 1 y 2 hayan generado `outputs/tables/ml_pixels_with_label.csv.gz`.
No descarga datos ni modifica los resultados de las demás etapas.

## Columnas publicadas para entrenamiento

`X = [b06, x_utm, y_utm, sin_dia_anual, cos_dia_anual, lake_code]`

La variable respuesta es `cyano_alta`. `cianobacteria_ug_l` se conserva fuera
de `X`: sirve únicamente para crear y describir la etiqueta.

## Productos

- `outputs/tables/resumen_eda.csv`: rangos, cuantiles y faltantes de
  B06 y coordenadas, globales, por lago y por clase.
- `outputs/tables/clases_por_lago_fecha.csv`: variación de clases por
  fecha y lago.
- `outputs/tables/eda_correlaciones_predictores_permitidos.csv` y tres
  figuras reproducibles en `outputs/figures/`.
- `outputs/tables/diccionario_predictores.csv` y
  `predictores_admitidos_excluidos.csv`: justificación y control de
  fuga de información.
- `outputs/tables/esquema_entrenamiento.json`: lista canónica de X y
  codificación fija `amatitlan=0`, `atitlan=1`.
- `outputs/tables/ml_pixels_model_ready.csv.gz`: tabla con metadatos, los seis
  predictores permitidos y la etiqueta; no contiene variables con fuga.

## Texto para el informe

Se analizaron B06, coordenadas UTM, fecha y lago, además de la etiqueta solo
con fines descriptivos. B06 es la única banda espectral permitida porque no es
un insumo del algoritmo CyanoLakes que produjo la etiqueta. La fecha se
representa con seno y coseno del día anual para preservar su naturaleza cíclica,
y el lago se codifica de forma fija y reproducible. Las coordenadas constituyen
información geográfica válida, aunque la autocorrelación espacial puede inflar
las métricas de una división aleatoria. Por ello, los resultados deben
complementarse con validación espacial, temporal y de transferencia entre
lagos. No se añadieron variables climáticas: no se dispone de una observación
externa diaria verificada para cada combinación lago-fecha, por lo que usar
promedios anuales introduciría una correspondencia temporal inválida.

## Explicabilidad, mapas e informe final

Tras ejecutar los ejercicios 4 y 5, ejecute la última sección del notebook (o
`python final_analysis.py`). El modelo final se selecciona por *recall* medio
en las validaciones no aleatorias, porque los falsos negativos son el error
ambiental prioritario; F1 y ROC-AUC solo resuelven empates reproducibles.

El cierre genera importancia por permutación y SHAP usando solo los seis
predictores permitidos; mapas agregados por lago de probabilidad, clase
observada, acierto, falsos positivos y falsos negativos; y
`output/pdf/Informe_Final_Lab4P2.pdf`. La escala de probabilidad es común a
ambos lagos: 0, .25, .50, .75 y 1.

La probabilidad modelada describe un patrón predictivo condicionado a B06,
ubicación, fecha y lago; no demuestra causalidad ambiental. B03, B04, B08,
NDVI, NDWI, `cianobacteria_ug_l`, la etiqueta y las bandas/transformaciones de
CyanoLakes se mantienen fuera de X.
