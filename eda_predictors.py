"""EDA y preparación segura de predictores.

El módulo lee la tabla *etiquetada* producida por los ejercicios 1 y 2 y no
emplea bandas ni índices usados por CyanoLakes como entradas del modelo.
Ejecutar ``python eda_predictors.py`` después de crear
``outputs/tables/ml_pixels_with_label.csv.gz``.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
LABELLED_DATASET = TABLE_DIR / "ml_pixels_with_label.csv.gz"
READY_DATASET = TABLE_DIR / "ml_pixels_model_ready.csv.gz"

# Esta tupla es la definición canónica de X para los ejercicios posteriores.
TRAINING_COLUMNS = ("b06", "x_utm", "y_utm", "sin_dia_anual", "cos_dia_anual", "lake_code")
REQUIRED_COLUMNS = {
    "lake", "x_utm", "y_utm", "date", "b06", "cianobacteria_ug_l", "cyano_alta"
}
FORBIDDEN_COLUMNS = (
    "B02", "B03", "B04", "B05", "B07", "B08", "B8A", "B11", "B12",
    "NDVI", "NDWI", "CyanoLakes_index", "cianobacteria_ug_l", "cyano_alta",
)
LAKE_CODES = {"amatitlan": 0, "atitlan": 1}


def add_predictors(frame: pd.DataFrame) -> pd.DataFrame:
    """Agrega predictores temporales y la codificación fija de lago."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")
    result = frame.copy()
    dates = pd.to_datetime(result["date"], format="%Y-%m-%d", errors="raise")
    day = dates.dt.dayofyear
    angle = 2 * np.pi * day / 365.25
    result["sin_dia_anual"] = np.sin(angle).astype("float32")
    result["cos_dia_anual"] = np.cos(angle).astype("float32")
    normalized_lake = result["lake"].astype(str).str.lower()
    unknown = sorted(set(normalized_lake) - set(LAKE_CODES))
    if unknown:
        raise ValueError(f"Lagos no contemplados por la codificación: {unknown}")
    result["lake_code"] = normalized_lake.map(LAKE_CODES).astype("int8")
    return result


def _summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Resumen numérico y faltantes, global y desagregado por lago/clase."""
    variables = ["b06", "x_utm", "y_utm"]
    rows = []
    for scope, group in [("global", frame), *[(f"lake={lake}", sub) for lake, sub in frame.groupby("lake")],
                         *[(f"class={label}", sub) for label, sub in frame.groupby("cyano_alta")]]:
        for variable in variables:
            series = group[variable]
            q = series.quantile([.01, .25, .5, .75, .99])
            rows.append({"scope": scope, "variable": variable, "n": len(series),
                         "missing_pct": 100 * series.isna().mean(), "min": series.min(),
                         "p01": q.loc[.01], "p25": q.loc[.25], "median": q.loc[.5],
                         "p75": q.loc[.75], "p99": q.loc[.99], "max": series.max()})
    return pd.DataFrame(rows)


def _sample(frame: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if len(frame) <= max_rows:
        return frame.copy()
    return frame.sample(n=max_rows, random_state=seed)


def _make_figures(frame: pd.DataFrame) -> None:
    """Crea figuras ligeras a partir de una muestra reproducible."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sample = _sample(frame, max_rows=100_000, seed=20260820)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for (lake, label), group in sample.groupby(["lake", "cyano_alta"]):
        axes[0].hist(group["b06"], bins=60, density=True, alpha=.42,
                     label=f"{lake}, clase {label}")
    axes[0].set(title="Distribución de B06 por lago y clase", xlabel="Reflectancia B06", ylabel="Densidad")
    axes[0].legend(fontsize=7)
    counts = frame.groupby(["lake", "date", "cyano_alta"]).size().rename("pixels").reset_index()
    for (lake, label), group in counts.groupby(["lake", "cyano_alta"]):
        axes[1].plot(pd.to_datetime(group["date"]), group["pixels"], marker="o", ms=3,
                     label=f"{lake}, clase {label}")
    axes[1].set(title="Píxeles por fecha", xlabel="Fecha", ylabel="Píxeles")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend(fontsize=7)
    fig.savefig(FIGURE_DIR / "eda_distribuciones_b06_y_fechas.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    colors = sample["cyano_alta"].map({0: "#2c7fb8", 1: "#d7301f"})
    ax.scatter(sample["x_utm"], sample["y_utm"], c=colors, s=1, alpha=.35, linewidths=0)
    ax.set(title="Muestra espacial de la etiqueta", xlabel="x UTM (m)", ylabel="y UTM (m)")
    fig.savefig(FIGURE_DIR / "eda_muestra_espacial_etiqueta.png", dpi=180)
    plt.close(fig)

    correlation_columns = ["b06", "x_utm", "y_utm", "sin_dia_anual", "cos_dia_anual", "lake_code"]
    corr = sample[correlation_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="Correlación de Pearson")
    ax.set_title("Correlaciones: predictores permitidos")
    fig.savefig(FIGURE_DIR / "eda_correlaciones_predictores_permitidos.png", dpi=180)
    plt.close(fig)
    corr.to_csv(TABLE_DIR / "eda_correlaciones_predictores_permitidos.csv")


def _write_predictor_documentation() -> None:
    admitted = [
        ("b06", "Reflectancia Sentinel-2 B06 (red-edge)", "raster", "sin transformación; remuestreada a 10 m", "reflectancia", "20 m original / 10 m de trabajo", "Banda espectral no usada por CyanoLakes; proxy independiente de condiciones ópticas."),
        ("x_utm", "Coordenada este", "numérico continuo", "sin transformación", "m, EPSG:32615", "10 m", "Captura gradientes geográficos dentro del lago."),
        ("y_utm", "Coordenada norte", "numérico continuo", "sin transformación", "m, EPSG:32615", "10 m", "Captura gradientes geográficos dentro del lago."),
        ("sin_dia_anual", "Componente cíclica anual", "numérico continuo", "sin(2π·día/365.25)", "adimensional", "por fecha", "Representa estacionalidad sin salto artificial entre diciembre y enero."),
        ("cos_dia_anual", "Componente cíclica anual", "numérico continuo", "cos(2π·día/365.25)", "adimensional", "por fecha", "Complementa la fase estacional."),
        ("lake_code", "Lago", "categórico codificado", "amatitlan=0; atitlan=1", "código", "por observación", "Distingue contextos lacustres; debe interpretarse con validación entre lagos."),
    ]
    allowed = pd.DataFrame(admitted, columns=["variable", "significado", "tipo", "transformacion", "unidad", "resolucion", "justificacion"])
    excluded = pd.DataFrame({"variable": FORBIDDEN_COLUMNS, "admitido_en_X": False,
                             "razon": "Insumo, índice, salida o transformación dependiente de CyanoLakes (fuga de información)."})
    allowed.assign(admitido_en_X=True).to_csv(TABLE_DIR / "diccionario_predictores.csv", index=False)
    pd.concat([allowed[["variable"]].assign(admitido_en_X=True, razon="Predictor independiente permitido."), excluded], ignore_index=True).to_csv(
        TABLE_DIR / "predictores_admitidos_excluidos.csv", index=False)
    schema = {"training_columns": list(TRAINING_COLUMNS), "target": "cyano_alta", "lake_encoding": LAKE_CODES,
              "warning": "Las coordenadas pueden inflar resultados aleatorios por autocorrelación espacial; interpretar con validación espacial, temporal y entre lagos.",
              "external_climate": "No se integró clima: no hay una observación externa diaria verificada para cada combinación lago-fecha."}
    (TABLE_DIR / "esquema_entrenamiento.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")


def run(dataset_path: Path = LABELLED_DATASET) -> Path:
    """Ejecuta los productos del avance 3 y devuelve la tabla lista para modelado."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"No existe la tabla etiquetada: {dataset_path}")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(dataset_path, compression="infer")
    frame = add_predictors(frame)
    invalid = frame[list(TRAINING_COLUMNS) + ["cyano_alta"]].isna().any(axis=1)
    if invalid.any():
        raise ValueError(f"Hay {invalid.sum()} filas con faltantes en X o etiqueta; revisar la limpieza del ejercicio 1.")
    _summary(frame).to_csv(TABLE_DIR / "resumen_eda.csv", index=False)
    frame.groupby(["lake", "date", "cyano_alta"]).size().rename("pixels").reset_index().to_csv(
        TABLE_DIR / "clases_por_lago_fecha.csv", index=False)
    _write_predictor_documentation()
    _make_figures(frame)
    model_frame = frame[["lake", "date", *TRAINING_COLUMNS, "cyano_alta"]]
    model_frame.to_csv(READY_DATASET, index=False, compression="gzip")
    return READY_DATASET


if __name__ == "__main__":
    output = run()
    print(f"EDA y preparación de predictores completadas: {output}")
