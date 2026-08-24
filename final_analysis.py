"""Explicabilidad, mapas e informe final.

Ejecutar después de las celdas de los ejercicios 1-5. X se limita siempre a
B06, coordenadas UTM, fecha cíclica y código de lago.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd()
TABLES, FIGURES, PDF_DIR = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures", ROOT / "output" / "pdf"
MODEL_DATA = TABLES / "ml_pixels_model_ready.csv.gz"
LABELLED_DATA = TABLES / "ml_pixels_with_label.csv.gz"
X = ["b06", "x_utm", "y_utm", "sin_dia_anual", "cos_dia_anual", "lake_code"]
LAKE_CODES, SEED, CHUNK, MAX_TRAIN = {"amatitlan": 0, "atitlan": 1}, 20260820, 500_000, 240_000


def add_predictors(frame: pd.DataFrame) -> pd.DataFrame:
    """Añade las dos transformaciones cíclicas y una codificación de lago fija."""
    required = {"lake", "date", "b06", "x_utm", "y_utm", "cyano_alta"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")
    out = frame.copy()
    day = pd.to_datetime(out["date"], format="%Y-%m-%d", errors="raise").dt.dayofyear
    out["sin_dia_anual"] = np.sin(2 * np.pi * day / 365.25).astype("float32")
    out["cos_dia_anual"] = np.cos(2 * np.pi * day / 365.25).astype("float32")
    lake = out["lake"].astype(str).str.lower()
    unknown = sorted(set(lake) - set(LAKE_CODES))
    if unknown:
        raise ValueError(f"Lagos no contemplados: {unknown}")
    out["lake_code"] = lake.map(LAKE_CODES).astype("int8")
    return out


def model_factory(name: str):
    models = {
        "Regresión logística": lambda: Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=.1, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=150, max_features="sqrt", min_samples_leaf=5, max_depth=12,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=2),
        "Gradient Boosting": lambda: GradientBoostingClassifier(
            n_estimators=120, max_depth=2, min_samples_leaf=5, subsample=.8,
            learning_rate=.1, random_state=SEED),
    }
    if name not in models:
        raise ValueError(f"Modelo desconocido: {name}")
    return models[name]()


def select_model() -> tuple[str, pd.DataFrame]:
    """Prioriza recall de validaciones que no son aleatorias; desempates explícitos."""
    path = TABLES / "validacion_comparacion_estrategias.csv"
    if not path.exists():
        raise FileNotFoundError(f"Falta {path}; ejecute primero la sección de validación.")
    metrics = pd.read_csv(path)
    metrics = metrics[(metrics.validation != "aleatoria") & metrics.metric.isin(["recall", "f1", "roc_auc"])]
    ranking = metrics.pivot_table(index="model", columns="metric", values="mean", aggfunc="mean").reset_index()
    if not {"recall", "f1", "roc_auc"}.issubset(ranking):
        raise ValueError("La comparación de validaciones no contiene recall, F1 y ROC-AUC.")
    ranking = ranking.sort_values(["recall", "f1", "roc_auc", "model"], ascending=[False, False, False, True], ignore_index=True)
    ranking["regla"] = "Mayor recall medio no aleatorio; F1 y ROC-AUC resuelven empates"
    ranking.to_csv(TABLES / "seleccion_modelo_final.csv", index=False)
    return ranking.loc[0, "model"], ranking


def stratified_sample() -> pd.DataFrame:
    if not MODEL_DATA.exists():
        raise FileNotFoundError(f"Falta {MODEL_DATA}; ejecute Ejercicio 3.")
    counts: dict[int, int] = {}
    for part in pd.read_csv(MODEL_DATA, compression="gzip", usecols=["cyano_alta"], chunksize=CHUNK):
        for label, count in part.cyano_alta.value_counts().items():
            counts[int(label)] = counts.get(int(label), 0) + int(count)
    if set(counts) != {0, 1}:
        raise ValueError(f"Se requieren ambas clases: {counts}")
    total = sum(counts.values())
    quota = {label: min(n, round(MAX_TRAIN * n / total)) for label, n in counts.items()}
    quota[1] += min(MAX_TRAIN - sum(quota.values()), counts[1] - quota[1])
    candidates = []
    for chunk_id, part in enumerate(pd.read_csv(MODEL_DATA, compression="gzip", usecols=X + ["cyano_alta"], chunksize=CHUNK)):
        for label, target in quota.items():
            group = part[part.cyano_alta == label]
            n = min(len(group), max(1, int(np.ceil(target * len(group) / counts[label]))))
            if n:
                candidates.append(group.sample(n=n, random_state=SEED + chunk_id * 10 + label))
    candidates = pd.concat(candidates, ignore_index=True)
    result = pd.concat([g.sample(n=quota[int(label)], random_state=SEED + int(label))
                        for label, g in candidates.groupby("cyano_alta")], ignore_index=True)
    return result.sample(frac=1, random_state=SEED).reset_index(drop=True)


def train_final(name: str):
    data = stratified_sample()
    train, test = train_test_split(data, test_size=.20, stratify=data.cyano_alta, random_state=SEED)
    model = model_factory(name)
    model.fit(train[X], train.cyano_alta.astype("int8"))
    probability = model.predict_proba(test[X])[:, 1]
    prediction = (probability >= .5).astype("int8")
    result = {"model": name, "n_train": len(train), "n_interpretation_test": len(test),
              "recall": recall_score(test.cyano_alta, prediction), "f1": f1_score(test.cyano_alta, prediction),
              "accuracy": accuracy_score(test.cyano_alta, prediction), "roc_auc": roc_auc_score(test.cyano_alta, probability)}
    pd.DataFrame([result]).to_csv(TABLES / "metricas_modelo_final.csv", index=False)
    return model, test, result


def explain(model, test: pd.DataFrame, name: str) -> pd.DataFrame:
    """Importancia global (permutación) y SHAP Summary Plot sin columnas prohibidas."""
    sample = test.sample(n=min(20_000, len(test)), random_state=SEED)
    result = permutation_importance(model, sample[X], sample.cyano_alta, scoring="recall", n_repeats=8,
                                    random_state=SEED, n_jobs=2)
    importance = pd.DataFrame({"variable": X, "importance_mean": result.importances_mean,
                               "importance_std": result.importances_std}).sort_values("importance_mean", ascending=False)
    importance["metric"] = "disminución de recall por permutación"
    importance.to_csv(TABLES / "importancia_permutacion.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.barh(importance.variable, importance.importance_mean, xerr=importance.importance_std, color="#2878b5")
    ax.invert_yaxis(); ax.set(title=f"Importancia global - {name}", xlabel="Disminución de recall")
    fig.savefig(FIGURES / "importancia_permutacion.png", dpi=180); plt.close(fig)
    try:
        import shap
    except ImportError as error:
        raise ImportError("Falta shap. Instale requirements.txt antes de continuar.") from error
    shap_data = test[X].sample(n=min(5_000, len(test)), random_state=SEED)
    if isinstance(model, Pipeline):
        transformed = model.named_steps["scale"].transform(shap_data)
        values = shap.LinearExplainer(model.named_steps["model"], transformed).shap_values(transformed)
        features = pd.DataFrame(transformed, columns=X)
    else:
        values, features = shap.TreeExplainer(model).shap_values(shap_data), shap_data
    if isinstance(values, list):
        values = values[-1]
    plt.figure(figsize=(9, 5.5)); shap.summary_plot(values, features, feature_names=X, show=False, plot_type="dot")
    plt.title(f"SHAP Summary Plot - {name}"); plt.tight_layout()
    plt.savefig(FIGURES / "shap_summary.png", dpi=180, bbox_inches="tight"); plt.close()
    return importance


def grid_specs() -> dict[str, tuple[float, float, int, int]]:
    """Establece una grilla de 10 m por lago sin cargar el dataset completo."""
    bounds: dict[str, list[float]] = {}
    for part in pd.read_csv(LABELLED_DATA, compression="gzip", usecols=["lake", "x_utm", "y_utm"], chunksize=CHUNK):
        for lake, group in part.groupby("lake"):
            current = [group.x_utm.min(), group.x_utm.max(), group.y_utm.min(), group.y_utm.max()]
            bounds[lake] = current if lake not in bounds else [min(bounds[lake][0], current[0]), max(bounds[lake][1], current[1]), min(bounds[lake][2], current[2]), max(bounds[lake][3], current[3])]
    return {lake: (xmin, ymax, int(round((xmax-xmin)/10))+1, int(round((ymax-ymin)/10))+1)
            for lake, (xmin, xmax, ymin, ymax) in bounds.items()}


def map_arrays(spec):
    xmin, ymax, width, height = spec
    return {name: np.zeros((height, width), dtype="float32") for name in ["n", "prob", "label", "tp", "tn", "fp", "fn"]}


def map_all_observations(model) -> pd.DataFrame:
    """Predice cada píxel válido y agrega resultados temporalmente por posición."""
    if not LABELLED_DATA.exists():
        raise FileNotFoundError(f"Falta {LABELLED_DATA}; ejecute Ejercicios 1 y 2.")
    specs = grid_specs(); grids = {lake: map_arrays(spec) for lake, spec in specs.items()}
    for part in pd.read_csv(LABELLED_DATA, compression="gzip", chunksize=CHUNK):
        part = add_predictors(part).reset_index(drop=True)
        if part[X + ["cyano_alta"]].isna().any().any():
            raise ValueError("Hay faltantes en X o en la etiqueta.")
        probability = model.predict_proba(part[X])[:, 1].astype("float32")
        observed, prediction = part.cyano_alta.to_numpy(dtype="int8"), probability >= .5
        for lake, group in part.groupby("lake", sort=False):
            pos = group.index.to_numpy()
            xmin, ymax, width, height = specs[lake]
            col = np.rint((group.x_utm.to_numpy()-xmin)/10).astype("int32")
            row = np.rint((ymax-group.y_utm.to_numpy())/10).astype("int32")
            valid = (row >= 0) & (row < height) & (col >= 0) & (col < width)
            row, col, pos = row[valid], col[valid], pos[valid]
            target = grids[lake]
            np.add.at(target["n"], (row, col), 1); np.add.at(target["prob"], (row, col), probability[pos])
            np.add.at(target["label"], (row, col), observed[pos])
            np.add.at(target["tp"], (row, col), (prediction[pos] & (observed[pos] == 1)).astype("int8"))
            np.add.at(target["tn"], (row, col), ((~prediction[pos]) & (observed[pos] == 0)).astype("int8"))
            np.add.at(target["fp"], (row, col), (prediction[pos] & (observed[pos] == 0)).astype("int8"))
            np.add.at(target["fn"], (row, col), ((~prediction[pos]) & (observed[pos] == 1)).astype("int8"))
    results = []
    for lake, grid in grids.items():
        n = grid["n"]
        with np.errstate(invalid="ignore", divide="ignore"):
            prob, label = grid["prob"]/n, grid["label"]/n
            accuracy, fp, fn = (grid["tp"]+grid["tn"])/n, grid["fp"]/n, grid["fn"]/n
        mask = n == 0
        for field in (prob, label, accuracy, fp, fn): field[mask] = np.nan
        xmin, ymax, _, _ = specs[lake]; row, col = np.nonzero(~mask)
        table = pd.DataFrame({"lake": lake, "x_utm": xmin+col*10, "y_utm": ymax-row*10,
                              "n_observaciones": n[row, col].astype("int32"), "probabilidad_media": prob[row, col],
                              "frecuencia_cyano_alta": label[row, col], "acierto": accuracy[row, col],
                              "falso_positivo": fp[row, col], "falso_negativo": fn[row, col]})
        table.to_csv(TABLES / f"mapa_agregado_{lake}.csv.gz", index=False, compression="gzip")
        np.savez_compressed(TABLES / f"grilla_{lake}.npz", xmin=xmin, ymax=ymax, resolution=10,
                            n=n, probability=prob, observed=label, accuracy=accuracy, fp=fp, fn=fn)
        plot_maps(lake, prob, label, accuracy, fp, fn, xmin, ymax)
        results.append(table)
    result = pd.concat(results, ignore_index=True)
    result.to_csv(TABLES / "resumen_mapas_y_errores.csv.gz", index=False, compression="gzip")
    return result


def plot_maps(lake, prob, observed, accuracy, fp, fn, xmin, ymax):
    cmap, norm = ListedColormap(["#2166ac", "#67a9cf", "#fddbc7", "#b2182b"]), BoundaryNorm([0,.25,.50,.75,1], 4)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    extent = [xmin, xmin+prob.shape[1]*10, ymax-prob.shape[0]*10, ymax]
    fields = [(prob, "Probabilidad media", cmap, norm), (observed, "Frecuencia observada de clase alta", "magma", None),
              (accuracy, "Acierto", "viridis", None), (fp, "Falso positivo", "Oranges", None), (fn, "Falso negativo", "Reds", None)]
    for ax, (values, title, palette, scale) in zip(axes.flat, fields):
        image = ax.imshow(values, extent=extent, origin="upper", cmap=palette, norm=scale,
                          vmin=None if scale else 0, vmax=None if scale else 1)
        ax.set(title=title, xlabel="x UTM (m)", ylabel="y UTM (m)")
        colorbar = fig.colorbar(image, ax=ax, shrink=.82)
        if scale:
            colorbar.set_ticks([.125, .375, .625, .875])
            colorbar.set_ticklabels(["Muy baja", "Baja", "Alta", "Muy alta"])
    axes.flat[-1].axis("off")
    fig.suptitle(f"{lake}: probabilidad, referencia CyanoLakes y errores (agregado temporal)")
    fig.savefig(FIGURES / f"mapa_{lake}_probabilidades_errores.png", dpi=180); plt.close(fig)


def build_report(model_name: str, ranking: pd.DataFrame, metrics: dict) -> Path:
    """Genera el PDF con método, resultados, limitaciones y referencias."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as error:
        raise ImportError("Falta reportlab. Instale requirements.txt antes de continuar.") from error
    PDF_DIR.mkdir(parents=True, exist_ok=True); output = PDF_DIR / "Informe_Final_Lab4P2.pdf"
    styles = getSampleStyleSheet(); doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=1.6*cm, rightMargin=1.6*cm, topMargin=1.5*cm, bottomMargin=1.5*cm)
    story = [Paragraph("Laboratorio 4 - Parte 2: Datos geoespaciales y ML", styles["Title"]), Paragraph("Informe integrado", styles["Heading2"]),
             Paragraph("Metodología", styles["Heading1"]), Paragraph("La respuesta es cyano_alta (1 si la clorofila-a estimada por CyanoLakes es >= 10 ug/L). El conjunto X contiene solo B06, coordenadas UTM, seno/coseno del día anual y código de lago. Las bandas, índices y salida de CyanoLakes se excluyeron para evitar fuga de información.", styles["BodyText"]),
             Paragraph("Resultados y modelo final", styles["Heading1"]), Paragraph(f"Modelo final: <b>{model_name}</b>. Se maximizó el recall medio de las validaciones no aleatorias para reducir falsos negativos; F1 y ROC-AUC resolvieron empates. En la muestra de interpretación: recall={metrics['recall']:.3f}, F1={metrics['f1']:.3f}, ROC-AUC={metrics['roc_auc']:.3f}.", styles["BodyText"])]
    rows = [["Modelo", "Recall", "F1", "ROC-AUC"]] + [[r.model, f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.roc_auc:.3f}"] for r in ranking.itertuples()]
    table = Table(rows, repeatRows=1, colWidths=[7.2*cm, 2.5*cm, 2.5*cm, 2.5*cm])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1f4e79")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.25,colors.grey),("FONTSIZE",(0,0),(-1,-1),8),("ALIGN",(1,1),(-1,-1),"RIGHT")]))
    story += [table, Spacer(1,.3*cm)]
    comparison = pd.read_csv(TABLES / "validacion_comparacion_estrategias.csv")
    selected = comparison[(comparison.model == model_name) & comparison.metric.isin(["recall", "f1", "roc_auc"])]
    selected = selected.pivot_table(index="validation", columns="metric", values="mean", aggfunc="mean").reset_index()
    validation_rows = [["Experimento", "Recall", "F1", "ROC-AUC"]] + [[r.validation, f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.roc_auc:.3f}"] for r in selected.itertuples()]
    validation_table = Table(validation_rows, repeatRows=1, colWidths=[7.2*cm, 2.5*cm, 2.5*cm, 2.5*cm])
    validation_table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#557a95")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.25,colors.grey),("FONTSIZE",(0,0),(-1,-1),7.5),("ALIGN",(1,1),(-1,-1),"RIGHT")]))
    story += [Paragraph("El cuadro siguiente resume el mismo modelo en la particion aleatoria, GroupKFold espacial de 1 km, cronologia y transferencia entre lagos.", styles["BodyText"]), validation_table, Spacer(1,.3*cm)]
    for filename in ["importancia_permutacion.png", "shap_summary.png"]:
        path = FIGURES / filename
        if path.exists(): story += [Image(str(path), width=16*cm, height=9.5*cm), Spacer(1,.2*cm)]
    story += [Paragraph("Interpretación", styles["Heading1"]), Paragraph("B06, ubicación y tiempo describen asociaciones predictivas con la probabilidad del modelo; no prueban causalidad ambiental. La autocorrelación espacial puede inflar una partición aleatoria, de modo que los experimentos espacial, temporal y entre lagos son más realistas.", styles["BodyText"]), PageBreak(), Paragraph("Mapas y análisis de errores", styles["Heading1"])]
    for lake in ("amatitlan", "atitlan"):
        path = FIGURES / f"mapa_{lake}_probabilidades_errores.png"
        if path.exists(): story += [Paragraph(lake.capitalize(), styles["Heading2"]), Image(str(path), width=16*cm, height=9.8*cm), Spacer(1,.2*cm)]
    story += [Paragraph("Limitaciones y conclusiones", styles["Heading1"]), Paragraph("Los mapas agregan fechas distintas y representan una probabilidad/frecuencia media, no una medición instantánea. No se integró clima porque no se verificó una observación diaria externa por lago-fecha. La transferencia entre lagos y la evaluación a fechas futuras son las pruebas de utilidad operativa más exigentes.", styles["BodyText"]), Paragraph("Referencias", styles["Heading1"]), Paragraph("Kravitz, J. et al. (2020). CyanoLakes Chlorophyll-a NDCI Sentinel-2. Poikane, S. et al. (2014). Journal of Applied Ecology, doi:10.1111/1365-2664.12228.", styles["BodyText"])]
    doc.build(story); return output


def run() -> dict[str, Path]:
    TABLES.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    name, ranking = select_model(); model, test, metrics = train_final(name)
    explain(model, test, name); map_all_observations(model); report = build_report(name, ranking, metrics)
    manifest = TABLES / "analisis_final_manifest.json"
    manifest.write_text(json.dumps({"modelo_final": name, "predictores": X, "target": "cyano_alta", "reporte": str(report), "advertencia": "Los resultados son predictivos, no causales; X excluye insumos y salida de CyanoLakes."}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"reporte": report, "manifest": manifest}


if __name__ == "__main__":
    products = run()
    print("Análisis final completado:", *[str(p) for p in products.values()], sep="\n- ")
