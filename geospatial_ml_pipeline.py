"""Pipeline reproducible de los ejercicios 1 y 2 del Laboratorio 4, Parte 2.

Lee B03/B04/B08 y el raster CyanoLakes de ../DS-LAB04.  B06 se descarga para
las mismas escenas y se guarda junto a los rasteres de la Parte 1; no se copia
la información original a este proyecto.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject, transform_geom

PROJECT_ROOT = Path(__file__).resolve().parent
PART1_ROOT = PROJECT_ROOT.parent / "DS-LAB04"
BOUNDARIES_PATH = PROJECT_ROOT / "data" / "lake_boundaries.geojson"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables"
LAKES = ("amatitlan", "atitlan")
TARGET_CRS = "EPSG:32615"
THRESHOLD_UG_L = 10.0


def scene_dates(lake: str) -> list[str]:
    folder = PART1_ROOT / "data" / "raw" / lake
    suffix = "_B03_B04_B08.tif"
    return sorted(p.name.removeprefix(f"{lake}_").removesuffix(suffix)
                  for p in folder.glob(f"{lake}_*{suffix}"))


def scene_paths(lake: str, iso_date: str) -> dict[str, Path]:
    raw = PART1_ROOT / "data" / "raw" / lake
    return {
        "raw": raw / f"{lake}_{iso_date}_B03_B04_B08.tif",
        "b06": raw / f"{lake}_{iso_date}_B06.tif",
        "cyano": PART1_ROOT / "data" / "cyano" / lake / f"{lake}_{iso_date}_cyano.tif",
    }


def load_boundaries() -> dict[str, dict]:
    """Carga los polígonos GeoJSON (EPSG:4326) y valida los dos lagos."""
    with BOUNDARIES_PATH.open(encoding="utf-8") as file:
        collection = json.load(file)
    result = {f.get("properties", {}).get("lake"): f.get("geometry")
              for f in collection.get("features", [])}
    if set(result) != set(LAKES) or any(g is None for g in result.values()):
        raise ValueError("lake_boundaries.geojson debe contener polígonos amatitlan y atitlan.")
    if any(g.get("type") not in {"Polygon", "MultiPolygon"} for g in result.values()):
        raise ValueError("Los límites deben ser Polygon o MultiPolygon.")
    return result


def validate_inputs() -> list[str]:
    errors: list[str] = []
    if not BOUNDARIES_PATH.exists():
        errors.append(f"Falta el límite: {BOUNDARIES_PATH}")
    else:
        try:
            load_boundaries()
        except (ValueError, json.JSONDecodeError) as error:
            errors.append(str(error))
    total = 0
    for lake in LAKES:
        dates = scene_dates(lake)
        total += len(dates)
        for iso_date in dates:
            for name, path in scene_paths(lake, iso_date).items():
                if not path.exists():
                    errors.append(f"Falta {name.upper()} para {lake}, {iso_date}: {path}")
    if total != 22:
        errors.append(f"Se esperaban 22 escenas B03/B04/B08 en Parte 1; se encontraron {total}.")
    return errors


def download_b06(connection, lake: str, iso_date: str, bounds: dict, overwrite: bool = False) -> Path:
    """Descarga B06 para una fecha oficial. Requiere una conexión openEO autenticada."""
    output = scene_paths(lake, iso_date)["b06"]
    if output.exists() and not overwrite:
        return output
    from datetime import timedelta
    output.parent.mkdir(parents=True, exist_ok=True)
    end = (date.fromisoformat(iso_date) + timedelta(days=1)).isoformat()
    cube = connection.load_collection(
        "SENTINEL2_L2A", spatial_extent=bounds, temporal_extent=[iso_date, end], bands=["B06"]
    )
    job = connection.create_job(cube.save_result(format="GTIFF"), title=f"Lab4P2 B06 {lake} {iso_date}")
    job.start_and_wait()
    job.download_results(str(output))
    return output


def normalized_difference(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(numerator.shape, np.nan, dtype="float32")
    np.divide(numerator, denominator, out=result,
              where=np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0))
    return result


def read_aligned(path: Path, shape: tuple[int, int], transform, crs) -> tuple[np.ndarray, bool]:
    """Devuelve una banda en la malla destino; B06 (20 m) se remuestrea a 10 m."""
    with rasterio.open(path) as source:
        if source.count != 1:
            raise ValueError(f"{path.name} debe tener una banda.")
        values = source.read(1, masked=True).astype("float32").filled(np.nan)
        same_grid = source.crs == crs and source.transform == transform and source.shape == shape
        if same_grid:
            return values, False
        if source.crs is None:
            raise ValueError(f"{path.name} no tiene CRS.")
        aligned = np.full(shape, np.nan, dtype="float32")
        reproject(values, aligned, src_transform=source.transform, src_crs=source.crs,
                  src_nodata=np.nan, dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
                  resampling=Resampling.bilinear)
        return aligned, True


def scene_frame(lake: str, iso_date: str, geometry: dict) -> tuple[pd.DataFrame, dict]:
    paths = scene_paths(lake, iso_date)
    with rasterio.open(paths["raw"]) as source:
        if source.count != 3 or str(source.crs) != TARGET_CRS:
            raise ValueError(f"{paths['raw'].name} debe tener B03/B04/B08 y CRS {TARGET_CRS}.")
        bands = source.read(masked=True).astype("float32")
        b03, b04, b08 = (b.filled(np.nan) for b in bands)
        raw_valid = ~np.ma.getmaskarray(bands).any(axis=0)
        shape, transform, crs = source.shape, source.transform, source.crs
    geom_utm = transform_geom("EPSG:4326", crs, geometry)
    in_lake = geometry_mask([geom_utm], out_shape=shape, transform=transform, invert=True)
    b06, b06_resampled = read_aligned(paths["b06"], shape, transform, crs)
    cyano, cyano_resampled = read_aligned(paths["cyano"], shape, transform, crs)
    ndvi = normalized_difference(b08 - b04, b08 + b04)
    ndwi = normalized_difference(b03 - b08, b03 + b08)

    finite_raw = raw_valid & np.isfinite(b03) & np.isfinite(b04) & np.isfinite(b08)
    finite_cyano = np.isfinite(cyano)
    finite_b06 = np.isfinite(b06)
    physical = (b03 >= 0) & (b04 >= 0) & (b08 >= 0) & (b06 >= 0) & (cyano >= 0)
    finite_indices = np.isfinite(ndvi) & np.isfinite(ndwi)
    valid = in_lake & finite_raw & finite_cyano & finite_b06 & physical & finite_indices
    rows, cols = np.nonzero(valid)
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    report = {
        "lake": lake, "date": iso_date, "pixels_total": int(valid.size),
        "pixels_outside_lake": int((~in_lake).sum()), "pixels_in_lake": int(in_lake.sum()),
        "discarded_raw_nodata_or_mask": int((in_lake & ~finite_raw).sum()),
        "discarded_cyano_nodata": int((in_lake & finite_raw & ~finite_cyano).sum()),
        "discarded_b06_nodata": int((in_lake & finite_raw & finite_cyano & ~finite_b06).sum()),
        "discarded_nonphysical_or_index": int((in_lake & finite_raw & finite_cyano & finite_b06 & ~(physical & finite_indices)).sum()),
        "pixels_valid": int(valid.sum()), "crs": str(crs),
        "resolution_m": float(abs(transform.a)), "b06_resampled_to_10m": b06_resampled,
        "cyano_resampled_to_10m": cyano_resampled,
    }
    return pd.DataFrame({"lake": lake, "x_utm": np.asarray(xs), "y_utm": np.asarray(ys),
                         "date": iso_date, "b03": b03[valid], "b04": b04[valid], "b06": b06[valid],
                         "b08": b08[valid], "ndvi": ndvi[valid], "ndwi": ndwi[valid],
                         "cianobacteria_ug_l": cyano[valid]}), report


def build_pixel_dataset() -> Path:
    errors = validate_inputs()
    if errors:
        raise FileNotFoundError("No se puede construir el dataset:\n- " + "\n- ".join(errors))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    boundaries, reports = load_boundaries(), []
    output = OUTPUT_DIR / "ml_pixels_clean.csv.gz"
    with gzip.open(output, "wt", encoding="utf-8", newline="") as file:
        first = True
        for lake in LAKES:
            for iso_date in scene_dates(lake):
                frame, report = scene_frame(lake, iso_date, boundaries[lake])
                frame.to_csv(file, index=False, header=first)
                first = False
                reports.append(report)
    quality = pd.DataFrame(reports)
    quality.to_csv(OUTPUT_DIR / "data_quality_by_scene.csv", index=False)
    quality[["lake", "date", "pixels_valid"]].rename(columns={"pixels_valid": "valid_pixels"}).to_csv(
        OUTPUT_DIR / "observations_by_lake_date.csv", index=False)
    columns = ["lake", "x_utm", "y_utm", "date", "b03", "b04", "b06", "b08", "ndvi", "ndwi", "cianobacteria_ug_l"]
    excluded = {"b03", "b04", "b08", "ndvi", "ndwi", "cianobacteria_ug_l"}
    pd.DataFrame({"variable": columns, "role": ["excluded_from_X" if c in excluded else "metadata_or_allowed_predictor" for c in columns]}).to_csv(
        OUTPUT_DIR / "data_dictionary_and_missingness.csv", index=False)
    return output


def create_label_outputs(dataset_path: Path | None = None, chunksize: int = 500_000) -> Path:
    """Crea cyano_alta sin usarla ni sus insumos como predictores."""
    dataset_path = dataset_path or OUTPUT_DIR / "ml_pixels_clean.csv.gz"
    if not dataset_path.exists():
        raise FileNotFoundError("Primero ejecute build_pixel_dataset().")
    labelled = OUTPUT_DIR / "ml_pixels_with_label.csv.gz"
    counts: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0, 0])
    with gzip.open(labelled, "wt", encoding="utf-8", newline="") as out:
        for index, chunk in enumerate(pd.read_csv(dataset_path, compression="gzip", chunksize=chunksize)):
            chunk["cyano_alta"] = (chunk["cianobacteria_ug_l"] >= THRESHOLD_UG_L).astype("int8")
            chunk.to_csv(out, index=False, header=index == 0)
            for keys in [[], ["lake"], ["lake", "date"]]:
                grouped = chunk.groupby(keys, dropna=False)["cyano_alta"].agg(["count", "sum"]) if keys else pd.DataFrame({"count": [len(chunk)], "sum": [chunk.cyano_alta.sum()]})
                for row_key, row in grouped.iterrows():
                    key = () if not keys else ((row_key,) if len(keys) == 1 else tuple(row_key))
                    counts[key][0] += int(row["count"]); counts[key][1] += int(row["sum"])
    rows = []
    for key, (total, high) in counts.items():
        row = {"scope": "global" if not key else ("lake" if len(key) == 1 else "lake_date"), "total": total,
               "cyano_alta_1": high, "cyano_alta_0": total - high, "high_pct": 100 * high / total}
        if len(key) > 0: row["lake"] = key[0]
        if len(key) > 1: row["date"] = key[1]
        rows.append(row)
    pd.DataFrame(rows).sort_values(["scope", "lake", "date"], na_position="first").to_csv(OUTPUT_DIR / "class_distribution.csv", index=False)
    metadata = {"target": "cyano_alta", "rule": "1 if cianobacteria_ug_l >= 10.0, else 0", "threshold": THRESHOLD_UG_L,
                "unit": "ug/L chlorophyll-a estimated by CyanoLakes", "consulted": "2026-08-20",
                "cyanolakes_reference": "Kravitz, J. et al. (2020), CyanoLakes Chlorophyll-a NDCI Sentinel-2 script.",
                "threshold_reference": "Poikane et al. (2014), Journal of Applied Ecology, doi:10.1111/1365-2664.12228. 10–12 ug/L marks major shifts in moderately deep lakes.",
                "limitation": "This is an operational chlorophyll-a proxy, not a direct toxin or cyanobacterial-cell measurement."}
    (OUTPUT_DIR / "label_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    forbidden = ["B02", "B03", "B04", "B05", "B07", "B08", "B8A", "B11", "B12", "NDVI", "NDWI", "CyanoLakes_index", "cianobacteria_ug_l", "cyano_alta"]
    pd.DataFrame({"variable": forbidden, "allowed_in_X": False,
                  "reason": "Insumo, índice, salida o transformación dependiente de CyanoLakes."}).to_csv(OUTPUT_DIR / "predictors_excluded_for_leakage.csv", index=False)
    return labelled

