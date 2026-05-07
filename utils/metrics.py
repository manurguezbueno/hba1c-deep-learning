"""
metrics.py

Métricas de evaluación para forecasting **multi-step** de HbA1c.

Dos focos:

    1. **Curva error vs horizonte**: cómo crece el error a 1, 2, …, 12
       meses. Es la figura clave del TFM y la diferencia más reveladora
       entre familias de modelos.

    2. **Métricas agregadas en escala clínica** (% de HbA1c) sobre TODAS
       las posiciones (paciente, mes-de-horizonte) con medición real.

Las predicciones del modelo se reciben en escala estandarizada; este
módulo se encarga de aplicar el inverso del scaler antes de calcular
métricas en % de HbA1c.

NOTA sobre clasificación: la clasificación derivada (Normal/Pre/DM)
queda **fuera** de este módulo en la versión multi-step. Los umbrales
5.7/6.5 son diagnósticos, no de control glucémico, y la cohorte ya es
100% diabética. El re-diseño con umbrales clínicos (control vs no
control, ADA) se hará cuando lo decidamos.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


# =====================================================================
# Métricas de regresión (escalar)
# =====================================================================

def regression_metrics(preds, targets) -> dict:
    """RMSE, MAE, MSE entre preds y targets (en cualquier escala)."""
    preds = np.asarray(preds, dtype=float)
    targets = np.asarray(targets, dtype=float)
    diff = preds - targets
    mse = float(np.mean(diff ** 2))
    return {
        "mse":  mse,
        "rmse": float(np.sqrt(mse)),
        "mae":  float(np.mean(np.abs(diff))),
    }


# =====================================================================
# Métricas por horizonte
# =====================================================================

def per_horizon_metrics(
    preds_2d: np.ndarray,
    targets_2d: np.ndarray,
    mask_2d: np.ndarray,
) -> dict:
    """
    Calcula RMSE, MAE y nº de muestras reales en cada paso del horizonte.

    Args:
        preds_2d:   array (N, pred_len) — predicciones (en cualquier escala).
        targets_2d: array (N, pred_len) — targets reales.
        mask_2d:    array (N, pred_len) bool — True donde el target es REAL.

    Returns:
        dict con arrays de longitud pred_len:
            - rmse_per_horizon
            - mae_per_horizon
            - n_real_per_horizon
    """
    preds   = np.asarray(preds_2d, dtype=float)
    targets = np.asarray(targets_2d, dtype=float)
    mask    = np.asarray(mask_2d, dtype=bool)

    pred_len = preds.shape[1]
    rmse = np.full(pred_len, np.nan)
    mae  = np.full(pred_len, np.nan)
    n    = np.zeros(pred_len, dtype=np.int64)

    for h in range(pred_len):
        m = mask[:, h]
        n[h] = int(m.sum())
        if n[h] > 0:
            diff = preds[m, h] - targets[m, h]
            rmse[h] = float(np.sqrt(np.mean(diff ** 2)))
            mae[h]  = float(np.mean(np.abs(diff)))

    return {
        "rmse_per_horizon":   rmse,
        "mae_per_horizon":    mae,
        "n_real_per_horizon": n,
    }


# =====================================================================
# De-estandarización
# =====================================================================

def inverse_transform_2d(
    arr: np.ndarray,
    scaler,
    target_col: str = "HbA1c",
) -> np.ndarray:
    """
    Aplica el inverso del scaler a un array 2D `(N, pred_len)` columna a
    columna (todas son la misma variable target). Equivalente a aplicar
    `scaler.inverse_transform_array` flat y reshape.
    """
    flat = scaler.inverse_transform_array(np.asarray(arr).ravel(), target_col)
    return flat.reshape(arr.shape)


# =====================================================================
# Pipeline de evaluación: estandarizadas → originales → métricas
# =====================================================================

def evaluate_predictions(
    preds_std: np.ndarray,
    targets_std: np.ndarray,
    mask: np.ndarray,
    scaler,
    target_col: str = "HbA1c",
) -> dict:
    """
    Evaluación end-to-end de predicciones multi-step.

    Args:
        preds_std:   (N, pred_len) — predicciones EN ESCALA ESTANDARIZADA.
        targets_std: (N, pred_len) — targets reales EN ESCALA ESTANDARIZADA.
        mask:        (N, pred_len) bool — True donde el target es REAL.
        scaler:      `NumericScaler` ajustado en train.
        target_col:  nombre de la columna del target en el scaler.

    Returns:
        dict con:
            - 'aggregate':   métricas agregadas (RMSE, MAE en %, sobre
                             TODOS los targets reales del horizonte).
            - 'per_horizon': arrays con RMSE/MAE en % por paso.
            - 'preds_orig':   (N, pred_len) en %.
            - 'targets_orig': (N, pred_len) en %.
            - 'mask':         (N, pred_len) bool — el mismo input.
    """
    preds_orig   = inverse_transform_2d(preds_std,   scaler, target_col)
    targets_orig = inverse_transform_2d(targets_std, scaler, target_col)

    # Agregadas: aplanamos solo las posiciones reales.
    flat_pred   = preds_orig[mask]
    flat_target = targets_orig[mask]
    aggregate = regression_metrics(flat_pred, flat_target)

    per_h = per_horizon_metrics(preds_orig, targets_orig, mask)

    return {
        "aggregate":   aggregate,
        "per_horizon": per_h,
        "preds_orig":  preds_orig,
        "targets_orig": targets_orig,
        "mask":        mask,
    }


# =====================================================================
# Visualización en consola
# =====================================================================

def print_metrics_summary(results: dict, title: Optional[str] = None) -> None:
    """Resumen legible del dict que devuelve `evaluate_predictions`."""
    if title:
        print(f"\n=== {title} ===")

    agg = results["aggregate"]
    print("Agregado (todas las posiciones reales del horizonte, en %):")
    print(f"  RMSE: {agg['rmse']:.4f}")
    print(f"  MAE:  {agg['mae']:.4f}")

    print("\nPor horizonte (paso a paso):")
    rmse = results["per_horizon"]["rmse_per_horizon"]
    mae  = results["per_horizon"]["mae_per_horizon"]
    n    = results["per_horizon"]["n_real_per_horizon"]
    print(f"  {'h (mes)':>8s} {'RMSE':>8s} {'MAE':>8s} {'n_real':>10s}")
    for h in range(len(rmse)):
        if n[h] > 0:
            print(f"  {h+1:>8d} {rmse[h]:>8.4f} {mae[h]:>8.4f} {n[h]:>10,d}")
        else:
            print(f"  {h+1:>8d} {'(0)':>8s} {'(0)':>8s} {0:>10d}")
