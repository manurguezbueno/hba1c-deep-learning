"""
training.py

Loop de entrenamiento y evaluación **multi-step** genérico, compartido
por todos los modelos (LSTM, iTransformer, …).

Convención de interfaz del modelo:
    model(x, mask=None) -> y_pred

    - x:      Tensor (B, seq_len, n_features) float32
    - mask:   Tensor (B, seq_len) bool, True=real, False=padding.
              Modelos que no la usan deben aceptarla y ignorarla.
    - y_pred: Tensor (B, pred_len) float32

Convención de datos del DataLoader (multi-step):
    Cada batch es una tupla `(x, mask_input, y_seq, mask_target)` donde:
      - x:           (B, seq_len, n_features)
      - mask_input:  (B, seq_len)
      - y_seq:       (B, pred_len)
      - mask_target: (B, pred_len) — True donde el target es REAL
                     (no forward-fill). La loss y métricas se calculan
                     solo sobre estas posiciones.

Loss enmascarada:
    Calculamos MSE únicamente en las posiciones del target marcadas
    como reales por `mask_target`. Esto evita que el modelo se
    entrene a copiar el forward-fill (tarea trivial y engañosa).

Funciones principales:
    - set_seed:           fija semillas en numpy / torch.
    - count_parameters:   cuenta parámetros entrenables del modelo.
    - get_device:         devuelve 'cuda' si hay GPU, 'cpu' si no.
    - masked_mse_loss:    MSE solo sobre posiciones reales del target.
    - train_one_epoch:    una época de entrenamiento.
    - evaluate:           evaluación con métricas + predicciones.
    - train_model:        loop completo con early stopping y checkpoints.
"""

from __future__ import annotations

import random
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


# =====================================================================
# Utilidades
# =====================================================================

def set_seed(seed: int = 42) -> None:
    """
    Fija semillas en `random`, `numpy`, y `torch` (CPU + CUDA) para
    reproducibilidad. No activa `deterministic_algorithms` por defecto
    porque ralentiza algunas operaciones; el usuario lo puede activar
    aparte si lo necesita.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    """Suma total de parámetros entrenables del modelo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """Devuelve `torch.device('cuda')` si hay GPU disponible, si no `cpu`."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================
# Loss enmascarada
# =====================================================================

def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    MSE entre `pred` y `target` calculado solo en posiciones con
    `mask == True`. La media se hace sobre el número de posiciones reales
    (no sobre todos los elementos), para que la magnitud de la loss no
    dependa de cuántos timesteps están enmascarados.

    Args:
        pred:   (B, pred_len) — predicciones del modelo.
        target: (B, pred_len) — targets reales.
        mask:   (B, pred_len) bool — True donde el target es REAL.
        eps:    estabilidad numérica si una secuencia entera tuviera
                máscara cero (no debería pasar por construcción del Dataset).

    Returns:
        Loss escalar (mean MSE sobre las posiciones reales).
    """
    mask = mask.to(pred.dtype)
    diff_sq = (pred - target) ** 2 * mask
    return diff_sq.sum() / (mask.sum() + eps)


# =====================================================================
# Una época de entrenamiento
# =====================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: Optional[float] = 1.0,
    max_batches: Optional[int] = None,
    show_progress: bool = True,
) -> float:
    """
    Entrena una época sobre `loader` con loss MSE enmascarada.

    Args:
        grad_clip:     Norma máxima del gradiente. None para desactivar.
        max_batches:   Detener tras N batches (útil para debug/profiling).
        show_progress: Si True, muestra barra `tqdm`.

    Returns:
        Loss MSE enmascarada promedio de la época
        (en unidades estandarizadas, ponderada por nº de targets reales).
    """
    model.train()
    total_loss_sum = 0.0
    total_real_targets = 0

    pbar = tqdm(loader, desc="Train", leave=False, disable=not show_progress)

    for batch_idx, batch in enumerate(pbar):
        if max_batches is not None and batch_idx >= max_batches:
            break

        x, mask_in, y_seq, mask_tgt = _unpack_batch(batch, device)

        optimizer.zero_grad()
        pred = model(x, mask=mask_in)              # (B, pred_len)
        loss = masked_mse_loss(pred, y_seq, mask_tgt)

        if torch.isnan(loss) or torch.isinf(loss):
            raise ValueError(f"Loss no finito en batch {batch_idx}: {loss.item()}")

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        n_real = int(mask_tgt.sum().item())
        total_loss_sum     += loss.item() * n_real
        total_real_targets += n_real

        if show_progress and total_real_targets > 0:
            pbar.set_postfix(
                loss=f"{total_loss_sum / total_real_targets:.4f}",
                real=f"{total_real_targets:,}",
            )

    return total_loss_sum / max(total_real_targets, 1)


# =====================================================================
# Evaluación
# =====================================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
    show_progress: bool = False,
    return_predictions: bool = True,
) -> dict:
    """
    Evalúa el modelo sobre `loader` usando loss MSE enmascarada y
    devuelve métricas **agregadas** y **por horizonte**.

    Returns:
        dict con:
            - 'mse', 'rmse', 'mae'   métricas agregadas (sobre TODOS los
                                     targets reales, en escala
                                     estandarizada).
            - 'mse_per_horizon'      array de shape (pred_len,) — MSE
                                     en cada paso del horizonte (1, 2, …).
            - 'rmse_per_horizon'     idem para RMSE.
            - 'mae_per_horizon'      idem para MAE.
            - 'n_real_per_horizon'   nº de targets reales en cada paso.
            - 'preds', 'targets', 'mask_target'   (si return_predictions)
                                                   arrays (N, pred_len).
    """
    model.eval()

    all_preds = []
    all_targets = []
    all_masks = []

    pbar = tqdm(loader, desc="Eval", leave=False, disable=not show_progress)

    for batch_idx, batch in enumerate(pbar):
        if max_batches is not None and batch_idx >= max_batches:
            break

        x, mask_in, y_seq, mask_tgt = _unpack_batch(batch, device)
        pred = model(x, mask=mask_in)             # (B, pred_len)

        all_preds.append(pred.detach().cpu())
        all_targets.append(y_seq.detach().cpu())
        all_masks.append(mask_tgt.detach().cpu())

    preds   = torch.cat(all_preds).numpy()        # (N, pred_len)
    targets = torch.cat(all_targets).numpy()      # (N, pred_len)
    masks   = torch.cat(all_masks).numpy()        # (N, pred_len) bool

    # --- Métricas por horizonte (paso a paso) ---------------------------
    pred_len = preds.shape[1]
    mse_per_h = np.zeros(pred_len, dtype=np.float64)
    mae_per_h = np.zeros(pred_len, dtype=np.float64)
    n_per_h   = np.zeros(pred_len, dtype=np.int64)
    for h in range(pred_len):
        m = masks[:, h]
        n = int(m.sum())
        n_per_h[h] = n
        if n > 0:
            diff = preds[m, h] - targets[m, h]
            mse_per_h[h] = float(np.mean(diff ** 2))
            mae_per_h[h] = float(np.mean(np.abs(diff)))
        else:
            mse_per_h[h] = np.nan
            mae_per_h[h] = np.nan
    rmse_per_h = np.sqrt(mse_per_h)

    # --- Métricas agregadas (sobre todas las posiciones reales) ---------
    flat_pred   = preds[masks]
    flat_target = targets[masks]
    diff = flat_pred - flat_target
    mse  = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae  = float(np.mean(np.abs(diff)))

    out = {
        "mse":  mse,
        "rmse": rmse,
        "mae":  mae,
        "mse_per_horizon":     mse_per_h,
        "rmse_per_horizon":    rmse_per_h,
        "mae_per_horizon":     mae_per_h,
        "n_real_per_horizon":  n_per_h,
    }
    if return_predictions:
        out["preds"]       = preds
        out["targets"]     = targets
        out["mask_target"] = masks
    return out


# =====================================================================
# Loop completo con early stopping
# =====================================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    n_epochs: int = 50,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    patience: int = 5,
    checkpoint_path: Optional[str] = None,
    grad_clip: Optional[float] = 1.0,
    log_every: int = 1,
    max_batches: Optional[int] = None,
) -> dict:
    """
    Entrena con loss MSE enmascarada y early stopping sobre val MSE
    (agregada sobre todos los targets reales del horizonte).

    Args:
        scheduler:       LR scheduler opcional. ReduceLROnPlateau recibe
                         val_mse; otros se llaman con `step()` sin argumento.
        checkpoint_path: ruta donde guardar el mejor estado del modelo.
                         None desactiva el guardado.

    Returns:
        dict con historia (listas por época):
            train_mse, val_mse, val_rmse, val_mae, lr, epoch_time.
    """
    history = {
        "train_mse": [], "val_mse": [], "val_rmse": [],
        "val_mae": [], "lr": [], "epoch_time": [],
    }

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            grad_clip=grad_clip, max_batches=max_batches,
        )

        val_metrics = evaluate(
            model, val_loader, device,
            max_batches=max_batches, return_predictions=False,
        )

        # Scheduler.step admite firma con o sin métrica según tipo.
        if scheduler is not None:
            try:
                scheduler.step(val_metrics["mse"])
            except TypeError:
                scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        history["train_mse"].append(train_loss)
        history["val_mse"].append(val_metrics["mse"])
        history["val_rmse"].append(val_metrics["rmse"])
        history["val_mae"].append(val_metrics["mae"])
        history["lr"].append(current_lr)
        history["epoch_time"].append(elapsed)

        if epoch % log_every == 0:
            print(
                f"Epoch {epoch:2d}/{n_epochs} | "
                f"Train MSE {train_loss:.4f} | "
                f"Val MSE {val_metrics['mse']:.4f} | "
                f"Val RMSE {val_metrics['rmse']:.4f} | "
                f"Val MAE {val_metrics['mae']:.4f} | "
                f"LR {current_lr:.2e} | "
                f"{elapsed:5.1f}s"
            )

        if val_metrics["mse"] < best_val_loss:
            best_val_loss = val_metrics["mse"]
            epochs_without_improvement = 0
            if checkpoint_path is not None:
                torch.save(model.state_dict(), checkpoint_path)
                print(f"  ✓ Best val MSE: {best_val_loss:.4f} — checkpoint guardado")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping en epoch {epoch} "
                      f"({patience} épocas sin mejora; best val MSE = {best_val_loss:.4f})")
                break

    return history


# =====================================================================
# Helpers internos
# =====================================================================

def _unpack_batch(batch, device: torch.device):
    """
    Mueve un batch multi-step al device.

    Espera el formato `(x, mask_input, y_seq, mask_target)` que produce
    `SequenceDataset` en su nueva versión multi-step.

    Returns:
        Tupla `(x, mask_input, y_seq, mask_target)` ya en `device`.
    """
    if len(batch) != 4:
        raise ValueError(
            f"Batch con tamaño inesperado: {len(batch)}. "
            f"Esperado 4 elementos (x, mask_input, y_seq, mask_target)."
        )
    x, mask_in, y_seq, mask_tgt = batch
    return (
        x.to(device),
        mask_in.to(device),
        y_seq.to(device),
        mask_tgt.to(device),
    )
