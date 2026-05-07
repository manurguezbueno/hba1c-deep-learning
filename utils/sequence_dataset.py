"""
sequence_dataset.py

Dataset PyTorch para forecasting **multi-step** de HbA1c.

Convierte un DataFrame mensualizado (output de `data_loading.py`) en
secuencias `(input, mask_input, target_seq, mask_target)` aptas para
entrenar y evaluar cualquier modelo secuencial bajo la misma interfaz.

Convención del problema:
    - INPUT:  últimos `seq_len` meses (default 24).
    - OUTPUT: predicción de los siguientes `pred_len` meses (default 12).

Características:

    1. Generación lazy
       Solo se almacenan los índices de secuencias válidas; los tensores
       se construyen en `__getitem__` por slicing del array numpy
       precomputado. Para 32M filas de train y secuencias densas
       (overlap 1-mes), esto evita materializar ~hundreds GB.

    2. Filtro de validez
       Una secuencia es válida si **al menos una** posición de su
       horizonte (de los `pred_len` meses futuros) contiene una
       medición real de HbA1c. Esto descarta secuencias donde no hay
       nada que evaluar honestamente.

    3. Máscara de input
       `mask_input[t] = True` si la fila tiene HbA1c válido (medido
       o forward-fill propagado). False = padding pre-medición. Los
       modelos con atención (Transformer/iTransformer) la pueden usar
       para excluir esos timesteps; LSTMs la ignoran.

    4. Máscara de target
       `mask_target[h] = True` si el mes t+h+1 tiene una **medición
       real** (HbA1c_was_observed=True). La loss enmascarada solo
       cuenta esas posiciones; las imputadas no contaminan el
       entrenamiento.

    5. NaN handling
       Los NaN en input se reemplazan por 0 (=media tras estandarizar).
       Los targets enmascarados se ponen a 0 también — la loss los
       multiplica por 0 vía la máscara, así que no contribuyen al
       gradiente.

Convención de output del Dataset:
    x:           Tensor float32 (seq_len, n_features)
    mask_input:  Tensor bool    (seq_len,)
    y_seq:       Tensor float32 (pred_len,) — HbA1c estandarizada
    mask_target: Tensor bool    (pred_len,) — True = medición real
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .data_loading import FEATURE_NAMES, TARGET_COL, TARGET_FLAG


class SequenceDataset(Dataset):
    """
    Dataset multi-step para forecasting de HbA1c.

    Args:
        df:           DataFrame ordenado por (idp, dat_mes), output de
                      `prepare_splits`.
        seq_len:      Longitud del input en meses (default 24).
        pred_len:     Longitud del horizonte en meses (default 12).
        feature_cols: Columnas a usar como features. Default `FEATURE_NAMES`.
        target_col:   Columna del target (default 'HbA1c').
        target_flag:  Flag de medición real (default 'HbA1c_was_observed').
        min_real_targets: Mínimo de targets reales en el horizonte para
                      considerar la secuencia válida. Default 1.

    Attributes:
        valid_indices: Array int64 de índices del DataFrame que marcan el
                       PRIMER mes del horizonte (es decir, la fila t+1).
                       Para una secuencia, input = [t+1-seq_len, t],
                       target = [t+1, t+pred_len].
        n_features:    Número de features.
        seq_len, pred_len: configuración.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        seq_len: int = 24,
        pred_len: int = 12,
        feature_cols: Sequence[str] | None = None,
        target_col: str = TARGET_COL,
        target_flag: str = TARGET_FLAG,
        min_real_targets: int = 1,
    ):
        if feature_cols is None:
            feature_cols = FEATURE_NAMES

        self.seq_len  = int(seq_len)
        self.pred_len = int(pred_len)
        self.feature_cols = list(feature_cols)
        self.target_col   = target_col
        self.n_features   = len(self.feature_cols)
        self.min_real_targets = int(min_real_targets)

        # -----------------------------------------------------------------
        # Precomputado 1: matriz X (n_rows, n_features) en float32.
        # NaN → 0 (seguro tras estandarizar; mask_input dice qué fue real).
        # -----------------------------------------------------------------
        self._X = np.column_stack([
            df[col].to_numpy(dtype=np.float32, na_value=0.0)
            for col in self.feature_cols
        ])

        # -----------------------------------------------------------------
        # Precomputado 2: array y (n_rows,) con HbA1c estandarizada.
        # NaN → 0 también; los targets enmascarados se anulan vía la máscara.
        # -----------------------------------------------------------------
        self._y = df[target_col].to_numpy(dtype=np.float32, na_value=0.0)

        # -----------------------------------------------------------------
        # Precomputado 3: máscara temporal "tengo HbA1c válido (real o
        # forward-filled)". Se usa para construir mask_input.
        # `.copy()` para que el array sea writable y PyTorch no avise.
        # -----------------------------------------------------------------
        self._has_value = (~df[target_col].isna().to_numpy()).copy()

        # -----------------------------------------------------------------
        # Precomputado 4: máscara de medición real (NO forward-fill).
        # Se usa para construir mask_target.
        # `.copy()` por la misma razón que arriba.
        # -----------------------------------------------------------------
        self._is_real = df[target_flag].to_numpy(dtype=bool).copy()

        # -----------------------------------------------------------------
        # Precomputado 5: índices válidos.
        # Para cada `t_first` (= primera fila del horizonte de targets):
        #   - input  = filas [t_first - seq_len, t_first - 1]
        #   - target = filas [t_first,           t_first + pred_len - 1]
        # Validez:
        #   - Posición dentro del paciente >= seq_len
        #   - Las pred_len filas del horizonte están en el mismo paciente
        #     (es decir, position[t_first] + pred_len <= patient_length)
        #   - Hay >= min_real_targets mediciones reales en el horizonte
        # -----------------------------------------------------------------
        position_in_patient = df.groupby("idp").cumcount().to_numpy()
        # Cuántas filas adicionales tiene el paciente DESPUÉS de cada fila
        # (incluida la propia): equivale a "patient_length - position".
        patient_length_per_row = df.groupby("idp")["idp"].transform("size").to_numpy()
        rows_remaining = patient_length_per_row - position_in_patient  # ≥ 1

        # Suficiente historia ANTES (incluida la propia fila como t_first):
        # position_in_patient >= seq_len  → input cabe en [t-seq_len, t-1]
        has_history = position_in_patient >= self.seq_len

        # Suficiente futuro: rows_remaining >= pred_len
        has_future = rows_remaining >= self.pred_len

        # Pre-cálculo de "número de targets reales en el horizonte
        # [i, i+pred_len)" para cada fila i. Lo hacemos via cumsum de
        # `is_real`: rolling_sum[i] = cumsum[i+pred_len] - cumsum[i].
        # Es O(N) y vectorizado.
        cumsum  = np.concatenate([[0], np.cumsum(self._is_real.astype(np.int32))])
        n_rows  = len(self._is_real)
        end_idx = np.minimum(np.arange(n_rows) + self.pred_len, n_rows)
        real_targets_in_horizon = cumsum[end_idx] - cumsum[:n_rows]

        enough_real = real_targets_in_horizon >= self.min_real_targets

        valid_mask = has_history & has_future & enough_real
        self.valid_indices = np.where(valid_mask)[0].astype(np.int64)

    # =================================================================
    # Interfaz Dataset
    # =================================================================

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int):
        # `idx` indexa la lista de secuencias válidas; obtenemos el `t_first`
        # del horizonte (= primera fila del target).
        t_first = int(self.valid_indices[idx])
        t_input_start = t_first - self.seq_len
        t_target_end  = t_first + self.pred_len

        # Input
        x          = self._X[t_input_start:t_first]            # (seq_len, F)
        mask_input = self._has_value[t_input_start:t_first]    # (seq_len,)

        # Target
        y_seq       = self._y[t_first:t_target_end]            # (pred_len,)
        mask_target = self._is_real[t_first:t_target_end]      # (pred_len,)

        return (
            torch.from_numpy(x),                          # float32
            torch.from_numpy(mask_input),                 # bool
            torch.from_numpy(y_seq),                      # float32
            torch.from_numpy(mask_target),                # bool
        )

    # =================================================================
    # Utilidades de inspección
    # =================================================================

    def summary(self) -> dict:
        """Estadísticas rápidas para verificar el dataset."""
        n_seq = len(self.valid_indices)
        if n_seq == 0:
            return {"n_sequences": 0}

        # Muestreo para no recorrer todo
        sample_size = min(n_seq, 20_000)
        rng = np.random.default_rng(42)
        sample = rng.choice(n_seq, size=sample_size, replace=False)

        n_input_padding = 0       # secuencias con ≥1 timestep input padded
        real_per_horizon = []     # nº de targets reales por secuencia

        for i in sample:
            t_first = int(self.valid_indices[i])
            mask_in  = self._has_value[t_first - self.seq_len:t_first]
            mask_tgt = self._is_real [t_first:t_first + self.pred_len]
            if not mask_in.all():
                n_input_padding += 1
            real_per_horizon.append(int(mask_tgt.sum()))

        return {
            "n_sequences":              n_seq,
            "n_features":               self.n_features,
            "seq_len":                  self.seq_len,
            "pred_len":                 self.pred_len,
            "min_real_targets":         self.min_real_targets,
            "pct_with_input_padding":   100 * n_input_padding / sample_size,
            "real_targets_per_seq_avg": float(np.mean(real_per_horizon)),
            "real_targets_per_seq_med": float(np.median(real_per_horizon)),
        }
