"""
data_loading.py

Carga y preparación del dataset diabético mensualizado para la
comparación de modelos de forecasting de HbA1c.

Funciones principales:
    - load_parquet: lectura del parquet del paso 06 a pandas DataFrame.
    - split_by_patient: split determinístico en train/val/test por `idp`.
    - NumericScaler: estandarización por columna respetando NaN.
    - prepare_splits: pipeline completo (load → split → scale).

Constantes exportadas (consistentes con el pipeline R):
    - NUM_VARS, CAT_VARS, FLAG_VARS, STATIC_VARS, TARGET_COL, TARGET_FLAG

Diseño:
    - Carga eager: el parquet (~256 MB) se descomprime a un DataFrame
      de ~3-5 GB en RAM. Es asumible y simplifica enormemente el
      acceso (sin lazy scan ni chunks).
    - El split es por paciente: cada `idp` aparece en exactamente un
      conjunto, evitando leakage temporal entre conjuntos.
    - El scaler se ajusta solo con datos de train; los NaN se
      preservan al transformar (sklearn's StandardScaler los rellena
      con cero, lo cual destruiría la señal de "valor no observado").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# =====================================================================
# Constantes del pipeline (espejo de los scripts R 02-06)
# =====================================================================

NUM_VARS = [
    "Albumin_Creatinine_Ratio", "eGFR", "HDL", "LDL",
    "Total_Cholesterol", "HbA1c", "Triglycerides",
    "SBP", "DBP", "BMI",
]

CAT_VARS = [
    "Heart_Failure", "Stroke", "Chronic_Kidney_Disease",
    "Peripheral_Arterial_Disease", "Coronary_Ischemia",
    "Dyslipidemia", "Hypertension",
]

FLAG_VARS = [f"{v}_was_observed" for v in NUM_VARS]

STATIC_VARS = ["sexe", "age"]  # `dnaix` y `idp` no se usan como features

TARGET_COL = "HbA1c"
TARGET_FLAG = "HbA1c_was_observed"

# Lista canónica de features de input para los modelos de secuencia.
# Mismo orden que el RNN baseline original para facilitar comparación.
FEATURE_NAMES = (
    CAT_VARS                          # 7 comorbilidades binarias
    + [v for v in NUM_VARS]           # 10 numéricas (incluye HbA1c lag)
    + ["age", "sexe"]                 # 2 estáticas
)


# =====================================================================
# Carga
# =====================================================================

def load_parquet(parquet_path: str) -> pd.DataFrame:
    """
    Carga el parquet del paso 06 a un DataFrame.

    - Mantiene los dtypes compactos del parquet (`int8`, `float32`, `bool`).
    - Convierte `sexe` ('H', 'D') a entero `int8` (D=0, H=1).
    - Garantiza orden por (idp, dat_mes), necesario para que las
      secuencias temporales sean correctas.

    Args:
        parquet_path: ruta absoluta al `.parquet`.

    Returns:
        DataFrame con 32 columnas, ordenado por (idp, dat_mes).
    """
    df = pd.read_parquet(parquet_path)

    # Conversión de sexe a binario. La regla {D: 0, H: 1} es la misma
    # que se aplicaba en el RNN baseline original.
    df["sexe"] = df["sexe"].map({"D": 0, "H": 1}).astype("int8")

    df = df.sort_values(["idp", "dat_mes"]).reset_index(drop=True)
    return df


# =====================================================================
# Split por paciente
# =====================================================================

def split_by_patient(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Particiona el DataFrame en train/val/test por paciente.

    Cada `idp` aparece en exactamente un conjunto, garantizando que
    la trayectoria completa de un paciente queda confinada a un único
    split. Esto es la forma más robusta de evitar leakage temporal:
    si un mismo paciente apareciera en train y test, el modelo podría
    memorizar trayectorias específicas.

    Args:
        df: DataFrame con columna 'idp'.
        test_size: fracción de pacientes para test (sobre el total).
        val_size:  fracción de pacientes para val (sobre el total).
        seed:      semilla para reproducibilidad.

    Returns:
        (df_train, df_val, df_test) — los tres con el mismo schema.
    """
    if test_size + val_size >= 1.0:
        raise ValueError(
            f"test_size ({test_size}) + val_size ({val_size}) ≥ 1.0; "
            f"no queda espacio para train."
        )

    # Convertimos a numpy plano: el parquet puede devolver idp como un
    # ArrowExtensionArray que train_test_split no sabe indexar.
    patient_ids = np.asarray(df["idp"].unique())

    # 1) Separamos test del resto.
    train_val_ids, test_ids = train_test_split(
        patient_ids, test_size=test_size, random_state=seed
    )

    # 2) Sobre el resto, separamos val. La fracción relativa es
    # val_size / (1 - test_size) para que en términos absolutos
    # quede `val_size` de los pacientes originales.
    relative_val = val_size / (1.0 - test_size)
    train_ids, val_ids = train_test_split(
        train_val_ids, test_size=relative_val, random_state=seed
    )

    train_set = set(train_ids)
    val_set   = set(val_ids)
    test_set  = set(test_ids)

    df_train = df[df["idp"].isin(train_set)].reset_index(drop=True)
    df_val   = df[df["idp"].isin(val_set)].reset_index(drop=True)
    df_test  = df[df["idp"].isin(test_set)].reset_index(drop=True)

    return df_train, df_val, df_test


# =====================================================================
# Estandarización
# =====================================================================

@dataclass
class NumericScaler:
    """
    Estandariza columnas numéricas usando media y std calculadas sobre
    valores no-NaN de un DataFrame de referencia (típicamente el de
    entrenamiento).

    Diseñado como sustituto ligero de sklearn.StandardScaler con dos
    diferencias clave:
      1. Calcula mean/std ignorando NaN (no requiere imputación previa).
      2. Preserva NaN al transformar (sklearn los convierte a 0, lo
         que destruiría la información de "valor no observado").

    Atributos rellenados por `fit`:
        cols:  lista de columnas a estandarizar.
        mean_: pd.Series con la media de cada columna.
        std_:  pd.Series con la desviación típica.
    """

    cols: list[str] | None = None
    mean_: pd.Series | None = None
    std_: pd.Series | None = None

    def fit(self, df: pd.DataFrame, cols: list[str]) -> "NumericScaler":
        """Calcula mean y std de `cols` sobre `df`, ignorando NaN."""
        self.cols = list(cols)
        self.mean_ = df[self.cols].mean(skipna=True)
        self.std_  = df[self.cols].std(skipna=True)

        # Salvaguarda numérica: si una columna es constante (std=0),
        # la dejamos en 1 para evitar dividir por cero. En la práctica
        # esto solo pasa si una variable no varía en el train, lo cual
        # sería un problema mayor de datos (lo avisamos).
        zero_std = (self.std_ == 0)
        if zero_std.any():
            print(f"[NumericScaler] Aviso: std=0 en columnas "
                  f"{list(self.std_[zero_std].index)}. Se usa std=1.")
            self.std_[zero_std] = 1.0

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aplica (x - mean) / std a las columnas, preservando NaN."""
        if self.cols is None:
            raise RuntimeError("NumericScaler no ha sido fit().")
        df = df.copy()
        df[self.cols] = (df[self.cols] - self.mean_) / self.std_
        return df

    def inverse_transform_array(
        self, arr: np.ndarray, col: str
    ) -> np.ndarray:
        """
        Des-escala un array de una sola columna a su unidad original.

        Útil para convertir las predicciones del modelo (en escala
        estandarizada) a unidades clínicas reales (% para HbA1c, etc.)
        antes de calcular métricas o presentar resultados.
        """
        if self.cols is None:
            raise RuntimeError("NumericScaler no ha sido fit().")
        if col not in self.cols:
            raise KeyError(f"`{col}` no está en cols del scaler.")
        return arr * self.std_[col] + self.mean_[col]


# =====================================================================
# Pipeline completo: load + split + scale
# =====================================================================

@dataclass
class Splits:
    """Bundle con los tres DataFrames y el scaler ajustado en train."""
    df_train: pd.DataFrame
    df_val:   pd.DataFrame
    df_test:  pd.DataFrame
    scaler:   NumericScaler


def prepare_splits(
    parquet_path: str,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
    scale_numeric: bool = True,
) -> Splits:
    """
    Pipeline completo: carga el parquet, divide por paciente y
    estandariza las numéricas (fit en train, transform en los tres).

    Args:
        parquet_path:  ruta al `06_diabetic_training_data.parquet`.
        test_size:     fracción de pacientes en test.
        val_size:      fracción de pacientes en val.
        seed:          semilla para el split.
        scale_numeric: si False, no aplica estandarización (útil para
                       LightGBM, que no la necesita).

    Returns:
        Splits con df_train, df_val, df_test, scaler.
    """
    df = load_parquet(parquet_path)
    df_train, df_val, df_test = split_by_patient(
        df, test_size=test_size, val_size=val_size, seed=seed
    )
    del df  # liberamos el dataframe original; ya está repartido

    scaler = NumericScaler()
    if scale_numeric:
        scaler.fit(df_train, NUM_VARS)
        df_train = scaler.transform(df_train)
        df_val   = scaler.transform(df_val)
        df_test  = scaler.transform(df_test)

    return Splits(df_train, df_val, df_test, scaler)
