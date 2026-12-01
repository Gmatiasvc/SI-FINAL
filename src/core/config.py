"""
Configuración centralizada de rutas, semillas, hiperparámetros de seguridad,
límites de CPU/RAM y umbrales de decisión para SolarGuard AI.

Paso a paso:
1. Define la raíz del proyecto de forma relativa al archivo actual para asegurar portabilidad.
2. Carga variables de entorno desde `.env` si existe, manteniendo valores seguros por defecto.
3. Expone rutas absolutas a datasets, artefactos, logs, corpus documental y figuras del informe.
4. Provee una función `configure_cpu_limits()` que restringe los hilos de BLAS/PyTorch/OpenMP
   para evitar saturar la CPU/RAM al entrenar redes neuronales de forma secuencial.
"""

from __future__ import annotations

import os
from pathlib import Path

# Paso 1: Intentar cargar variables de entorno desde un archivo `.env` local (si existe).
# Se usa try/except para que el módulo no falle si python-dotenv aún no está disponible.
try:
    from dotenv import load_dotenv

    _PROJECT_CANDIDATE = Path(__file__).resolve().parents[2]
    _ENV_FILE = _PROJECT_CANDIDATE / ".env"
    if _ENV_FILE.exists():
        load_dotenv(dotenv_path=_ENV_FILE)
except ImportError:
    pass

# Paso 2: Definir rutas base del repositorio.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATASETS_DIR: Path = PROJECT_ROOT / "datasets"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
DATA_DIR: Path = PROJECT_ROOT / "data"
CORPUS_DIR: Path = DATA_DIR / "corpus"
SAMPLES_DIR: Path = DATA_DIR / "samples"
REPORT_DIR: Path = PROJECT_ROOT / "report"
FIGURES_DIR: Path = REPORT_DIR / "figures"
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"

# Paso 3: Rutas específicas de los 4 conjuntos de datos proporcionados.
TABULAR_DATASET_DIR: Path = DATASETS_DIR / "Solar Power Generation Data"
RGB_DATASET_DIR: Path = DATASETS_DIR / "Solar Panel Images Clean and Faulty Images"
YOLO_DATASET_DIR: Path = DATASETS_DIR / "mixed_1 Computer Vision Dataset"
IR_DATASET_DIR: Path = DATASETS_DIR / "InfraredSolarModules"

# Paso 4: Subdirectorios de artefactos reproducibles generados por los pipelines.
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
METRICS_DIR: Path = ARTIFACTS_DIR / "metrics"
SPLITS_DIR: Path = ARTIFACTS_DIR / "splits"
ORDERS_DIR: Path = ARTIFACTS_DIR / "orders"
CACHE_DIR: Path = ARTIFACTS_DIR / "cache"
REPORTS_DIR: Path = ARTIFACTS_DIR / "reports"
VECTOR_STORE_DIR: Path = ARTIFACTS_DIR / "vector_store"

# Asegurar que los directorios críticos de salida existan al importar la configuración.
for _directory in (
    ARTIFACTS_DIR,
    MODELS_DIR,
    METRICS_DIR,
    SPLITS_DIR,
    ORDERS_DIR,
    CACHE_DIR,
    REPORTS_DIR,
    VECTOR_STORE_DIR,
    LOGS_DIR,
    DATA_DIR,
    CORPUS_DIR,
    SAMPLES_DIR,
    REPORT_DIR,
    FIGURES_DIR,
    CONFIGS_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

# Paso 5: Semilla global de reproducibilidad y límites conservadores de cómputo en CPU.
RANDOM_SEED: int = int(os.getenv("SOLARGUARD_SEED", "42"))
MAX_CPU_THREADS: int = int(os.getenv("SOLARGUARD_MAX_CPU_THREADS", "4"))

# Paso 6: Umbrales de decisión del sistema MoE (Mixture of Experts) y RAG.
# Si la desviación entre energía esperada y observada es >= 15%, se dispara inspección visual.
ENERGY_DISCREPANCY_THRESHOLD_PCT: float = float(
    os.getenv("SOLARGUARD_DISCREPANCY_PCT", "15.0")
)
# Si la confianza del clasificador RGB cae por debajo de 0.60, se marca como "vista no evaluable".
VISION_CONFIDENCE_THRESHOLD: float = float(
    os.getenv("SOLARGUARD_VISION_CONF_THRESHOLD", "0.60")
)
# Umbral mínimo de confianza del detector YOLO para aceptar recortes de paneles.
YOLO_CONFIDENCE_THRESHOLD: float = float(
    os.getenv("SOLARGUARD_YOLO_CONF_THRESHOLD", "0.25")
)
# Puntuación mínima de similitud en RAG para considerar que existe respaldo documental suficiente.
RAG_MIN_SCORE: float = float(os.getenv("SOLARGUARD_RAG_MIN_SCORE", "0.20"))

# Paso 7: Etiquetas canónicas obligatorias para Visión RGB (4 clases) y Termografía IR (3 clases).
RGB_CLASSES: list[str] = [
    "panel limpio",
    "suciedad visible",
    "grieta visible",
    "vista no evaluable",
]

# Mapeo explícito de carpetas crudas del dataset RGB hacia las 4 clases obligatorias.
# Nota ética/técnica: se excluye 'Electrical-damage' porque los fallos eléctricos internos no deben
# inferirse únicamente desde fotografías RGB sin medición eléctrica o termográfica adecuada.
RGB_FOLDER_MAPPING: dict[str, str] = {
    "Clean": "panel limpio",
    "Dusty": "suciedad visible",
    "Bird-drop": "suciedad visible",
    "Physical-Damage": "grieta visible",
    "Snow-Covered": "vista no evaluable",
}

THERMAL_CLASSES: list[str] = [
    "Normal térmico",
    "Hotspot / Celda crítica",
    "Fallo de diodo / Bypass",
]

# Mapeo de etiquetas crudas del dataset Raptor Maps InfraredSolarModules hacia las 3 clases IR.
THERMAL_CLASS_MAPPING: dict[str, str] = {
    "No-Anomaly": "Normal térmico",
    "Hot-Spot": "Hotspot / Celda crítica",
    "Hot-Spot-Multi": "Hotspot / Celda crítica",
    "Cell": "Hotspot / Celda crítica",
    "Cell-Multi": "Hotspot / Celda crítica",
    "Diode": "Fallo de diodo / Bypass",
    "Diode-Multi": "Fallo de diodo / Bypass",
}

# Paso 8: Configuración del proveedor LLM y modo offline/demo para operación sin internet.
LLM_PROVIDER: str = os.getenv("SOLARGUARD_LLM_PROVIDER", "offline").lower()
LLM_MODEL: str = os.getenv("SOLARGUARD_LLM_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODELS: list[str] = [
    m.strip()
    for m in os.getenv(
        "SOLARGUARD_GEMINI_FALLBACK_MODELS",
        "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.8-flash,gemini-3.6-flash",
    ).split(",")
    if m.strip()
]
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LOG_LEVEL: str = os.getenv("SOLARGUARD_LOG_LEVEL", "INFO").upper()


def to_project_relative(path: str | Path) -> str:
    """
    Convierte una ruta dentro de `PROJECT_ROOT` a formato relativo POSIX
    (`datasets/...`, `artifacts/...`) para portabilidad entre Linux y Windows.
    Si la ruta está fuera del repositorio, devuelve su representación absoluta POSIX.
    """
    p = Path(path)
    resolved = p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _fallback_to_samples(rel_normalized: str) -> Path | None:
    """Si una ruta apunta a `datasets/...` y no existe localmente, busca su espejo en `data/samples/`."""
    prefix = "datasets/"
    if rel_normalized.startswith(prefix):
        sub_parts = rel_normalized[len(prefix) :].split("/")
        sample_candidate = (SAMPLES_DIR / Path(*sub_parts)).resolve()
        if sample_candidate.exists():
            return sample_candidate
    return None


def resolve_project_path(raw_path: str | Path) -> Path:
    """
    Resuelve una ruta relativa al repositorio (`PROJECT_ROOT`) o absoluta.
    Si recibe una ruta absoluta heredada de otra máquina que apunta a subcarpetas
    del proyecto (`datasets/`, `artifacts/`, `configs/`, etc.) y no existe localmente,
    la reubica automáticamente respecto a `PROJECT_ROOT`.
    Si la ruta apunta a `datasets/...` y `datasets/` no está instalado en el equipo,
    hace fallback automático al paquete mínimo versionado en `data/samples/`.
    """
    raw_str = str(raw_path).strip()
    if not raw_str:
        return Path(raw_str)

    normalized = raw_str.replace("\\", "/")
    p = Path(raw_str)
    is_win_abs = len(normalized) >= 3 and normalized[0].isalpha() and normalized[1:3] == ":/"

    if p.is_absolute() or is_win_abs:
        if p.is_absolute() and p.exists():
            return p.resolve()
        for anchor in ("datasets/", "artifacts/", "configs/", "data/", "report/"):
            idx = normalized.find(f"/{anchor}")
            if idx != -1:
                rel_tail = normalized[idx + 1 :]
                candidate = (PROJECT_ROOT / Path(*rel_tail.split("/"))).resolve()
                if candidate.exists():
                    return candidate
                sample_hit = _fallback_to_samples(rel_tail)
                if sample_hit is not None:
                    return sample_hit
        return p

    candidate = PROJECT_ROOT / Path(*normalized.split("/"))
    if candidate.exists():
        return candidate.resolve()
    sample_hit = _fallback_to_samples(normalized)
    if sample_hit is not None:
        return sample_hit
    if p.exists():
        return p.resolve()
    return candidate.resolve()


def configure_cpu_limits(max_threads: int = MAX_CPU_THREADS) -> int:
    """
    Restringe el número de hilos utilizados por OpenMP, MKL, OpenBLAS y PyTorch
    para prevenir congelamientos del sistema durante entrenamientos secuenciales en CPU.

    Debe invocarse al inicio de los scripts de entrenamiento antes de instanciar
    modelos pesados o DataLoaders.
    """
    threads_str = str(max(1, int(max_threads)))
    for env_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_var] = threads_str

    # Si PyTorch está instalado, ajustar también sus hilos intra-op e inter-op.
    try:
        import torch

        torch.set_num_threads(int(threads_str))
        # Evitar fallo si interop threads ya fue inicializado previamente.
        try:
            torch.set_num_interop_threads(max(1, int(threads_str) // 2))
        except RuntimeError:
            pass
    except ImportError:
        pass

    return int(threads_str)
