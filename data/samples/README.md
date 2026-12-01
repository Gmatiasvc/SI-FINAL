# Paquete mínimo de muestras (`data/samples/`)

Contiene **28 fotografías reales del split `test`** (~4.1 MB en total) para que SolarGuard AI funcione *out-of-the-box* tras hacer `git clone` sin necesidad de descargar la carpeta completa `datasets/` (~484 MB):

- **Visión RGB (16 imágenes):** 4 muestras por cada clase canónica (`panel limpio`, `suciedad visible`, `grieta visible`, `vista no evaluable`).
- **Termografía IR (12 imágenes):** 4 muestras por cada clase térmica (`Normal térmico`, `Hotspot / Celda crítica`, `Fallo de diodo / Bypass`).

`src.core.config.resolve_project_path()` utiliza automáticamente este paquete como respaldo cuando `datasets/` no existe localmente, habilitando:
- El catálogo de fotos demo y la simulación en la webapp (`FastAPI + React`).
- Los escenarios precargados en Streamlit (`streamlit run streamlit_app.py`).
- El ejecutor CLI (`python -m src.agents.runner`).
- La suite completa de pruebas automatizadas (`pytest -v`).

> Para **reentrenar** los modelos desde cero (`src/ml/train_tabular.py`, `src/vision/train_*.py`), se requiere la carpeta completa `datasets/`.
