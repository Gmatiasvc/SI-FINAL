# Especificación de Requerimientos — Webapp Simulador y Gestor de Planta FV (`webapp/`)

> **Propósito:** Extensión opcional (*Digital Twin* / Gemelo Digital de Planta Fotovoltaica) desarrollada en **React + TypeScript** sobre un backend **FastAPI + SQLite**, conectada al núcleo inteligente de **SolarGuard AI** (`src/ml`, `src/vision`, `src/rag`, `src/agents`).  
> **Nota de transparencia académica:** Toda telemetría generada por el simulador temporal se etiqueta explícitamente como **datos sintéticos de demostración operativa**; las métricas experimentales oficiales del proyecto permanecen intactas en `artifacts/metrics/*.json` y en el tablero Streamlit (`app_pages/metricas.py`).

---

## 1. Alcance y Rol dentro de SolarGuard AI

| Aspecto | Definición |
| :--- | :--- |
| **Objetivo** | Permitir registrar arreglos y paneles solares con sus fotografías reales, simular condiciones ambientales dinámicas en el tiempo (irradiancia, temperaturas, hora solar), inyectar **una falla controlada demostrativa** y disparar automáticamente el diagnóstico real **MoE LangGraph + HITL**. |
| **Público objetivo** | Operadores de planta FV (monitoreo del arreglo y aprobación HITL), técnicos O&M (registro de paneles/fotos y órdenes de revisión) y evaluadores en feria (demostración interactiva en vivo). |
| **Relación con Streamlit** | Complementaria. Streamlit cubre el 100% de los requisitos académicos obligatorios; la webapp ofrece una vista operativa tipo *sala de control* de planta con persistencia SQLite. |
| **Límite de seguridad** | Mantiene la prohibición estricta de desconexiones eléctricas automatizadas y exige aprobación humana explícita antes de emitir órdenes de revisión. |

---

## 2. Requerimientos Funcionales (Webapp)

| ID | Requerimiento | Detalle y criterios de aceptación |
| :--- | :--- | :--- |
| **RF-W1** | **Gestión de arreglos y registro de paneles** | Crear o editar arreglos FV (filas × columnas), registrar nuevos paneles con `panel_id`, ubicación `(row, col)`, capacidad instalada (`kWh/h`), estado inicial y fotografía RGB base persistida en SQLite/disco. |
| **RF-W2** | **Gestión de fotografías por panel** | Subir o reemplazar la fotografía RGB (`.jpg`, `.png`, `.webp`) y captura térmica IR opcional de cada panel. Previsualizar la imagen asociada y marcar si corresponde a estado limpio o con anomalía de prueba. |
| **RF-W3** | **Motor de simulación ambiental dinámica** | Simular avance temporal (Play / Pausa / Paso manual / Velocidad `1x–5x`) generando curvas solares realistas (irradiancia normalizada `0.0–1.1`, temperatura ambiente y temperatura de módulo acoplada) u obtener clima actual vía API meteorológica cuando haya conectividad, con fallback local offline. |
| **RF-W4** | **Inyección controlada de 1 falla en el tiempo** | Permitir seleccionar **un único panel objetivo** y programar o disparar una falla demostrativa (*suciedad progresiva* o *grieta física*), reduciendo gradualmente su energía observada (`-20%` a `-45%`) y asociando la captura visual correspondiente para observar la reacción en tiempo real. |
| **RF-W5** | **Evaluación continua contra Experto ML** | En cada tick horario, calcular `energia_esperada` con `predecir_generacion()` (o caché/endpoint backend), comparar contra `energia_observada` simulada y marcar alerta visual en la matriz cuando el déficit supere el umbral (`>= 15%`). |
| **RF-W6** | **Orquestación LangGraph y flujo HITL** | Cuando un panel entra en anomalía (o bajo solicitud manual), invocar `build_solarguard_graph()` en el backend, mostrar trazas por nodo, diagnóstico RGB/IR, citas RAG y habilitar botones de **Aprobar** / **Rechazar** orden de revisión. |
| **RF-W7** | **Persistencia e historial en SQLite** | Guardar arreglos, paneles, rutas de fotos, ticks de telemetría e inspecciones/órdenes en `artifacts/solarguard_plant.db` para conservar el estado entre recargas y compartir auditoría con la consola principal. |

---

## 3. Requerimientos No Funcionales

* **RNF-W1 (Modo Offline para Feria):** La simulación solar, la base SQLite y las imágenes de ejemplo deben funcionar al 100% en `localhost` sin depender de internet.
* **RNF-W2 (Separación de datos reales vs. simulados):** Toda gráfica y panel del editor debe mostrar el indicador claro `Simulación operativa` para no confundir al jurado con las métricas reales del conjunto `test`.
* **RNF-W3 (Latencia y fluidez UI):** Actualización del grid y gráficos a ≤ 100 ms por tick; las llamadas pesadas de visión/LangGraph se ejecutan bajo demanda o al dispararse la alerta (`>= 15%`), evitando bloquear el bucle de simulación.
* **RNF-W4 (Tipado estricto e integridad):** Frontend en TypeScript estricto (`strict: true`) alineado con los esquemas Pydantic del backend (`StructuredInspectionReport`, `RevisionOrderRecord`).
* **RNF-W5 (Observabilidad):** Toda llamada a predicción, visión, RAG o emisión de orden desde la API FastAPI debe registrarse en el mismo sistema de logging diario `logs/solarguard_YYYY-MM-DD.log`.

---

## 4. Esquema Propuesto de Base de Datos SQLite

Archivo sugerido: `artifacts/solarguard_plant.db`

1. **`arrays`** (`id`, `name`, `rows`, `cols`, `created_at`)
2. **`panels`** (`id`, `array_id`, `panel_code`, `grid_row`, `grid_col`, `capacity_kwh`, `rgb_image_path`, `thermal_image_path`, `status`, `fault_injected`, `updated_at`)
3. **`telemetry_ticks`** (`id`, `panel_id`, `sim_timestamp`, `irradiance`, `ambient_temp`, `module_temp`, `expected_kwh`, `observed_kwh`, `discrepancy_pct`, `is_anomaly`)
4. **`inspections`** (`id`, `panel_id`, `thread_id`, `rgb_label`, `rgb_confidence`, `thermal_label`, `rag_citations_json`, `report_json`, `hitl_status`, `reviewer_note`, `order_id`, `created_at`)

---

## 5. Contrato de API REST (FastAPI)

| Método y ruta | Descripción |
| :--- | :--- |
| `GET /api/health` | Verifica disponibilidad de SQLite, modelos ML/CV, índice FAISS y proveedor LLM. |
| `GET /api/arrays` · `POST /api/arrays` | Lista o crea configuraciones de arreglo solar. |
| `GET /api/panels` · `POST /api/panels` | Registra un panel en la matriz con su capacidad y ubicación. |
| `POST /api/panels/{panel_id}/photo` | Sube fotografía RGB o IR (`multipart/form-data`) y la asocia al panel. |
| `POST /api/simulation/tick` | Avanza un paso temporal, calcula clima/irradiancia, aplica la falla demostrativa activa (máx. 1) y evalúa `predecir_generacion`. |
| `POST /api/simulation/fault` | Configura o limpia la falla demostrativa única (`panel_id`, `fault_type`, `severity_pct`). |
| `POST /api/panels/{panel_id}/inspect` | Ejecuta el grafo LangGraph completo (`build_solarguard_graph`) para el panel y devuelve estado pausado en HITL o resultado. |
| `POST /api/inspections/{thread_id}/hitl` | Envía aprobación o rechazo del técnico humano y reanuda el grafo hasta emitir orden simulada. |

---

## 6. Estructura del Scaffold en `webapp/`

```text
webapp/
├── index.html
├── package.json
├── tsconfig.json
├── tsconfig.app.json
├── tsconfig.node.json
├── vite.config.ts
└── src/
    ├── main.tsx
    ├── App.tsx
    ├── types/solarguard.ts         # Contratos TypeScript alineados con Pydantic/SQLite
    ├── services/api.ts             # Cliente REST + modo preview local para el scaffold
    ├── hooks/usePlantSimulator.ts  # Reloj solar, curva de irradiancia y falla única demo
    ├── components/
    │   ├── ArrayGrid.tsx           # Mapa matricial interactivo del arreglo FV
    │   ├── PanelModalForm.tsx      # Registro de panel y carga de foto RGB/IR
    │   ├── SimulationControls.tsx  # Play/Pausa, hora solar e inyector de 1 falla
    │   ├── TelemetryChart.tsx      # Gráfica SVG esperada vs. observada + irradiancia
    │   └── InspectorDrawer.tsx     # Diagnóstico LangGraph, citas RAG y aprobación HITL
    └── styles/
        ├── tokens.css              # Tokens visuales coherentes con SolarGuard AI
        └── app.css                 # Layout de sala de control operativa
```
