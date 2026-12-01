# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Usuarios primarios:** Operadores de instalaciones fotovoltaicas y técnicos de mantenimiento (O&M) encargados de monitorear la generación del arreglo, registrar módulos con sus capturas visuales y aprobar órdenes de revisión en campo.
- **Audiencia secundaria (demostración):** Jurado docente y visitantes de la feria de proyectos académicos (Sistemas Inteligentes · UNT), quienes evalúan el sistema operando en vivo sobre un escenario controlado.

## Product Purpose

**SolarGuard AI · Simulador de Planta FV (`webapp/`)** es una aplicación web independiente en React + TypeScript orientada a la gestión visual de arreglos fotovoltaicos y demostración operativa en tiempo real. Permite registrar paneles solares con sus fotografías RGB/IR, simular la evolución horaria de irradiancia y temperatura, inyectar una falla demostrativa controlada y activar el diagnóstico inteligente del backend SolarGuard AI (ML tabular, visión computacional, RAG con citas y control humano *Human-in-the-Loop*).

## Positioning

A diferencia de tableros de monitoreo pasivos o simuladores aislados sin IA, esta aplicación conecta un gemelo digital interactivo de planta con un flujo *Mixture of Experts* en LangGraph que cruza desviación energética esperada vs. observada ($\geq 15\%$), hallazgos visuales en fotografías de módulos, manuales técnicos citados y aprobación humana obligatoria antes de emitir órdenes de revisión.

## Operating Context

- **Entorno principal:** Ejecución local en laptop o estación de control durante la feria de proyectos y sesiones técnicas de campo, con **modo offline garantizado** (simulación local, persistencia proyectada en SQLite `artifacts/solarguard_plant.db` y modelos locales en `src/`).
- **Idioma:** Español técnico fotovoltaico en toda la interfaz, mensajes de estado y reportes.
- **Separación operativa:** Toda serie temporal y falla generada en el editor se presenta explícitamente como **Simulación operativa**, separada de los resultados experimentales reales evaluados en el conjunto `test`.

## Capabilities and Constraints

- **Capacidades del producto (`webapp/`):**
  - Registro y edición de arreglos y paneles solares (`panel_id`, ubicación en matriz, capacidad nominal en `kWh/h`, fotografía RGB y captura IR opcional).
  - Simulación temporal diurna de irradiancia normalizada, nubosidad y temperatura ambiente/módulo (con soporte futuro opcional de clima vía API y respaldo local determinista).
  - Inyección controlada de **una falla demostrativa a la vez** (`suciedad progresiva` o `grieta en vidrio`) para demostrar la detección de anomalías y la respuesta del agente.
  - Inspección por panel conectada al flujo LangGraph (`predecir_generacion`, `clasificar_panel`, `consultar_manual_solar`, `simular_orden_revision`) con trazas, citas verificables y aprobación/rechazo *Human-in-the-Loop* (`HITL`).
- **Restricciones obligatorias de seguridad y dominio:**
  - Prohibido emitir comandos de desconexión eléctrica o mantenimiento automatizado.
  - Prohibido inferir fallos internos de celdas o diodos sin captura termográfica IR o medición eléctrica adecuada.
  - Parada automática por incertidumbre si la fotografía es `vista no evaluable` o la confianza visual es `< 0.60`.
- **Pendiente de integración (indefinido aún en ejecución):** El servidor backend FastAPI + base de datos SQLite (`/api/*`) está especificado en `docs/webapp_requirements.md` pero aún no implementado; actualmente la aplicación corre en modo `Scaffold Preview` en memoria.

## Brand Commitments

- Nombre oficial del sistema: **SolarGuard AI** (Proyecto Final Integrador · Grupo 08 · Universidad Nacional de Trujillo).
- Mantener coherencia terminológica con el dominio fotovoltaico O&M (irradiancia normalizada, `energia_kwh_hora`, `HITL`, `LOTO`, `Megger`, `IEC 62446`) y transparencia estricta respecto a qué datos son simulados y qué resultados provienen de los modelos entrenados.

## Evidence on Hand

- **Especificación funcional y de datos:** `docs/webapp_requirements.md`.
- **Aplicación scaffold compilada:** `webapp/` (React + TypeScript + Vite).
- **Artefactos reales del núcleo IA:** modelos entrenados en `artifacts/models/`, métricas auditadas en `artifacts/metrics/`, índice vectorial FAISS y 4 manuales técnicos PDF en `data/corpus/`, y muestras reales de prueba en `datasets/`.
- **Ausencias que no deben fabricarse:** No existen aún registros reales en `artifacts/solarguard_plant.db` ni telemetría de sensores físicos conectados en vivo; la webapp no debe presentar los datos del simulador como mediciones reales de planta.

## Product Principles

1. **Transparencia entre simulación y evidencia real:** Distinguir siempre la telemetría sintética de demostración frente a las predicciones ML, citas documentales y métricas experimentales verificadas.
2. **Control humano innegociable:** Toda recomendación crítica requiere validación explícita del técnico (`HITL`) y nunca ejecuta desconexiones eléctricas automáticas.
3. **Resiliencia offline primero:** Cada flujo clave de demostración debe operar de extremo a extremo en `localhost` sin depender de internet ni de cuotas externas.
4. **Claridad operativa para lectura rápida:** Priorizar qué panel falla, la magnitud de su déficit energético y la acción segura recomendada con citas verificables.

## Accessibility & Inclusion

- Cumplimiento objetivo **WCAG AA** y alto contraste para lectura fiable bajo iluminación intensa en campo o proyección en feria de proyectos.
- Navegación completa por teclado (`focus-visible` claro), etiquetas descriptivas en controles e imágenes, y uso de notación tabular (`tabular-nums`) para evitar saltos visuales en lecturas numéricas en vivo.
