---
name: SolarGuard AI
description: Tablero Split-Flap de Estación para el simulador operativo fotovoltaico.
colors:
  flap-charcoal: "#1b1e23"
  flap-cell: "#2b3038"
  flap-border: "#3d4450"
  flap-ink: "#f2f2f2"
  flap-amber: "#fbbf24"
  flap-red: "#fca5a5"
  flap-green: "#86efac"
  chalk-floor: "#f2f3f5"
  surface-white: "#ffffff"
  border-hairline: "#d5d9e0"
  ink-primary: "#1b1e23"
  ink-secondary: "#475569"
  status-nominal: "#15803d"
  status-alert: "#dc2626"
  status-amber: "#92400e"
typography:
  display:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "1.125rem"
    fontWeight: 700
    lineHeight: 1.25
  body:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "JetBrains Mono, ui-monospace, monospace"
    fontSize: "0.78125rem"
    fontWeight: 600
    lineHeight: 1.3
rounded:
  sm: "4px"
  md: "6px"
spacing:
  sm: "10px"
  md: "16px"
  lg: "24px"
components:
  button-primary:
    backgroundColor: "{colors.ink-primary}"
    textColor: "{colors.surface-white}"
    rounded: "{rounded.sm}"
    padding: "8px 13px"
  button-secondary:
    backgroundColor: "{colors.surface-white}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.sm}"
    padding: "8px 13px"
  flap-cell:
    backgroundColor: "{colors.flap-cell}"
    textColor: "{colors.flap-ink}"
    rounded: "{rounded.sm}"
    padding: "6px 11px"
  card:
    backgroundColor: "{colors.surface-white}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.md}"
    padding: "16px"
---

# Design System: SolarGuard AI

## Overview

**Creative North Star: "Tablero Split-Flap de Estación"**

Encabezado carbón mate con celdas split-flap tabulares sobre un piso operativo claro de alto contraste para distribución única, LangGraph, HITL y RAG (`webapp/src/styles/tokens.css`, `webapp/src/styles/app.css`).

## Colors

- **Primary:** `flap-charcoal`, `flap-cell`, `flap-border`, `ink-primary`.
- **Secondary:** `status-nominal`, `status-alert`, `status-amber`, `flap-green`, `flap-red`, `flap-amber`.
- **Neutral:** `chalk-floor`, `surface-white`, `border-hairline`, `ink-secondary`.

**The Split-Flap Restraint Rule.** El carbón oscuro pertenece solo a la barra de telemetría y toasts; el piso operativo es siempre claro.

## Typography

**Inter** (UI y lectura) + **JetBrains Mono** (etiquetas y cifras tabulares).

**The Tabular Figures Rule.** Toda cifra viva usa JetBrains Mono con `tabular-nums`.

## Layout

Barra superior y subnav de ancho completo; cuerpo centrado `1520px` con grilla `1.5fr / minmax(320px, 1fr)`, 1 columna bajo `1120px` y padding `14px` bajo `768px`.

## Elevation & Depth

Plano por defecto con bordes `1px`. Sombras solo en foco, popover, toast y modal.

**The Flat-By-Default Rule.** Tarjetas y controles descansan planos sin sombra.

## Shapes

Radios `4px` en controles y celdas, `6px` en tarjetas; borde `2px` rojo en anomalía y `1px dashed` en celdas vacías.

## Components

- **Buttons:** `4px`, `8px 13px`; Primary carbón, Secondary blanco, Danger rojo.
- **Cards & Chips:** Tarjetas blancas `6px` borde `1px`; citas RAG en pizarra sutil.
- **Split-Flap Header:** Celdas mecánicas con surco central (`HORA`, `IRRAD`, `MOD`, `ARREGLO`, `FALLA`, `HITL`).

## Do's and Don'ts

- **Do** etiquetar telemetría como `Simulación operativa`, exigir HITL y mantener WCAG AA.
- **Don't** usar neón oscuro, login obligatorio, desconexión eléctrica automatizada ni disfrazar formularios como split-flap.
