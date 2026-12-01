---
version: 1
slug: "webapp-src-app-tsx"
primary_target: "webapp/src/App.tsx"
related_targets: ["webapp/src/styles/tokens.css","webapp/src/styles/app.css"]
---

# Surface Brief — SolarGuard AI Webapp (`webapp/`)

- **Scope:** Single-distribution solar plant simulator & operational inspection workspace (`webapp/src/App.tsx`).
- **Visitor mode:** `operate` (code-led).
- **Audience & job:** PV plant operators, field O&M technicians, and university fair evaluators managing 1 single solar array distribution, injecting 1 controlled fault over time, running real LangGraph ML/CV/RAG inspections, approving HITL orders, and chatting with the contextual assistant.
- **Constraints:** Spanish UI, WCAG AA contrast (≥ 4.5:1), offline-first fair resilience, explicit "Simulación operativa" labeling, no automated electrical disconnection, mandatory HITL approval, and discreet "Cuentas · Próximamente" entry (no auth).

## Direction contract

**THESIS:** SolarGuard AI's single-distribution plant workspace anchors live environmental and fault telemetry in a split-flap station header strip above a high-contrast light operational floor, refusing generic dark neon SaaS dashboards and cluttered multi-plant admin templates.

**OWN-WORLD:** Matte charcoal split-flap header (`#1B1E23`) with mechanical `#2B3038` flap cells, white tabular figures (`#F2F2F2`), amber HITL lamp (`#FBBF24`), and critical fault red (`#FCA5A5`), paired with a crisp light-chalk workspace (`#F2F3F5`), white bordered work surfaces (`#FFFFFF`, `#D5D9E0`), carbon ink (`#1B1E23`), nominal green (`#15803D`), and `Inter` + `JetBrains Mono` typography.

**STORY:** The operator sees solar time, irradiance, module temperature, and any active fault in one glance across the split-flap bar, edits or inspects panels in the single array matrix, runs real LangGraph multimodal diagnosis, reviews RAG citations and approves or rejects the HITL order, or asks the panel's contextual assistant.

**FIRST VIEWPORT:** Full-width split-flap telemetry header (`SOLARGUARD AI` + `HORA`, `IRRAD`, `MOD °C`, `FALLA`, `HITL` flap cells), compact white sub-navigation bar (`Arreglo Único`, `Bitácora HITL`, `Asistente RAG`, `Cuentas · Próximamente` + `Simulación operativa` pill and Play/+30m controls), and a 2-column operational body: left 1.5fr holds the editable single-array grid (`2×4` default) above the expected-vs-observed diurnal chart with shaded fault-onset band; right 1fr holds the docked panel inspector with RGB/IR photo, LangGraph trigger, citation chips, and HITL approve/reject gate.

**FORM:** Tablero Split-Flap de Estación (`signals-instruments-split-flap-concourse`, challenger #6 in bolder re-roll round 1, chosen from `.impeccable/mocks/decision/challenger-splitflap.html`), `seed:4dbf2d4dc2674214`.

**FINISH:** unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.
