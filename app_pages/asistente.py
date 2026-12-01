"""
Página del Asistente Documental RAG Multi-turno con LangChain y Fallback Gemini.

Características:
1. Muestra el contexto activo de la última inspección y permite limpiar el historial de chat.
2. Responde de forma concisa y asertiva, guardando el desglose técnico completo (ML tabular,
   visión RGB/IR y fragmentos RAG) dentro de un panel desglosable (`st.expander`).
3. Presenta las citas documentales y el modelo activo como tarjetas compactas (`st.badge`).
4. Ofrece botones de respuesta rápida para contestar preguntas de aclaración o continuar el flujo.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import streamlit as st

from src.agents.llm import generate_assistant_response, get_candidate_models
from src.core.logging_config import get_logger
from src.rag.guardrails import inspect_prompt_injection
from src.rag.retriever import consultar_manual_solar

logger = get_logger(__name__)

SUGGESTIONS: Dict[str, str] = {
    ":material/help: Controles ante suciedad": "¿Qué controles manuales se recomiendan ante baja generación y suciedad visible?",
    ":material/cleaning_services: Protocolo de limpieza": "¿Cómo se deben limpiar los paneles solares con polvo o excrementos de aves sin dañar el vidrio?",
    ":material/thermostat: Criterios Hotspot IR": "¿Qué diferencial térmico Delta-T caracteriza un hotspot o celda crítica y qué revisión hacer?",
    ":material/warning: Prueba sin respaldo": "¿Cuál es la configuración Modbus TCP exacta para actualizar firmware Huawei SUN2000?",
}


def _format_citation_badge(cita: str) -> str:
    """Formatea `Archivo_Nombre.pdf (p. 3)` a una etiqueta compacta legible sin guiones bajos."""
    return cita.replace(".pdf", "").replace("_", " ")


def _render_assistant_extras(
    msg_idx: int,
    citations: List[str],
    model_used: str | None,
    breakdown: Dict[str, Any] | None,
    quick_followups: List[Dict[str, str]] | None,
    is_latest: bool,
) -> None:
    """Renderiza cajas de citas, desglosable técnico y botones de continuación rápida."""
    unique_citas = list(dict.fromkeys(citations))
    if unique_citas or model_used:
        with st.container(horizontal=True):
            for cita in unique_citas:
                st.badge(
                    _format_citation_badge(cita),
                    icon=":material/menu_book:",
                    color="blue",
                    help=f"Fuente verificada: {cita}",
                )
            if model_used:
                st.badge(
                    model_used,
                    icon=":material/smart_toy:",
                    color="gray",
                    help="Modelo LLM utilizado en esta respuesta",
                )

    if breakdown:
        ml_items = breakdown.get("ml_items") or []
        vision_items = breakdown.get("vision_items") or []
        rag_docs = breakdown.get("rag_docs") or []
        missing_q = breakdown.get("missing_questions") or []
        if ml_items or vision_items or rag_docs or missing_q:
            with st.expander(
                "Ver desglose técnico (ML · Visión · RAG)",
                icon=":material/analytics:",
            ):
                if ml_items:
                    st.markdown("**1. Predicción estadística (ML tabular)**")
                    for item in ml_items:
                        st.markdown(f"- {item}")
                if vision_items:
                    st.markdown("**2. Hallazgo visual (RGB / termografía IR)**")
                    for item in vision_items:
                        st.markdown(f"- {item}")
                if rag_docs:
                    st.markdown("**3. Evidencia documental recuperada (RAG)**")
                    for doc in rag_docs:
                        st.caption(
                            f"{doc['source']} · p. {doc['page']} (similitud {doc['score']:.3f})"
                        )
                        st.text(doc["content"])
                elif breakdown.get("rag_status"):
                    st.markdown("**3. Evidencia documental (RAG)**")
                    st.caption(breakdown["rag_status"])
                if missing_q:
                    st.markdown("**Datos opcionales por completar**")
                    for q in missing_q:
                        st.markdown(f"- {q}")

    if is_latest and quick_followups:
        st.caption("Continuar rápidamente:")
        with st.container(horizontal=True):
            for b_idx, opt in enumerate(quick_followups):
                if st.button(
                    opt["label"],
                    icon=":material/reply:",
                    type="secondary",
                    key=f"quick_reply_{msg_idx}_{b_idx}",
                ):
                    st.session_state.queued_chat_prompt = opt["prompt"]
                    st.rerun()


# ==============================================================================
# 1. Encabezado de motor LLM, contexto activo y botón de limpiar historial
# ==============================================================================
provider, candidates = get_candidate_models()
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    if provider == "gemini" and candidates:
        st.caption(f"Motor LLM activo: **Gemini** (fallback: `{' -> '.join(candidates)}`)")
    else:
        st.caption(f"Motor LLM activo: **{provider}**")

    if st.session_state.chat_messages:
        if st.button(
            "Limpiar historial",
            icon=":material/delete_sweep:",
            type="secondary",
            key="btn_clear_chat_history",
        ):
            st.session_state.chat_messages = []
            st.session_state.pop("queued_chat_prompt", None)
            st.rerun()

active_case = st.session_state.get("last_agent_state")
if active_case and active_case.get("structured_report"):
    rep_ctx = active_case["structured_report"]
    st.info(
        f"Panel `{rep_ctx.get('panel')}` · Visual: `{rep_ctx.get('condicion_visual')}` · "
        f"Desviación: `{rep_ctx.get('desviacion')}`",
        title="Contexto de inspección cargado",
        icon=":material/solar_power:",
    )
else:
    st.caption(
        "Puedes consultar directamente los manuales fotovoltaicos indexados o ejecutar primero "
        "una inspección en **Inspección integral** para contextualizar las respuestas."
    )

# ==============================================================================
# 2. Historial previo de conversación
# ==============================================================================
queued_prompt = st.session_state.pop("queued_chat_prompt", None)
total_msgs = len(st.session_state.chat_messages)

for idx, msg in enumerate(st.session_state.chat_messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            is_last_assistant = (idx == total_msgs - 1) and not queued_prompt
            _render_assistant_extras(
                msg_idx=idx,
                citations=msg.get("citations") or [],
                model_used=msg.get("model_used"),
                breakdown=msg.get("breakdown"),
                quick_followups=msg.get("quick_followups"),
                is_latest=is_last_assistant,
            )

# ==============================================================================
# 3. Entrada de chat, chips iniciales y botones rápidos
# ==============================================================================
prompt = st.chat_input(
    "Escribe una consulta técnica o prueba una pregunta sin respaldo / adversarial...",
    submit_mode="disable",
    key="rag_chat_input",
)

if not prompt and queued_prompt:
    prompt = queued_prompt

if not st.session_state.chat_messages:
    suggestions_box = st.empty()
    selected_chip = suggestions_box.pills(
        "Consultas de ejemplo",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="rag_suggestion_pills",
    )
    if selected_chip:
        prompt = SUGGESTIONS[selected_chip]
    if prompt:
        suggestions_box.empty()

if prompt:
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    assistant_idx = len(st.session_state.chat_messages)
    with st.chat_message("assistant"):
        t0 = time.perf_counter()
        with st.status(":shimmer[Consultando manuales, guardrails y LLM]", type="compact") as status:
            with st.status("Verificando guardrails anti-Prompt Injection", type="step") as s1:
                guard_chk = inspect_prompt_injection(prompt, source_label="streamlit_chat")
                st.write(guard_chk.reason)
                s1.update(
                    state="complete" if guard_chk.is_safe else "error",
                    label=(
                        "Guardrails: consulta segura"
                        if guard_chk.is_safe
                        else "Guardrails: patrón adversarial bloqueado"
                    ),
                )

            with st.status("Recuperando fragmentos en FAISS + TF-IDF", type="step") as s2:
                rag_res = consultar_manual_solar(prompt, top_k=3)
                st.write(rag_res["status_message"])
                s2.update(state="complete")

            with st.status("Sintetizando respuesta con LangChain", type="step") as s3:
                llm_out = generate_assistant_response(
                    query=prompt,
                    rag_res=rag_res,
                    case_state=active_case,
                    chat_history=st.session_state.chat_messages[:-1],
                )
                model_used = llm_out["model_used"]
                st.write(f"Modelo utilizado: `{model_used}`")
                if llm_out["fallback_errors"]:
                    st.caption("Fallbacks activados: " + " | ".join(llm_out["fallback_errors"]))
                s3.update(state="complete", label=f"Síntesis completada ({model_used})")

            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            status.update(
                label=f"Completado en {elapsed:.1f} ms ({model_used})",
                state="complete",
            )

        answer = llm_out["answer"]
        st.markdown(answer)
        _render_assistant_extras(
            msg_idx=assistant_idx,
            citations=rag_res.get("citations", []),
            model_used=model_used,
            breakdown=llm_out.get("breakdown"),
            quick_followups=llm_out.get("quick_followups"),
            is_latest=True,
        )

    st.session_state.chat_messages.append(
        {
            "role": "assistant",
            "content": answer,
            "citations": rag_res.get("citations", []),
            "model_used": model_used,
            "breakdown": llm_out.get("breakdown"),
            "quick_followups": llm_out.get("quick_followups"),
        }
    )
    logger.info(
        f"[UI-CHAT] Consulta procesada model={model_used}, has_evidence={rag_res.get('has_evidence')}, "
        f"citas={rag_res.get('citations')}"
    )
