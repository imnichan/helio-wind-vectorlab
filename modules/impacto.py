"""
Módulo 4 — Impacto Económico, Ambiental y Balance Energético (`modules/impacto.py`).

Función dentro del simulador:
    Consume los resultados energéticos mensuales calculados en `energia.py` a
    partir de las integrales doble y de línea, y los contrasta contra la demanda
    eléctrica configurada por el usuario para estimar el ahorro económico (MXN),
    la mitigación de dióxido de carbono (kg y toneladas de CO₂) y la proyección
    estacional anual.

Responsable del equipo (Nabla Chiapas):
    Carlos Mario Muñoz (Matrícula: 253687) — Líder de Módulo 4 (Impacto) y Balance Energético.

Conceptos cuantitativos implementados:
    - Balance energético neto: E_neta = max(0, E_solar + E_eólica - E_pérdidas).
    - Tasa de cobertura de demanda (%): (E_neta / E_consumo) × 100.
    - Conversión lineal a ahorro monetario (MXN/mes, MXN/año) y emisiones evitadas
      mediante el factor de emisión de red eléctrica (0.435 kg CO₂/kWh).
"""

from typing import Dict

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .utils import (
    CONSTANTES_FISICAS,
    aplicar_estilo_plotly,
    mostrar_ficha_tecnica,
    mostrar_tarjeta_matematica,
)


# ==============================================================================
# --- 1. Modelo Matemático: Balances Económico, Ambiental y Energético ---
# ==============================================================================
def calcular_indicadores_impacto(
    solar_mes_kwh: float,
    eolica_mes_kwh: float,
    perdidas_mes_kwh: float,
    consumo_mes_kwh: float,
    tarifa_mxn_kwh: float,
) -> Dict[str, float]:
    """Calcula indicadores económicos, ambientales y de cobertura de demanda.

    Args:
        solar_mes_kwh (float): Energía solar bruta mensual obtenida por integral doble (kWh/mes).
        eolica_mes_kwh (float): Energía eólica bruta mensual estimada (kWh/mes).
        perdidas_mes_kwh (float): Pérdidas mensuales obtenidas por integral de línea (kWh/mes).
        consumo_mes_kwh (float): Demanda eléctrica mensual del usuario (kWh/mes).
        tarifa_mxn_kwh (float): Tarifa eléctrica unitaria vigente (MXN/kWh).

    Returns:
        Dict[str, float]: Diccionario con `generada_bruta_kwh`, `generada_neta_kwh`,
        `energia_aprovechada_kwh`, `excedente_red_kwh`, `cobertura_pct` (%),
        `ahorro_mensual_mxn`, `ahorro_anual_mxn`, `co2_evitado_mes_kg` y
        `co2_evitado_anio_ton`.

    Ecuaciones matemáticas implementadas:
        E_neta = max(0, E_solar + E_eólica - E_pérdidas)
        Ahorro_mes = E_neta · Tarifa  ;  Ahorro_año = 12 · Ahorro_mes
        CO₂_mes = E_neta · f_emisión  ;  CO₂_año_ton = (12 · CO₂_mes) / 1000
    """
    # Balance bruto y neto tras restar las pérdidas de transmisión (integral de línea)
    generada_bruta = solar_mes_kwh + eolica_mes_kwh
    generada_neta = max(0.0, generada_bruta - perdidas_mes_kwh)
    energia_aprovechada = min(generada_neta, consumo_mes_kwh)
    excedente_red = max(0.0, generada_neta - consumo_mes_kwh)

    # Porcentaje de demanda eléctrica cubierto por el sistema híbrido distribuido
    cobertura_pct = (generada_neta / consumo_mes_kwh * 100.0) if consumo_mes_kwh > 0 else 0.0

    # Ahorro económico mensual y anual en pesos mexicanos (MXN)
    ahorro_mensual = generada_neta * tarifa_mxn_kwh
    ahorro_anual = ahorro_mensual * 12.0

    # Emisiones de CO₂ evitadas usando factor referencial de red eléctrica (kg CO₂/kWh)
    factor_co2 = CONSTANTES_FISICAS["FACTOR_EMISION_CO2_KG_KWH"]
    co2_evitado_mes_kg = generada_neta * factor_co2
    co2_evitado_anio_ton = (co2_evitado_mes_kg * 12.0) / 1000.0

    return {
        "generada_bruta_kwh": generada_bruta,
        "generada_neta_kwh": generada_neta,
        "energia_aprovechada_kwh": energia_aprovechada,
        "excedente_red_kwh": excedente_red,
        "cobertura_pct": cobertura_pct,
        "ahorro_mensual_mxn": ahorro_mensual,
        "ahorro_anual_mxn": ahorro_anual,
        "co2_evitado_mes_kg": co2_evitado_mes_kg,
        "co2_evitado_anio_ton": co2_evitado_anio_ton,
    }


# ==============================================================================
# --- 2. Visualización Comparativa (Plotly) ---
# ==============================================================================
def _graficar_comparativa_mensual(
    solar_mes: float,
    eolica_mes: float,
    perdidas_mes: float,
    neta_mes: float,
    consumo_mes: float,
) -> go.Figure:
    """Construye la gráfica de barras comparando generación desglosada vs. consumo.

    Args:
        solar_mes (float): Generación solar bruta mensual (kWh/mes).
        eolica_mes (float): Generación eólica bruta mensual (kWh/mes).
        perdidas_mes (float): Pérdidas mensuales por transmisión (kWh/mes).
        neta_mes (float): Energía neta entregada al usuario (kWh/mes).
        consumo_mes (float): Consumo eléctrico mensual de referencia (kWh/mes).

    Returns:
        go.Figure: Gráfica de barras agrupadas Plotly con paleta esmeralda y pizarra.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Solar (bruta)",
            x=["Generación"],
            y=[solar_mes],
            marker_color="#F59E0B",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Eólica (bruta)",
            x=["Generación"],
            y=[eolica_mes],
            marker_color="#0EA5E9",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Neta entregada",
            x=["Balance"],
            y=[neta_mes],
            marker_color="#10B981",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Consumo",
            x=["Balance"],
            y=[consumo_mes],
            marker_color="#64748B",
        )
    )

    aplicar_estilo_plotly(
        fig,
        "Balance: Generada Neta vs. Consumo",
        altura=410,
        es_3d=False,
    )
    fig.update_layout(
        title_y=0.96,
        title_yanchor="top",
        margin=dict(t=65, b=90, l=45, r=20),
        barmode="group",
        yaxis_title="Energía (kWh/mes)",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def _graficar_proyeccion_anual(neta_mes: float, consumo_mes: float) -> go.Figure:
    """Genera una proyección estacional de 12 meses comparando generación vs. consumo.

    Args:
        neta_mes (float): Energía neta mensual promedio (kWh/mes).
        consumo_mes (float): Consumo mensual constante de referencia (kWh/mes).

    Returns:
        go.Figure: Gráfica de líneas Plotly con perfil estacional (±12%) en un año.
    """
    meses = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    # Perfil de variación estacional (±12%) representativo de radiación y viento anuales
    estacionalidad = np.array([0.90, 0.94, 1.02, 1.08, 1.12, 1.10, 1.06, 1.04, 0.98, 0.95, 0.91, 0.90])
    gen_mensual = neta_mes * estacionalidad
    cons_mensual = np.full(12, consumo_mes)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=meses, y=gen_mensual, mode="lines+markers",
            name="Generada neta (kWh)",
            line=dict(color="#10B981", width=3),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=meses, y=cons_mensual, mode="lines+markers",
            name="Consumida (kWh)",
            line=dict(color="#475569", width=2.5, dash="dash"),
        )
    )
    aplicar_estilo_plotly(fig, "Proyección Estacional Anual", altura=410, es_3d=False)
    fig.update_layout(
        title_y=0.96,
        title_yanchor="top",
        margin=dict(t=65, b=90, l=45, r=20),
        xaxis_title="Mes",
        yaxis_title="kWh / mes",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


# ==============================================================================
# --- 3. Controles, Resumen e Interfaz en Tiempo Real ---
# ==============================================================================
def render() -> None:
    """Renderiza el Módulo 4 (Impacto Económico y Ambiental) en Streamlit.

    Conexión con módulos previos:
        Lee automáticamente de `st.session_state` las variables energéticas
        calculadas por `energia.py` (`energia_solar_kwh_mes`, `energia_eolica_kwh_mes`,
        `perdidas_kwh_mes`) y los parámetros de usuario configurados en `app.py`
        (`consumo_mensual_kwh`, `tarifa_kwh`), actualizando KPIs y gráficas en vivo.

    Args:
        Ninguno.

    Returns:
        None.
    """
    # --- Lectura en vivo desde energia.py y parámetros globales de app.py ---
    mostrar_ficha_tecnica(
        "MÓDULO 4 · IMPACTO ECONÓMICO Y AMBIENTAL",
        "Convierte la energía neta mensual (Solar + Eólica − Pérdidas) en ahorro monetario (MXN), "
        "porcentaje de cobertura y emisiones de CO₂ evitadas. Compara las barras de generación frente al "
        "consumo mensual y revisa el comportamiento estacional en la curva anual.",
        color_acento="#10B981",
    )
    solar_mes = float(st.session_state.get("energia_solar_kwh_mes", 330.0))
    eolica_mes = float(st.session_state.get("energia_eolica_kwh_mes", 300.0))
    perdidas_mes = float(st.session_state.get("perdidas_kwh_mes", 27.0))
    consumo_mes = float(st.session_state.get("consumo_mensual_kwh", 450.0))
    tarifa = float(st.session_state.get("tarifa_kwh", CONSTANTES_FISICAS["TARIFA_ELECTRICA_MXN_KWH"]))

    ind = calcular_indicadores_impacto(
        solar_mes, eolica_mes, perdidas_mes, consumo_mes, tarifa
    )

    col_ctrl, col_viz = st.columns([3, 7], gap="large")

    # --- Panel izquierdo: Diagnóstico de cobertura y desglose energético ---
    with col_ctrl:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Resumen de Sustentabilidad</div>', unsafe_allow_html=True)
            if ind["cobertura_pct"] >= 100.0:
                st.success(
                    f"Cobertura del 100% ({consumo_mes:.0f} kWh/mes) con "
                    f"{ind['excedente_red_kwh']:.1f} kWh/mes de excedente."
                )
            else:
                faltante = consumo_mes - ind["generada_neta_kwh"]
                st.info(
                    f"Cobertura del {ind['cobertura_pct']:.1f}%; "
                    f"demanda complementaria de red: {faltante:.1f} kWh/mes."
                )

            tipo_panel = str(st.session_state.get("solar_tipo_panel", "Monocristalino"))
            num_paneles = int(st.session_state.get("solar_num_paneles", 6))
            pot_panel = float(st.session_state.get("solar_potencia_panel_w", 450.0))
            st.markdown(
                f"**Desglose mensual:**\n"
                f"- Arreglo FV: `{num_paneles} × {pot_panel:.0f} W ({tipo_panel})`\n"
                f"- Solar bruta: `{solar_mes:.1f} kWh`\n"
                f"- Eólica bruta: `{eolica_mes:.1f} kWh`\n"
                f"- Pérdidas en línea: `-{perdidas_mes:.1f} kWh`\n"
                f"- **Generación neta:** `{ind['generada_neta_kwh']:.1f} kWh`"
            )

    # --- Panel derecho: Indicadores económicos/ambientales y comparativas ---
    with col_viz:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Ahorro mensual", f"${ind['ahorro_mensual_mxn']:,.2f}", f"${ind['ahorro_anual_mxn']:,.0f}/año")
        k2.metric("CO₂ evitado/mes", f"{ind['co2_evitado_mes_kg']:.1f} kg", f"{ind['co2_evitado_anio_ton']:.2f} ton/año")
        k3.metric("Cobertura", f"{ind['cobertura_pct']:.1f}%", f"{consumo_mes:.0f} kWh/mes")
        k4.metric("Excedente a red", f"{ind['excedente_red_kwh']:.1f} kWh/mes")

        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                st.plotly_chart(
                    _graficar_comparativa_mensual(
                        solar_mes, eolica_mes, perdidas_mes, ind["generada_neta_kwh"], consumo_mes
                    ),
                    width="stretch",
                )
        with g2:
            with st.container(border=True):
                st.plotly_chart(
                    _graficar_proyeccion_anual(ind["generada_neta_kwh"], consumo_mes),
                    width="stretch",
                )

    # --- 4. Documentación Matemática Colapsable para Defensa ---
    with st.expander("Modelo matemático y ecuaciones", expanded=False):
        mostrar_tarjeta_matematica(
            "Conversión Energética a Impacto Económico y Ambiental",
            r"""A partir de la energía neta mensual $E_{\text{neta}} = E_{\text{solar}} + E_{\text{eólica}} - E_{\text{pérd}}$ (calculada mediante las integrales del Módulo 3), se estima el ahorro económico $A = E_{\text{neta}} \cdot \text{Tarifa}$ y las emisiones evitadas:

$$M_{\text{CO}_2} = E_{\text{neta}} \cdot f_{\text{red}}$$""",
        )

    # TODO (Integrante 6): Agregar cálculo de retorno de inversión (ROI) y equivalencia en árboles plantados.
