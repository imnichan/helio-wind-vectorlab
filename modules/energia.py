"""
Módulo 3 — Integración Energética y Pérdidas en Transmisión (`modules/energia.py`).

Función dentro del simulador:
    Traduce las condiciones instantáneas de los módulos Solar y Eólico en energía
    acumulada diaria y mensual (kWh/día y kWh/mes). Calcula la energía solar
    captada sobre la superficie del arreglo mediante una integral doble de irradiancia
    y cuantifica las pérdidas de cableado mediante una integral de línea sobre un
    campo vectorial de resistencia, publicando el balance neto hacia `impacto.py`.

Responsable del equipo (Nabla Chiapas):
    Joseph Emiliano Ovando (Matrícula: 253446) — Líder de Módulo 3 (Energía e Integrales).

Conceptos de Cálculo Vectorial implementados:
    - Integral doble sobre región rectangular R = [0, L] × [0, W]:
      ∬_R I(x, y) dA para obtener la potencia total incidente considerando atenuación en bordes.
    - Integral de línea de un campo vectorial sobre una trayectoria paramétrica C:
      ∫_C F(x, y) · dr = ∫_0^1 F(r(t)) · r'(t) dt para evaluar pérdidas en trayecto recto o curvo.
"""

from typing import Dict, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp
from scipy.integrate import dblquad, quad

from .utils import (
    CONSTANTES_FISICAS,
    aplicar_estilo_plotly,
    mostrar_ficha_tecnica,
    mostrar_tarjeta_matematica,
)


# ==============================================================================
# --- 1. Modelo Matemático: Integral Doble e Integral de Línea ---
# ==============================================================================
def calcular_integral_doble_irradiancia(
    largo_m: float,
    ancho_m: float,
    factor_orientacion: float,
    factor_sombra_bordes: float,
    horas_sol_pico: float,
) -> Tuple[float, float, float]:
    """Calcula la energía solar diaria y mensual mediante integral doble ∬_R I(x, y) dA.

    Args:
        largo_m (float): Longitud L del arreglo fotovoltaico (m).
        ancho_m (float): Ancho W del arreglo fotovoltaico (m).
        factor_orientacion (float): Factor coseno `max(0, n̂ · ŝ)` heredado de `solar.py` (adimensional).
        factor_sombra_bordes (float): Coeficiente de atenuación parabólica hacia los bordes (adimensional).
        horas_sol_pico (float): Horas Sol Pico promedio diario del sitio (h/día).

    Returns:
        Tuple[float, float, float]:
            - `potencia_electrica_kw` (float): Potencia eléctrica promedio integrada (kW).
            - `energia_dia` (float): Energía solar generada por día (kWh/día).
            - `energia_mes` (float): Energía solar acumulada mensual (kWh/mes).

    Ecuación matemática implementada:
        I(x, y) = I_STC · f_orient · [1 - c_sombra · ((x/L - 0.5)² + (y/W - 0.5)²)]
        P_eléctrica = (η / 1000) · ∫_0^L ∫_0^W I(x, y) dy dx
        E_día = P_eléctrica · HSP  ;  E_mes = 30 · E_día
    """
    i_stc = float(
        st.session_state.get("irradiancia_sitio_w_m2", CONSTANTES_FISICAS["IRRADIANCIA_STC_W_M2"])
    )
    eficiencia = float(
        st.session_state.get("solar_eficiencia_panel", CONSTANTES_FISICAS["EFICIENCIA_SOLAR_BASE"])
    )
    factor_tec = float(st.session_state.get("solar_factor_tecnologia", 1.0))

    # Función escalar integranda I(x, y) en W/m² (nota: scipy.dblquad recibe (y, x))
    def densidad_irradiancia(y: float, x: float) -> float:
        atenuacion = 1.0 - factor_sombra_bordes * (
            ((x / largo_m) - 0.5) ** 2 + ((y / ancho_m) - 0.5) ** 2
        )
        return max(0.0, i_stc * factor_orientacion * atenuacion)

    # Cuadratura numérica adaptativa: ∫_{x=0}^{L} ∫_{y=0}^{W} I(x, y) dy dx (resultado en Watts)
    irradiancia_total_w, _ = dblquad(
        densidad_irradiancia,
        0.0,
        largo_m,
        lambda _: 0.0,
        lambda _: ancho_m,
    )

    # Conversión de potencia incidente (W) a potencia eléctrica (kW) aplicando eficiencia y tecnología
    potencia_electrica_kw = (irradiancia_total_w * eficiencia * factor_tec) / 1000.0
    energia_dia = potencia_electrica_kw * horas_sol_pico
    energia_mes = energia_dia * CONSTANTES_FISICAS["DIAS_POR_MES"]
    return potencia_electrica_kw, energia_dia, energia_mes


def calcular_integral_linea_perdidas(
    distancia_m: float,
    tipo_trayectoria: str,
    coef_perdida_base: float,
) -> Tuple[float, float, Dict[str, np.ndarray]]:
    """Calcula las pérdidas por cableado mediante la integral de línea ∫_C F · dr.

    Args:
        distancia_m (float): Alcance horizontal D desde generación hasta centro de carga (m).
        tipo_trayectoria (str): Geometría de la curva C (`"Recta"` o `"Curva (con rodeo)"`).
        coef_perdida_base (float): Factor resistivo unitario del conductor (kWh/día·m).

    Returns:
        Tuple[float, float, Dict[str, np.ndarray]]:
            - `perdidas_kwh_dia` (float): Pérdida energética diaria en la línea (kWh/día).
            - `perdidas_kwh_mes` (float): Pérdida energética mensual acumulada (kWh/mes).
            - `{"xs": xs, "ys": ys}` (Dict[str, np.ndarray]): Puntos muestreados de C para graficar.

    Ecuación matemática implementada:
        Campo de pérdidas: F(x, y) = c_base · (1 + 0.008x + 0.004y, 0.35 + 0.005y)
        Recta: r(t) = (D·t, 0.4·D·t), t ∈ [0, 1]
        Curva: r(t) = (D·t, 0.4·D·t + 0.25·D·sin(π·t)), t ∈ [0, 1]
        E_pérd = ∫_0^1 [F_x(r(t))·x'(t) + F_y(r(t))·y'(t)] dt
    """
    x_fin = distancia_m
    y_fin = 0.4 * distancia_m

    # Campo vectorial no conservativo de pérdidas térmicas/resistivas en kWh/(día·m)
    def campo_perdidas(x: float, y: float) -> Tuple[float, float]:
        fx = coef_perdida_base * (1.0 + 0.008 * x + 0.004 * y)
        fy = coef_perdida_base * (0.35 + 0.005 * y)
        return fx, fy

    # Parametrización r(t) y vector tangente velocidad r'(t) = (dx/dt, dy/dt) para t ∈ [0, 1]
    def parametrizacion(t: float) -> Tuple[float, float, float, float]:
        x = x_fin * t
        dx = x_fin
        if tipo_trayectoria == "Curva (con rodeo)":
            amplitud = 0.25 * distancia_m
            y = y_fin * t + amplitud * np.sin(np.pi * t)
            dy = y_fin + amplitud * np.pi * np.cos(np.pi * t)
        else:
            y = y_fin * t
            dy = y_fin
        return x, y, dx, dy

    # Producto escalar F(r(t)) · r'(t) evaluado en la cuadratura 1D
    def integrando(t: float) -> float:
        x, y, dx, dy = parametrizacion(t)
        fx, fy = campo_perdidas(x, y)
        return fx * dx + fy * dy

    # Integración numérica de la integral de línea sobre t ∈ [0, 1]
    perdidas_kwh_dia, _ = quad(integrando, 0.0, 1.0)
    perdidas_kwh_dia = max(0.0, float(perdidas_kwh_dia))
    perdidas_kwh_mes = perdidas_kwh_dia * CONSTANTES_FISICAS["DIAS_POR_MES"]

    # Muestreo discreto de r(t) para trazar la curva C en Plotly
    t_grid = np.linspace(0.0, 1.0, 60)
    xs = np.array([parametrizacion(t)[0] for t in t_grid])
    ys = np.array([parametrizacion(t)[1] for t in t_grid])

    return perdidas_kwh_dia, perdidas_kwh_mes, {"xs": xs, "ys": ys}


# ==============================================================================
# --- 2. Visualización de Superficie y Trayectoria (Plotly) ---
# ==============================================================================
def _graficar_irradiancia_superficie(
    largo_m: float,
    ancho_m: float,
    factor_orientacion: float,
    factor_sombra_bordes: float,
) -> go.Figure:
    """Construye la gráfica 3D de irradiancia I(x, y) sobre la región R = [0, L] × [0, W].

    Args:
        largo_m (float): Largo L del arreglo solar (m).
        ancho_m (float): Ancho W del arreglo solar (m).
        factor_orientacion (float): Factor coseno de captación solar (adimensional).
        factor_sombra_bordes (float): Atenuación en bordes (adimensional).

    Returns:
        go.Figure: Superficie 3D Plotly con paleta ámbar/dorada.
    """
    x = np.linspace(0, largo_m, 30)
    y = np.linspace(0, ancho_m, 30)
    X, Y = np.meshgrid(x, y)
    irradiancia_ref = float(
        st.session_state.get("irradiancia_sitio_w_m2", CONSTANTES_FISICAS["IRRADIANCIA_STC_W_M2"])
    )
    I = irradiancia_ref * factor_orientacion * np.maximum(
        0.0,
        1.0 - factor_sombra_bordes * (((X / largo_m) - 0.5) ** 2 + ((Y / ancho_m) - 0.5) ** 2),
    )

    fig = go.Figure(
        data=go.Surface(
            x=X,
            y=Y,
            z=I,
            colorscale=[[0.0, "#FEF3C7"], [0.5, "#F59E0B"], [1.0, "#B45309"]],
            colorbar=dict(title="W/m²", len=0.65),
        )
    )
    aplicar_estilo_plotly(fig, "Irradiancia I(x, y) sobre R", altura=380, es_3d=True)
    fig.update_layout(
        margin=dict(l=20, r=20, t=48, b=32),
        scene=dict(
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=0.82),
            xaxis=dict(title="Largo x (m)", backgroundcolor="#FFFFFF"),
            yaxis=dict(title="Ancho y (m)", backgroundcolor="#FFFFFF"),
            zaxis=dict(title="I(x, y) (W/m²)", backgroundcolor="#FFFFFF"),
        ),
        scene_camera=dict(eye=dict(x=1.65, y=-1.65, z=1.2)),
    )
    return fig


def _graficar_trayectoria_perdidas(
    trayectoria: Dict[str, np.ndarray],
    distancia_m: float,
    tipo_trayectoria: str,
) -> go.Figure:
    """Grafica la trayectoria paramétrica C del cableado en el plano (x, y).

    Args:
        trayectoria (Dict[str, np.ndarray]): Coordenadas `xs` y `ys` de la curva C (m).
        distancia_m (float): Distancia horizontal D al centro de carga (m).
        tipo_trayectoria (str): Nombre descriptivo del trayecto elegido.

    Returns:
        go.Figure: Gráfica 2D Plotly mostrando el origen de generación y punto de carga.
    """
    xs, ys = trayectoria["xs"], trayectoria["ys"]
    x_pad = max(2.5, 0.14 * distancia_m)
    y_max = float(np.max(ys))
    y_pad = max(1.5, 0.25 * y_max)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color="#F59E0B", width=4),
            name=f"Trayectoria {tipo_trayectoria}",
        )
    )
    # Etiquetas en posiciones opuestas y con márgenes en ejes para evitar colisiones
    fig.add_trace(
        go.Scatter(
            x=[xs[0], xs[-1]],
            y=[ys[0], ys[-1]],
            mode="markers+text",
            text=["Generación (0,0)", f"Carga ({distancia_m:.0f}, {0.4*distancia_m:.0f})"],
            textposition=["bottom right", "top left"],
            textfont=dict(color="#0F172A"),
            marker=dict(size=10, color=["#0284C7", "#059669"]),
            showlegend=False,
        )
    )
    aplicar_estilo_plotly(fig, "Trayectoria C de Pérdidas", altura=410, es_3d=False)
    fig.update_layout(
        title_y=0.96,
        title_yanchor="top",
        margin=dict(t=65, b=95, l=50, r=20),
        xaxis=dict(
            title=dict(text="Distancia X (m)", standoff=10),
            range=[-x_pad, distancia_m + x_pad],
        ),
        yaxis=dict(
            title="Desviación Y (m)",
            range=[-y_pad, y_max + y_pad],
        ),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
    )
    return fig


# ==============================================================================
# --- 3. Controles, Sincronización de Estado e Interfaz ---
# ==============================================================================
def render() -> None:
    """Renderiza el Módulo 3 (Energía) conectando Solar y Eólico con Impacto.

    Flujo de datos entre módulos:
        - Lee `solar_area_m2`, `solar_factor_orientacion` (de `solar.py`),
          `horas_sol_pico` (de `app.py`) y `eolico_potencia_actual_kw` (de `eolico_campo.py`).
        - Calcula las integrales doble y de línea en kWh/día y kWh/mes.
        - Escribe `energia_solar_kwh_mes`, `energia_eolica_kwh_mes`,
          `perdidas_kwh_mes` y `energia_neta_kwh_mes` en `st.session_state`
          para actualizar automáticamente el Módulo 4 (`impacto.py`).

    Args:
        Ninguno.

    Returns:
        None.
    """
    # --- Lectura de variables de entrada publicadas por otros módulos ---
    mostrar_ficha_tecnica(
        "MÓDULO 3 · INTEGRACIÓN ENERGÉTICA Y PÉRDIDAS",
        "Integra la irradiancia sobre el área colectora mediante la integral doble ∬ I(x, y) dA y evalúa "
        "las pérdidas del cableado con la integral de línea ∫ F · dr. Las gráficas muestran la distribución "
        "superficial de radiación y el trayecto de transmisión C para reportar kWh/día y kWh/mes.",
        color_acento="#10B981",
    )
    area_solar_ref = float(st.session_state.get("solar_area_m2", 12.86))
    factor_orient = float(st.session_state.get("solar_factor_orientacion", 1.0))
    horas_sol_pico = float(st.session_state.get("horas_sol_pico", 5.5))
    potencia_eolica_kw = float(st.session_state.get("eolico_potencia_actual_kw", 1.5))

    # Sincroniza L y W automáticamente cuando cambia la configuración del arreglo en Solar
    if st.session_state.get("energia_ultimo_area_solar") != area_solar_ref:
        largo_sync = float(np.clip(round(np.sqrt(area_solar_ref) * 1.2, 1), 1.0, 25.0))
        ancho_sync = float(np.clip(round(area_solar_ref / max(largo_sync, 0.5), 1), 1.0, 20.0))
        st.session_state["energia_largo_m"] = largo_sync
        st.session_state["energia_ancho_m"] = ancho_sync
        st.session_state["energia_ultimo_area_solar"] = area_solar_ref

    col_ctrl, col_viz = st.columns([3, 7], gap="large")

    # --- Panel izquierdo: Parámetros de dominio R y trayectoria C ---
    with col_ctrl:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Integral Doble (Captación)</div>', unsafe_allow_html=True)
            largo_m = st.slider("Largo del arreglo L (m)", 1.0, 25.0, step=0.5, key="energia_largo_m")
            ancho_m = st.slider("Ancho del arreglo W (m)", 1.0, 20.0, step=0.5, key="energia_ancho_m")
            factor_sombra = st.slider("Atenuación / sombra en bordes", 0.0, 0.8, 0.15, 0.05)

            st.divider()
            st.markdown('<div class="section-kicker">Integral de Línea (Pérdidas)</div>', unsafe_allow_html=True)
            distancia_m = st.slider("Distancia al centro de carga D (m)", 5.0, 80.0, 25.0, 5.0)
            tipo_trayectoria = st.radio(
                "Trayectoria del cableado C",
                options=["Recta", "Curva (con rodeo)"],
                horizontal=True,
            )
            coef_perdida = st.slider("Resistencia del conductor (kWh/día·m)", 0.005, 0.040, 0.015, 0.005)

    # --- Cálculo numérico de ambas integrales y balance energético híbrido ---
    _, solar_dia, solar_mes = calcular_integral_doble_irradiancia(
        largo_m, ancho_m, factor_orient, factor_sombra, horas_sol_pico
    )
    perd_dia, perd_mes, tray = calcular_integral_linea_perdidas(
        distancia_m, tipo_trayectoria, coef_perdida
    )

    # Energía eólica diaria = Potencia instantánea (kW) × 24 h × Factor de planta (35%)
    eolica_dia = potencia_eolica_kw * 24.0 * CONSTANTES_FISICAS["DISPONIBILIDAD_EOLICA"]
    eolica_mes = eolica_dia * CONSTANTES_FISICAS["DIAS_POR_MES"]

    # Balance neto del sistema distribuido tras descontar las pérdidas en transmisión
    neta_dia = max(0.0, solar_dia + eolica_dia - perd_dia)
    neta_mes = max(0.0, solar_mes + eolica_mes - perd_mes)

    # Publicación de resultados hacia el Módulo 4 (impacto.py) vía st.session_state
    st.session_state["energia_solar_kwh_dia"] = solar_dia
    st.session_state["energia_solar_kwh_mes"] = solar_mes
    st.session_state["energia_eolica_kwh_dia"] = eolica_dia
    st.session_state["energia_eolica_kwh_mes"] = eolica_mes
    st.session_state["perdidas_kwh_dia"] = perd_dia
    st.session_state["perdidas_kwh_mes"] = perd_mes
    st.session_state["energia_neta_kwh_mes"] = neta_mes

    # --- Panel derecho: Métricas en kWh/día y kWh/mes + gráficas ---
    with col_viz:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Solar (∬ I dA)", f"{solar_dia:.2f} kWh/día", f"{solar_mes:.1f} kWh/mes")
        m2.metric("Eólica estimada", f"{eolica_dia:.2f} kWh/día", f"{eolica_mes:.1f} kWh/mes")
        m3.metric("Pérdidas (∫ F·dr)", f"-{perd_dia:.2f} kWh/día", f"-{perd_mes:.1f} kWh/mes")
        m4.metric("Neta entregada", f"{neta_dia:.2f} kWh/día", f"{neta_mes:.1f} kWh/mes")

        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                st.plotly_chart(
                    _graficar_irradiancia_superficie(largo_m, ancho_m, factor_orient, factor_sombra),
                    width="stretch",
                )
        with g2:
            with st.container(border=True):
                st.plotly_chart(
                    _graficar_trayectoria_perdidas(tray, distancia_m, tipo_trayectoria),
                    width="stretch",
                )

    # --- 4. Documentación Matemática Colapsable para Defensa ---
    with st.expander("Modelo matemático y ecuaciones", expanded=False):
        mostrar_tarjeta_matematica(
            "Integrales Múltiples y de Línea",
            r"""La energía solar captada por la superficie $R$ se obtiene mediante la integral doble:

$$E_{\text{solar}} = \eta \cdot \text{HSP} \iint_R I(x, y)\,dx\,dy$$

Las pérdidas resistivas a lo largo del tendido de cableado $C$ se calculan con la integral de línea:

$$E_{\text{pérd}} = \int_C \vec{F}_{\text{pérd}}(x, y) \cdot d\vec{r}$$""",
        )
        x_s, y_s, L_s, W_s = sp.symbols("x y L W", positive=True)
        I0, f_or, c_sh = sp.symbols("I_0 f_or c_sh", positive=True)
        I_sym = I0 * f_or * (1 - c_sh * ((x_s / L_s - sp.Rational(1, 2)) ** 2 + (y_s / W_s - sp.Rational(1, 2)) ** 2))
        st.latex(r"\iint_R I(x, y)\,dx\,dy = \int_{0}^{L}\int_{0}^{W} " + sp.latex(I_sym) + r"\,dy\,dx")

    # TODO (Integrante 5): Incluir selector de calibre del cable (AWG) para derivar `coef_perdida` físicamente.
