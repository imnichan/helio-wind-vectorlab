"""
Módulo 1 — Sistema Solar Fotovoltaico y Vector Gradiente (`modules/solar.py`).

Función dentro del simulador:
    Modela la captación de potencia eléctrica de un panel solar en función de su
    inclinación (β) y orientación azimutal (γ), calcula en tiempo real su vector
    gradiente, grafica tanto el panel 3D como la superficie de potencia P(β, γ),
    y permite al usuario ubicar automáticamente la orientación óptima.

Responsable del equipo (Nabla Chiapas):
    Carlos Alberto Lazaro (Matrícula: 253457) — Líder de Módulo 1 (Solar) e Imagen del Panel.

Conceptos de Cálculo Vectorial implementados:
    - Vectores unitarios en R³ en coordenadas esféricas: vector normal n̂(β, γ) y
      vector de dirección solar ŝ(β_s, γ_s).
    - Producto escalar (n̂ · ŝ = cos θ) para cuantificar la proyección efectiva de
      irradiancia sobre el plano del panel.
    - Derivadas parciales simbólicas (∂P/∂β, ∂P/∂γ) y Vector Gradiente ∇P(β, γ)
      como dirección de máximo crecimiento de la potencia.
    - Condición de punto crítico / óptimo local (∇P = 0 cuando n̂ = ŝ).
"""

from typing import Dict, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

from .utils import (
    CONSTANTES_FISICAS,
    TECNOLOGIAS_PANEL,
    aplicar_estilo_plotly,
    mostrar_ficha_tecnica,
    mostrar_tarjeta_matematica,
)


# ==============================================================================
# --- 1. Modelo Matemático (SymPy + NumPy) ---
# ==============================================================================
@st.cache_resource
def _construir_modelo_simbolico_solar() -> Dict[str, object]:
    """Construye y compila las expresiones simbólicas de potencia y gradiente con SymPy.

    El decorador `@st.cache_resource` evita recalcular las derivadas simbólicas
    en cada movimiento de los sliders, logrando actualización instantánea.

    Args:
        Ninguno.

    Returns:
        Dict[str, object]: Diccionario con expresiones SymPy (`potencia_expr`,
        `dP_dbeta_expr`, `dP_dgamma_expr`) y sus versiones vectorizadas para
        NumPy (`fn_cos_inc`, `fn_dP_dbeta`, `fn_dP_dgamma`).

    Ecuación matemática implementada:
        n̂(β, γ) = (sin β sin γ, sin β cos γ, cos β)
        ŝ(β_s, γ_s) = (sin β_s sin γ_s, sin β_s cos γ_s, cos β_s)
        P(β, γ) = P_pico · (n̂ · ŝ)
        ∇P(β, γ) = (∂P/∂β, ∂P/∂γ)
    """
    # Declaración de variables simbólicas reales (ángulos en radianes, potencia en kW)
    beta, gamma, beta_s, gamma_s, p_pico = sp.symbols(
        "beta gamma beta_s gamma_s p_pico", real=True
    )

    # Producto escalar n̂ · ŝ = n_x·s_x + n_y·s_y + n_z·s_z = cos(θ_incidencia)
    cos_incidencia = (
        sp.sin(beta) * sp.sin(gamma) * sp.sin(beta_s) * sp.sin(gamma_s)
        + sp.sin(beta) * sp.cos(gamma) * sp.sin(beta_s) * sp.cos(gamma_s)
        + sp.cos(beta) * sp.cos(beta_s)
    )
    potencia_expr = p_pico * cos_incidencia

    # Derivadas parciales analíticas que conforman las componentes del gradiente ∇P
    dP_dbeta = sp.simplify(sp.diff(potencia_expr, beta))
    dP_dgamma = sp.simplify(sp.diff(potencia_expr, gamma))

    # Compilación a funciones numéricas rápidas (`lambdify`) compatibles con arreglos NumPy
    fn_cos_inc = sp.lambdify((beta, gamma, beta_s, gamma_s), cos_incidencia, "numpy")
    fn_dP_dbeta = sp.lambdify((beta, gamma, beta_s, gamma_s, p_pico), dP_dbeta, "numpy")
    fn_dP_dgamma = sp.lambdify((beta, gamma, beta_s, gamma_s, p_pico), dP_dgamma, "numpy")

    return {
        "potencia_expr": potencia_expr,
        "dP_dbeta_expr": dP_dbeta,
        "dP_dgamma_expr": dP_dgamma,
        "fn_cos_inc": fn_cos_inc,
        "fn_dP_dbeta": fn_dP_dbeta,
        "fn_dP_dgamma": fn_dP_dgamma,
    }


def _vector_unitario(inclinacion_deg: float, azimut_deg: float) -> np.ndarray:
    """Convierte ángulos esféricos en grados a un vector unitario en R³.

    Args:
        inclinacion_deg (float): Ángulo cenital / de inclinación β respecto al eje Z (grados °).
        azimut_deg (float): Ángulo azimutal γ en el plano XY (grados °, 0° = Sur).

    Returns:
        np.ndarray: Vector unitario `[nx, ny, nz]` de norma euclidiana 1 (adimensional).
    """
    b = np.deg2rad(inclinacion_deg)
    g = np.deg2rad(azimut_deg)
    return np.array([np.sin(b) * np.sin(g), np.sin(b) * np.cos(g), np.cos(b)])


def calcular_potencia_y_gradiente(
    beta_deg: float,
    gamma_deg: float,
    beta_sol_deg: float,
    gamma_sol_deg: float,
    area_m2: float,
    p_nom_stc_kw: float | None = None,
) -> Tuple[float, float, Tuple[float, float]]:
    """Calcula la potencia solar instantánea y las componentes del vector gradiente ∇P.

    Args:
        beta_deg (float): Inclinación actual del panel en grados [0°, 90°].
        gamma_deg (float): Azimut actual del panel en grados [-180°, 180°].
        beta_sol_deg (float): Inclinación cenital óptima del Sol en grados (°).
        gamma_sol_deg (float): Azimut solar simulado en grados (°).
        area_m2 (float): Superficie total del arreglo fotovoltaico (m²).
        p_nom_stc_kw (float | None): Capacidad nominal instalada bajo STC (kWp). Si se
            omite, se calcula a partir de `area_m2` y la eficiencia base.

    Returns:
        Tuple[float, float, Tuple[float, float]]:
            - `potencia_kw` (float): Potencia instantánea generada (kW).
            - `factor_efectivo` (float): Fracción efectiva `max(0, cos θ)` (adimensional).
            - `(grad_beta, grad_gamma)` (Tuple[float, float]): Componentes de ∇P en kW/grado.

    Ecuación matemática implementada:
        P_pico = P_nom,STC · (I_sitio / I_STC)
        P(β, γ) = P_pico · max(0, n̂ · ŝ)
        ∂P/∂β_deg = (π/180) · ∂P/∂β_rad ;  ∂P/∂γ_deg = (π/180) · ∂P/∂γ_rad
    """
    modelo = _construir_modelo_simbolico_solar()

    # Potencia pico efectiva bajo la irradiancia regional activa (STC = 1000 W/m²)
    irradiancia_ref = float(
        st.session_state.get("irradiancia_sitio_w_m2", CONSTANTES_FISICAS["IRRADIANCIA_STC_W_M2"])
    )
    if p_nom_stc_kw is not None:
        p_pico_kw = float(p_nom_stc_kw) * (
            irradiancia_ref / CONSTANTES_FISICAS["IRRADIANCIA_STC_W_M2"]
        )
    else:
        p_pico_kw = (
            irradiancia_ref
            * area_m2
            * CONSTANTES_FISICAS["EFICIENCIA_SOLAR_BASE"]
            / 1000.0
        )

    # Conversión de grados a radianes para evaluar las funciones trigonométricas de SymPy
    b, g = np.deg2rad(beta_deg), np.deg2rad(gamma_deg)
    bs, gs = np.deg2rad(beta_sol_deg), np.deg2rad(gamma_sol_deg)

    # Evaluación del producto escalar n̂ · ŝ y truncamiento físico (no hay captación trasera)
    cos_theta = float(modelo["fn_cos_inc"](b, g, bs, gs))
    factor_efectivo = max(0.0, cos_theta)
    potencia_kw = p_pico_kw * factor_efectivo

    # Si el panel recibe radiación frontal (n̂ · ŝ > 0), evaluamos ∇P aplicando regla de la cadena
    if cos_theta > 0:
        # Regla de la cadena para expresar la razón de cambio en kW por cada grado (°)
        rad_a_deg = np.pi / 180.0
        grad_beta = float(modelo["fn_dP_dbeta"](b, g, bs, gs, p_pico_kw)) * rad_a_deg
        grad_gamma = float(modelo["fn_dP_dgamma"](b, g, bs, gs, p_pico_kw)) * rad_a_deg
    else:
        grad_beta, grad_gamma = 0.0, 0.0

    return potencia_kw, factor_efectivo, (grad_beta, grad_gamma)


# ==============================================================================
# --- 2. Visualización 3D Interactiva (Plotly) ---
# ==============================================================================
def _crear_figura_panel_3d(
    beta_deg: float,
    gamma_deg: float,
    beta_sol_deg: float,
    gamma_sol_deg: float,
) -> go.Figure:
    """Construye la representación 3D del panel solar con su vector normal y rayo solar.

    Args:
        beta_deg (float): Inclinación del panel (grados °).
        gamma_deg (float): Azimut del panel (grados °).
        beta_sol_deg (float): Inclinación solar objetivo (grados °).
        gamma_sol_deg (float): Azimut solar simulado (grados °).

    Returns:
        go.Figure: Escena 3D interactiva (rotación/zoom) con la malla del panel (`Mesh3d`),
        su marco estructural y los vectores unitarios `n̂` y `ŝ`.

    Principio geométrico:
        A partir del vector normal `n̂`, se construye una base ortonormal `{e1, e2, n̂}`
        mediante producto cruz para posicionar las 4 esquinas del rectángulo en R³.
    """
    n_hat = _vector_unitario(beta_deg, gamma_deg)
    s_hat = _vector_unitario(beta_sol_deg, gamma_sol_deg)

    # Construcción de base ortonormal {e1, e2} contenida en el plano del panel usando producto cruz
    ref = np.array([0.0, 0.0, 1.0]) if abs(n_hat[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ref, n_hat)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n_hat, e1)

    ancho, alto = 1.6, 1.0
    centro = np.array([0.0, 0.0, 0.9])
    esquinas = np.array([
        centro - (ancho / 2) * e1 - (alto / 2) * e2,
        centro + (ancho / 2) * e1 - (alto / 2) * e2,
        centro + (ancho / 2) * e1 + (alto / 2) * e2,
        centro - (ancho / 2) * e1 + (alto / 2) * e2,
    ])

    fig = go.Figure()

    # Superficie del panel fotovoltaico formada por dos triángulos coplanares
    fig.add_trace(
        go.Mesh3d(
            x=esquinas[:, 0],
            y=esquinas[:, 1],
            z=esquinas[:, 2],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#1E3A8A",
            opacity=0.90,
            name="Panel Solar",
            showscale=False,
        )
    )

    # Marco del panel y poste de soporte
    marco = np.vstack([esquinas, esquinas[0]])
    fig.add_trace(
        go.Scatter3d(
            x=marco[:, 0], y=marco[:, 1], z=marco[:, 2],
            mode="lines",
            line=dict(color="#D97706", width=5),
            name="Marco",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[0, 0], y=[0, 0], z=[0, centro[2]],
            mode="lines",
            line=dict(color="#64748B", width=6),
            name="Soporte",
        )
    )

    # Vector normal al panel n̂ (azul cielo)
    punta_n = centro + 0.95 * n_hat
    fig.add_trace(
        go.Scatter3d(
            x=[centro[0], punta_n[0]],
            y=[centro[1], punta_n[1]],
            z=[centro[2], punta_n[2]],
            mode="lines+markers",
            line=dict(color="#0EA5E9", width=6),
            marker=dict(size=4),
            name="Normal n̂",
        )
    )

    # Vector de radiación solar ŝ (ámbar discontinuo)
    punta_s = centro + 1.25 * s_hat
    fig.add_trace(
        go.Scatter3d(
            x=[centro[0], punta_s[0]],
            y=[centro[1], punta_s[1]],
            z=[centro[2], punta_s[2]],
            mode="lines+markers",
            line=dict(color="#F59E0B", width=6, dash="dash"),
            marker=dict(size=6, color="#F59E0B"),
            name="Rayo solar ŝ",
        )
    )

    aplicar_estilo_plotly(fig, "Panel Solar 3D (n̂ vs ŝ)", altura=410, es_3d=True)
    fig.update_layout(
        margin=dict(l=20, r=20, t=72, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        scene=dict(
            xaxis=dict(title="Este-Oeste (X)", range=[-1.6, 1.6], backgroundcolor="#FFFFFF"),
            yaxis=dict(title="Norte-Sur (Y)", range=[-1.6, 1.6], backgroundcolor="#FFFFFF"),
            zaxis=dict(title="Altura (Z)", range=[0, 2.3], backgroundcolor="#FFFFFF"),
            aspectmode="cube",
        ),
        scene_camera=dict(eye=dict(x=1.6, y=1.6, z=1.1)),
    )
    return fig


def _crear_figura_superficie_potencia(
    beta_deg: float,
    gamma_deg: float,
    beta_sol_deg: float,
    gamma_sol_deg: float,
    area_m2: float,
    p_nom_stc_kw: float | None = None,
) -> go.Figure:
    """Genera la superficie escalar 3D P(β, γ) marcando el punto actual y el óptimo.

    Args:
        beta_deg (float): Inclinación actual del panel (grados °).
        gamma_deg (float): Azimut actual del panel (grados °).
        beta_sol_deg (float): Inclinación solar óptima (grados °).
        gamma_sol_deg (float): Azimut solar simulado (grados °).
        area_m2 (float): Área del arreglo fotovoltaico (m²).
        p_nom_stc_kw (float | None): Capacidad nominal instalada bajo STC (kWp).

    Returns:
        go.Figure: Gráfica de superficie `go.Surface` sobre el dominio
        `[0°, 90°] × [-180°, 180°]` con el punto de operación actual y el máximo global.
    """
    modelo = _construir_modelo_simbolico_solar()
    irradiancia_ref = float(
        st.session_state.get("irradiancia_sitio_w_m2", CONSTANTES_FISICAS["IRRADIANCIA_STC_W_M2"])
    )
    if p_nom_stc_kw is not None:
        p_pico_kw = float(p_nom_stc_kw) * (
            irradiancia_ref / CONSTANTES_FISICAS["IRRADIANCIA_STC_W_M2"]
        )
    else:
        p_pico_kw = (
            irradiancia_ref
            * area_m2
            * CONSTANTES_FISICAS["EFICIENCIA_SOLAR_BASE"]
            / 1000.0
        )

    # Malla paramétrica de inclinaciones β ∈ [0°, 90°] y azimuts γ ∈ [-180°, 180°]
    betas = np.linspace(0, 90, 46)
    gammas = np.linspace(-180, 180, 61)
    B, G = np.meshgrid(betas, gammas)
    cos_malla = modelo["fn_cos_inc"](
        np.deg2rad(B), np.deg2rad(G), np.deg2rad(beta_sol_deg), np.deg2rad(gamma_sol_deg)
    )
    P_malla = p_pico_kw * np.maximum(0.0, cos_malla)

    p_actual, _, _ = calcular_potencia_y_gradiente(
        beta_deg, gamma_deg, beta_sol_deg, gamma_sol_deg, area_m2, p_nom_stc_kw=p_nom_stc_kw
    )
    p_opt, _, _ = calcular_potencia_y_gradiente(
        beta_sol_deg, gamma_sol_deg, beta_sol_deg, gamma_sol_deg, area_m2, p_nom_stc_kw=p_nom_stc_kw
    )

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=B,
            y=G,
            z=P_malla,
            colorscale=[[0.0, "#FEF3C7"], [0.5, "#F59E0B"], [1.0, "#B45309"]],
            opacity=0.90,
            colorbar=dict(title="kW", len=0.65),
            name="P(β, γ)",
        )
    )

    # Punto de operación actual sobre la superficie P(β, γ)
    fig.add_trace(
        go.Scatter3d(
            x=[beta_deg],
            y=[gamma_deg],
            z=[p_actual + 0.03],
            mode="markers",
            marker=dict(size=7, color="#0284C7"),
            name="Actual",
        )
    )

    # Punto óptimo teórico donde se anula el gradiente (∇P = 0)
    fig.add_trace(
        go.Scatter3d(
            x=[beta_sol_deg],
            y=[gamma_sol_deg],
            z=[p_opt + 0.04],
            mode="markers",
            marker=dict(size=7, color="#059669", symbol="diamond"),
            name="Óptimo (∇P = 0)",
        )
    )

    aplicar_estilo_plotly(fig, "Superficie de Potencia P(β, γ)", altura=410, es_3d=True)
    fig.update_layout(
        margin=dict(l=24, r=24, t=76, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        scene=dict(
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.05, z=0.82),
            xaxis=dict(title="Inclinación β (°)", backgroundcolor="#FFFFFF"),
            yaxis=dict(title="Azimut γ (°)", backgroundcolor="#FFFFFF"),
            zaxis=dict(title="Potencia (kW)", backgroundcolor="#FFFFFF"),
        ),
        scene_camera=dict(eye=dict(x=1.85, y=-1.85, z=1.25)),
    )
    return fig


# ==============================================================================
# --- 3. Controles e Interfaz en Tiempo Real ---
# ==============================================================================
def _sincronizar_potencia_desde_vi() -> None:
    """Recalcula P = V · I cuando el usuario modifica voltaje o corriente."""
    v = float(st.session_state.get("solar_voltaje_v", 41.5))
    i = float(st.session_state.get("solar_corriente_a", 10.84))
    st.session_state["solar_potencia_panel_w"] = float(np.clip(round(v * i, 1), 50.0, 1000.0))


def _sincronizar_corriente_desde_p() -> None:
    """Ajusta la corriente I = P / V para preservar consistencia física P = V · I."""
    p = float(st.session_state.get("solar_potencia_panel_w", 450.0))
    v = max(float(st.session_state.get("solar_voltaje_v", 41.5)), 1.0)
    st.session_state["solar_corriente_a"] = float(np.clip(round(p / v, 2), 0.5, 30.0))


def _aplicar_orientacion_optima(beta_opt: float, gamma_opt: float) -> None:
    """Callback del botón óptimo para alinear el panel con el vector solar (∇P = 0).

    Se ejecuta antes de re-dibujar los sliders en el ciclo de Streamlit, por lo
    que actualiza sus valores en `st.session_state` de forma inmediata.

    Args:
        beta_opt (float): Inclinación óptima objetivo (grados °).
        gamma_opt (float): Azimut óptimo objetivo (grados °).

    Returns:
        None.
    """
    st.session_state["solar_inclinacion"] = float(np.clip(beta_opt, 0.0, 90.0))
    st.session_state["solar_azimut"] = float(np.clip(gamma_opt, -180.0, 180.0))


def render() -> None:
    """Renderiza el Módulo 1 (Solar) dentro de su pestaña de Streamlit.

    Conecta los controles de orientación con los cálculos del gradiente en vivo,
    despliega ambas gráficas 3D y publica `solar_factor_orientacion` y
    `solar_potencia_actual_kw` en `st.session_state` para consumo de `energia.py`.

    Args:
        Ninguno.

    Returns:
        None.
    """
    # Leemos la latitud global configurada en la barra lateral para estimar β_óptimo
    mostrar_ficha_tecnica(
        "MÓDULO 1 · OPTIMIZACIÓN SOLAR POR GRADIENTE",
        "Modela la potencia fotovoltaica mediante el producto escalar n̂ · ŝ y calcula el vector gradiente "
        "∇P(β, γ). Usa la vista 3D izquierda para alinear el vector normal del panel con el rayo solar "
        "y la superficie derecha para localizar el máximo global donde ∇P = 0.",
        color_acento="#F59E0B",
    )
    latitud = float(st.session_state.get("latitud_sitio", 20.67))
    beta_sol_opt = float(np.clip(abs(latitud), 5.0, 75.0))

    # Distribución responsiva 30% controles / 70% visualización
    col_ctrl, col_viz = st.columns([3, 7], gap="large")

    # --- Panel izquierdo: Controles interactivos ---
    with col_ctrl:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Control Fotovoltaico</div>', unsafe_allow_html=True)
            # Cada slider está enlazado a st.session_state mediante `key`; al moverlo
            # Streamlit re-ejecuta el cálculo y actualiza las figuras sin recargar.
            beta_deg = st.slider(
                "Inclinación del panel β (°)",
                min_value=0.0,
                max_value=90.0,
                step=1.0,
                key="solar_inclinacion",
                help="0° = panel horizontal; 90° = panel vertical.",
            )
            gamma_deg = st.slider(
                "Orientación / Azimut γ (°)",
                min_value=-180.0,
                max_value=180.0,
                step=1.0,
                key="solar_azimut",
                help="0° = Sur geográfico, -90° = Este, +90° = Oeste.",
            )
            azimut_solar = st.slider(
                "Azimut solar simulado (°)",
                min_value=-90.0,
                max_value=90.0,
                value=15.0,
                step=5.0,
                help="Desplazamiento aparente del Sol durante el día.",
            )
            st.button(
                "Aplicar orientación óptima",
                on_click=_aplicar_orientacion_optima,
                args=(beta_sol_opt, azimut_solar),
                width="stretch",
                type="primary",
            )

            st.divider()
            st.markdown('<div class="section-kicker">Arreglo Fotovoltaico</div>', unsafe_allow_html=True)
            tipo_panel = st.selectbox(
                "Tipo de panel",
                options=list(TECNOLOGIAS_PANEL.keys()),
                key="solar_tipo_panel",
                help="Define la eficiencia nominal y el factor de rendimiento de la tecnología.",
            )
            num_paneles = int(
                st.number_input(
                    "Cantidad de paneles (N)",
                    min_value=1,
                    max_value=200,
                    step=1,
                    key="solar_num_paneles",
                    help="Número entero positivo de módulos instalados en el arreglo.",
                )
            )
            potencia_panel_w = float(
                st.number_input(
                    "Potencia nominal por panel (W)",
                    min_value=50.0,
                    max_value=1000.0,
                    step=10.0,
                    key="solar_potencia_panel_w",
                    on_change=_sincronizar_corriente_desde_p,
                    help="Potencia nominal STC por módulo (P = V · I).",
                )
            )
            c_v, c_i = st.columns(2)
            with c_v:
                voltaje_v = float(
                    st.number_input(
                        "Voltaje (V)",
                        min_value=10.0,
                        max_value=100.0,
                        step=0.5,
                        key="solar_voltaje_v",
                        on_change=_sincronizar_potencia_desde_vi,
                    )
                )
            with c_i:
                corriente_a = float(
                    st.number_input(
                        "Corriente (A)",
                        min_value=0.5,
                        max_value=30.0,
                        step=0.1,
                        key="solar_corriente_a",
                        on_change=_sincronizar_potencia_desde_vi,
                    )
                )

            spec_tec = TECNOLOGIAS_PANEL[tipo_panel]
            eficiencia_tec = float(spec_tec["eficiencia"])
            factor_tec = float(spec_tec["factor_rendimiento"])
            potencia_vi_w = voltaje_v * corriente_a
            p_nom_stc_kw = (num_paneles * potencia_panel_w * factor_tec) / 1000.0
            area_m2 = round((num_paneles * potencia_panel_w) / (1000.0 * eficiencia_tec), 2)

            st.caption(
                f"Consistencia: V·I = {potencia_vi_w:.1f} W · η = {eficiencia_tec * 100:.0f}% "
                f"(f = {factor_tec:.2f}) · Capacidad = {p_nom_stc_kw:.2f} kWp · Área = {area_m2:.2f} m²"
            )

    # --- Cálculo del gradiente y publicación hacia el Módulo de Energía ---
    potencia_kw, factor_cos, (grad_b, grad_g) = calcular_potencia_y_gradiente(
        beta_deg, gamma_deg, beta_sol_opt, azimut_solar, area_m2, p_nom_stc_kw=p_nom_stc_kw
    )

    # Guardamos en session_state las características del arreglo y el factor de orientación
    # para que energia.py integre la irradiancia efectiva en kWh/día y kWh/mes.
    st.session_state["solar_eficiencia_panel"] = eficiencia_tec
    st.session_state["solar_factor_tecnologia"] = factor_tec
    st.session_state["solar_potencia_pico_kw"] = p_nom_stc_kw
    st.session_state["solar_area_m2"] = area_m2
    st.session_state["solar_factor_orientacion"] = factor_cos
    st.session_state["solar_potencia_actual_kw"] = potencia_kw

    # --- Panel derecho: Métricas KPI y gráficas 3D ---
    with col_viz:
        k1, k2, k3 = st.columns(3)
        grad_norma = float(np.hypot(grad_b, grad_g))
        k1.metric("Potencia instantánea", f"{potencia_kw:.2f} kW", f"{factor_cos * 100:.1f}% captación")
        k2.metric("Gradiente ∇P (β, γ)", f"({grad_b:+.3f}, {grad_g:+.3f})", f"||∇P|| = {grad_norma:.3f} kW/°")
        k3.metric("Óptimo sugerido", f"β = {beta_sol_opt:.1f}° · γ = {azimut_solar:.0f}°", "∇P = 0")

        g_col1, g_col2 = st.columns(2)
        with g_col1:
            with st.container(border=True):
                st.plotly_chart(
                    _crear_figura_panel_3d(beta_deg, gamma_deg, beta_sol_opt, azimut_solar),
                    width="stretch",
                )
        with g_col2:
            with st.container(border=True):
                st.plotly_chart(
                    _crear_figura_superficie_potencia(
                        beta_deg, gamma_deg, beta_sol_opt, azimut_solar, area_m2, p_nom_stc_kw=p_nom_stc_kw
                    ),
                    width="stretch",
                )

    # --- 4. Documentación Matemática Colapsable para Defensa ---
    with st.expander("Modelo matemático y ecuaciones", expanded=False):
        mostrar_tarjeta_matematica(
            "Gradiente y Producto Escalar",
            r"""La potencia instantánea depende del coseno del ángulo de incidencia entre el vector normal del panel $\hat{n}(\beta, \gamma)$ y el vector solar $\hat{s}$:

$$P(\beta, \gamma) = P_{\text{pico}}\,(\hat{n} \cdot \hat{s})$$

El vector gradiente $\nabla P = \left(\frac{\partial P}{\partial \beta}, \frac{\partial P}{\partial \gamma}\right)$ apunta en la dirección de máximo crecimiento de potencia.""",
        )
        modelo = _construir_modelo_simbolico_solar()
        st.latex(r"P(\beta, \gamma) = " + sp.latex(modelo["potencia_expr"]))
        st.latex(r"\frac{\partial P}{\partial \beta} = " + sp.latex(modelo["dP_dbeta_expr"]))
        st.latex(r"\frac{\partial P}{\partial \gamma} = " + sp.latex(modelo["dP_dgamma_expr"]))

    # TODO (Integrante 2): Opcionalmente agregar curva horaria de seguimiento solar (tracking 1 eje vs fijo).
