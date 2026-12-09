"""
Módulo 2B — Divergencia, Rotacional y Zonas Aptas (`modules/eolico_operadores.py`).

Función dentro del simulador:
    Calcula simbólica y numéricamente los operadores diferenciales de primer orden
    (divergencia y rotacional) sobre el campo vectorial de viento V(x, y) definido
    en `eolico_campo.py`, genera sus mapas de calor interactivos y clasifica el
    terreno en zonas aptas, de precaución y no aptas para instalar aerogeneradores.

Responsable del equipo (Nabla Chiapas):
    Jose Damian Anzueto (Matrícula: 253732) — Líder de Operadores Vectoriales y Zonas Aptas.

Conceptos de Cálculo Vectorial implementados:
    - Divergencia bidimensional: ∇ · V = ∂Vx/∂x + ∂Vy/∂y (fuentes/sumideros o
      aceleración/compresión local del flujo de aire, unidades s⁻¹).
    - Rotacional 2D (componente perpendicular k̂): (∇ × V)_z = ∂Vy/∂x - ∂Vx/∂y
      (cuantificación de vorticidad y turbulencia rotacional, unidades s⁻¹).
    - Optimización espacial restringida por umbrales físicos sobre malla 2D.
"""

from typing import Dict, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

from .eolico_campo import evaluar_campo_en_malla, obtener_campo_viento_simbolico
from .utils import aplicar_estilo_plotly, mostrar_ficha_tecnica, mostrar_tarjeta_matematica


# ==============================================================================
# --- 1. Modelo Matemático: Operadores Diferenciales Simbólicos ---
# ==============================================================================
@st.cache_resource
def _construir_operadores_simbolicos() -> Dict[str, object]:
    """Deriva simbólicamente divergencia y rotacional del campo V(x, y) con SymPy.

    Reutiliza las expresiones simbólicas `(vx_expr, vy_expr)` exportadas por
    `eolico_campo.py` para garantizar coherencia exacta entre los módulos 2A y 2B.

    Args:
        Ninguno.

    Returns:
        Dict[str, object]: Diccionario con expresiones SymPy (`div_expr`, `rot_z_expr`)
        y sus funciones compiladas a NumPy (`fn_div`, `fn_rot`).

    Ecuaciones matemáticas implementadas:
        ∇ · V = ∂Vx/∂x + ∂Vy/∂y
        (∇ × V)_z = ∂Vy/∂x - ∂Vx/∂y
    """
    campo = obtener_campo_viento_simbolico()
    x, y = campo["x"], campo["y"]
    v0, turb = campo["v0"], campo["turb"]
    vx, vy = campo["vx_expr"], campo["vy_expr"]

    # Divergencia: mide la expansión (+) o compresión (-) neta del flujo por unidad de área
    # (se omite sp.simplify sobre exponenciales gaussianas para mantener tiempo de carga < 0.1 s)
    div_expr = sp.diff(vx, x) + sp.diff(vy, y)

    # Rotacional (componente z): mide el giro local / vorticidad del campo de velocidades
    rot_z_expr = sp.diff(vy, x) - sp.diff(vx, y)

    # Compilación a funciones vectorizadas de NumPy para evaluar mallas de 41×41 nodos en vivo
    fn_div = sp.lambdify((x, y, v0, turb), div_expr, "numpy")
    fn_rot = sp.lambdify((x, y, v0, turb), rot_z_expr, "numpy")

    return {
        "div_expr": div_expr,
        "rot_z_expr": rot_z_expr,
        "fn_div": fn_div,
        "fn_rot": fn_rot,
    }


def evaluar_operadores_y_aptitud(
    v0: float,
    turbulencia: float,
    v_min_apta: float,
    rot_max_apto: float,
) -> Dict[str, object]:
    """Evalúa divergencia, rotacional y clasificación de aptitud en la malla espacial.

    Args:
        v0 (float): Velocidad base del viento (m/s).
        turbulencia (float): Intensidad del vórtice rotacional (adimensional).
        v_min_apta (float): Umbral mínimo de rapidez para zona apta (m/s).
        rot_max_apto (float): Umbral máximo tolerable de `|(∇ × V)_z|` (s⁻¹).

    Returns:
        Dict[str, object]: Matrices espaciales (`rapidez`, `div`, `rot_z`, `aptitud`),
        vector de coordenadas `ejes` (m) y el punto óptimo sugerido (`opt_x`, `opt_y`,
        `opt_v`, `opt_rot`).

    Criterio matemático de clasificación:
        - Zona Apta (2): ||V|| >= v_min_apta  y  |(∇ × V)_z| <= rot_max_apto
        - Precaución (1): ||V|| >= 0.75·v_min_apta  y  |(∇ × V)_z| <= 1.6·rot_max_apto
        - No Apta (0): Resto del dominio (viento insuficiente o alta turbulencia).
    """
    operadores = _construir_operadores_simbolicos()
    X, Y, _, _, rapidez = evaluar_campo_en_malla(v0, turbulencia, limite_m=100.0, n_puntos=41)

    # Evaluación de ambos operadores escalares/pseudoescalares sobre toda la malla 2D
    div_malla = np.asarray(operadores["fn_div"](X, Y, v0, turbulencia), dtype=float)
    rot_malla = np.asarray(operadores["fn_rot"](X, Y, v0, turbulencia), dtype=float)
    abs_rot = np.abs(rot_malla)

    # Clasificación numérica categórica: 2 = Apta, 1 = Precaución, 0 = No apta
    aptitud = np.zeros_like(rapidez, dtype=int)
    es_apta = (rapidez >= v_min_apta) & (abs_rot <= rot_max_apto)
    es_precaucion = (rapidez >= v_min_apta * 0.75) & (~es_apta) & (abs_rot <= rot_max_apto * 1.6)
    aptitud[es_precaucion] = 1
    aptitud[es_apta] = 2

    # Búsqueda del punto óptimo: maximiza rapidez penalizando vorticidad dentro de zona segura
    puntuacion = np.where(abs_rot <= rot_max_apto, rapidez - 2.0 * abs_rot, -999.0)
    idx_opt = np.unravel_index(np.argmax(puntuacion), puntuacion.shape)

    return {
        "ejes": X[0, :],
        "rapidez": rapidez,
        "div": div_malla,
        "rot_z": rot_malla,
        "aptitud": aptitud,
        "opt_x": float(X[idx_opt]),
        "opt_y": float(Y[idx_opt]),
        "opt_v": float(rapidez[idx_opt]),
        "opt_rot": float(rot_malla[idx_opt]),
    }


def _evaluar_punto(
    pos_x: float,
    pos_y: float,
    v0: float,
    turbulencia: float,
    v_min_apta: float,
    rot_max_apto: float,
) -> Tuple[float, float, float, str, str]:
    """Evalúa rapidez, divergencia, rotacional y diagnóstico puntual en `(pos_x, pos_y)`.

    Args:
        pos_x (float): Coordenada X del aerogenerador (m).
        pos_y (float): Coordenada Y del aerogenerador (m).
        v0 (float): Velocidad base del viento (m/s).
        turbulencia (float): Intensidad de vórtice (adimensional).
        v_min_apta (float): Velocidad mínima requerida (m/s).
        rot_max_apto (float): Rotacional máximo tolerable (s⁻¹).

    Returns:
        Tuple[float, float, float, str, str]: `(rapidez, div_val, rot_val, etiqueta, clase_css)`.
    """
    campo = obtener_campo_viento_simbolico()
    ops = _construir_operadores_simbolicos()

    vx = float(campo["fn_vx"](pos_x, pos_y, v0, turbulencia))
    vy = float(campo["fn_vy"](pos_x, pos_y, v0, turbulencia))
    rap = float(np.hypot(vx, vy))
    div_val = float(ops["fn_div"](pos_x, pos_y, v0, turbulencia))
    rot_val = float(ops["fn_rot"](pos_x, pos_y, v0, turbulencia))

    if rap >= v_min_apta and abs(rot_val) <= rot_max_apto:
        return rap, div_val, rot_val, "ZONA APTA", "status-apto"
    if rap >= v_min_apta * 0.75 and abs(rot_val) <= rot_max_apto * 1.6:
        return rap, div_val, rot_val, "PRECAUCIÓN (Turbulencia o velocidad moderada)", "status-precaucion"
    return rap, div_val, rot_val, "NO APTA (Alta vorticidad o viento insuficiente)", "status-no-apto"


# ==============================================================================
# --- 2. Visualización Interactiva de Mapas (Plotly) ---
# ==============================================================================
def _heatmap_operador(
    ejes: np.ndarray,
    matriz: np.ndarray,
    titulo: str,
    colorscale: str,
    unidad: str,
    pos_x: float,
    pos_y: float,
) -> go.Figure:
    """Construye un mapa de calor Plotly para visualizar divergencia o rotacional.

    Args:
        ejes (np.ndarray): Coordenadas espaciales en X e Y (m).
        matriz (np.ndarray): Matriz 2D con valores del operador (s⁻¹).
        titulo (str): Título de la gráfica.
        colorscale (str): Escala de color Plotly (`Tealrose`, `RdBu_r`, etc.).
        unidad (str): Unidad física mostrada en la barra de color (`1/s`).
        pos_x (float): Coordenada X de la turbina actual (m).
        pos_y (float): Coordenada Y de la turbina actual (m).

    Returns:
        go.Figure: Mapa de calor interactivo con marcador blanco de la posición actual.
    """
    fig = go.Figure(
        data=go.Heatmap(
            x=ejes,
            y=ejes,
            z=matriz,
            colorscale=colorscale,
            colorbar=dict(title=unidad),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[pos_x],
            y=[pos_y],
            mode="markers",
            marker=dict(size=11, color="#F59E0B", line=dict(color="#0B1120", width=2)),
            name="Turbina actual",
        )
    )
    aplicar_estilo_plotly(fig, titulo, altura=360, es_3d=False)
    fig.update_layout(
        title_y=0.96,
        title_yanchor="top",
        margin=dict(t=60, b=80, l=45, r=20),
        xaxis_title="X (m)",
        yaxis_title="Y (m)",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


# ==============================================================================
# --- 3. Controles e Interfaz en Tiempo Real ---
# ==============================================================================
def render() -> None:
    """Renderiza el Módulo 2B (Operadores Vectoriales y Zonas Aptas).

    Lee de `st.session_state` los parámetros configurados en la pestaña 2A
    (`eolico_v0`, `eolico_turbulencia`, `eolico_pos_x`, `eolico_pos_y`) para
    mantener sincronizados ambos módulos eólicos en tiempo real.

    Args:
        Ninguno.

    Returns:
        None.
    """
    # Recuperamos el estado compartido desde el Módulo 2A (eolico_campo.py)
    mostrar_ficha_tecnica(
        "MÓDULO 2B · DIVERGENCIA, ROTACIONAL Y ZONAS APTAS",
        "Resuelve simbólicamente la divergencia (∇ · V) y el rotacional vertical (∇ × V)z sobre el campo "
        "de viento. Interpreta los mapas de calor para detectar zonas de aceleración laminar y evitar "
        "regiones de alta vorticidad en el mapa de aptitud verde/ámbar/rojo.",
        color_acento="#06B6D4",
    )
    v0 = float(st.session_state.get("eolico_v0", 7.5))
    turbulencia = float(st.session_state.get("eolico_turbulencia", 1.2))
    pos_x = float(st.session_state.get("eolico_pos_x", 0.0))
    pos_y = float(st.session_state.get("eolico_pos_y", 0.0))

    col_ctrl, col_viz = st.columns([3, 7], gap="large")

    # --- Panel izquierdo: Umbrales de diseño y diagnóstico puntual ---
    with col_ctrl:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Criterios de Aptitud Eólica</div>', unsafe_allow_html=True)
            v_min_apta = st.slider("Velocidad mínima requerida (m/s)", 3.0, 10.0, 6.0, 0.5)
            rot_max_apto = st.slider("Rotacional máximo tolerable (1/s)", 0.02, 0.30, 0.08, 0.01)

            res = evaluar_operadores_y_aptitud(v0, turbulencia, v_min_apta, rot_max_apto)
            rap, div_val, rot_val, etiqueta, clase_css = _evaluar_punto(
                pos_x, pos_y, v0, turbulencia, v_min_apta, rot_max_apto
            )

            st.markdown(
                f"<div style='margin:0.5rem 0;'>"
                f"<span style='font-size:0.82rem;color:#64748B;'>Diagnóstico en ({pos_x:.0f} m, {pos_y:.0f} m):</span><br/>"
                f"<span class='status-badge {clase_css}'>{etiqueta}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.metric("Punto óptimo sugerido", f"({res['opt_x']:.0f}, {res['opt_y']:.0f}) m", f"||V|| = {res['opt_v']:.2f} m/s")

    # --- Panel derecho: Métricas puntuales y mapas espaciales ---
    with col_viz:
        k1, k2, k3 = st.columns(3)
        k1.metric("Rapidez local ||V||", f"{rap:.2f} m/s")
        k2.metric("Divergencia (∇·V)", f"{div_val:+.4f} s⁻¹")
        k3.metric("Rotacional vertical (∇×V)z", f"{rot_val:+.4f} s⁻¹")

        col_h1, col_h2 = st.columns(2)
        with col_h1:
            with st.container(border=True):
                st.plotly_chart(
                    _heatmap_operador(
                        res["ejes"], res["div"], "Divergencia (∇ · V)", "Tealrose", "1/s", pos_x, pos_y
                    ),
                    width="stretch",
                )
        with col_h2:
            with st.container(border=True):
                st.plotly_chart(
                    _heatmap_operador(
                        res["ejes"], res["rot_z"], "Rotacional (∇ × V)_z", "RdBu_r", "1/s", pos_x, pos_y
                    ),
                    width="stretch",
                )

        # Mapa categórico de zonas aptas (Rojo = No apta, Ámbar = Precaución, Verde = Apta)
        with st.container(border=True):
            fig_apt = go.Figure(
                data=go.Heatmap(
                    x=res["ejes"],
                    y=res["ejes"],
                    z=res["aptitud"],
                    zmin=0,
                    zmax=2,
                    colorscale=[[0.0, "#EF4444"], [0.5, "#F59E0B"], [1.0, "#10B981"]],
                    colorbar=dict(
                        title="Zona",
                        tickvals=[0, 1, 2],
                        ticktext=["No apta", "Precaución", "Apta"],
                    ),
                )
            )
            pos_texto = (
                ["bottom center", "top center"]
                if pos_y <= res["opt_y"]
                else ["top center", "bottom center"]
            )
            fig_apt.add_trace(
                go.Scatter(
                    x=[pos_x, res["opt_x"]],
                    y=[pos_y, res["opt_y"]],
                    mode="markers+text",
                    text=["Actual", "Óptimo"],
                    textposition=pos_texto,
                    textfont=dict(color="#0F172A"),
                    marker=dict(size=10, color=["#0284C7", "#FFFFFF"], line=dict(color="#0F172A", width=2)),
                    showlegend=False,
                )
            )
            aplicar_estilo_plotly(fig_apt, "Clasificación Espacial de Zonas Aptas", altura=360, es_3d=False)
            fig_apt.update_layout(
                title_y=0.96,
                title_yanchor="top",
                margin=dict(t=60, b=55, l=45, r=20),
                xaxis_title="X (m)",
                yaxis_title="Y (m)",
            )
            st.plotly_chart(fig_apt, width="stretch")

    # --- 4. Documentación Matemática Colapsable para Defensa ---
    with st.expander("Modelo matemático y ecuaciones", expanded=False):
        mostrar_tarjeta_matematica(
            "Operadores Diferenciales Vectoriales",
            r"""La **divergencia** $\nabla \cdot \vec{V} = \frac{\partial V_x}{\partial x} + \frac{\partial V_y}{\partial y}$ detecta zonas de expansión o compresión del flujo de aire. El **rotacional** $(\nabla \times \vec{V})_z = \frac{\partial V_y}{\partial x} - \frac{\partial V_x}{\partial y}$ cuantifica la vorticidad y turbulencia que provocan fatiga mecánica.""",
        )
        ops = _construir_operadores_simbolicos()
        st.latex(r"\nabla \cdot \vec{V} = " + sp.latex(ops["div_expr"]))
        st.latex(r"(\nabla \times \vec{V})_z = " + sp.latex(ops["rot_z_expr"]))

    # TODO (Integrante 4): Añadir análisis de sensibilidad al cambiar el radio de turbulencia o rugosidad.
