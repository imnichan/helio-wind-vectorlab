"""
Módulo Principal de Entrada y Orquestación (`app.py`).

Función dentro del simulador:
    Punto de entrada web de Streamlit. Configura la interfaz responsiva para
    computadora y celular, carga la hoja de estilos institucional, inicializa las
    variables compartidas en `st.session_state`, renderiza los perfiles regionales
    de México y parámetros globales en la barra lateral, despliega el mapa
    interactivo nacional y coordina la navegación por pestañas entre los cinco
    apartados del simulador.

Responsable del equipo (Nabla Chiapas):
    Alexander Arroyo Ruiz (Matrícula: 253426) — Arquitecto UI/Responsive, Integración, Despliegue y Manual.

Conceptos de Cálculo Vectorial coordinados en la plataforma:
    - Optimización mediante Vector Gradiente (∇P) en el módulo Solar.
    - Campos Vectoriales 2D (V), Divergencia (∇ · V) y Rotacional (∇ × V) en Eólico.
    - Integrales Dobles de superficie (∬ I dA) e Integrales de Línea (∫ F · dr) en Energía.
    - Traducción del balance energético neto a Impacto económico y ambiental.
"""

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from modules import eolico_campo, eolico_operadores, energia, impacto, solar
from modules.utils import (
    PERFILES_MEXICO,
    aplicar_estilo_plotly,
    cargar_css,
    inicializar_estado,
    marcar_perfil_personalizado,
    validar_rango,
)

# ==============================================================================
# --- 1. Configuración Inicial de Página ---
# ==============================================================================
# Debe ejecutarse como la primera instrucción de Streamlit para fijar el título,
# el diseño ancho (`layout="wide"`) y el comportamiento adaptativo de la barra lateral.
st.set_page_config(
    page_title="Helio-Wind VectorLab · Cálculo Vectorial",
    page_icon=":material/bolt:",
    layout="wide",
    initial_sidebar_state="auto",
)


# ==============================================================================
# --- 2. Controles Globales y Perfiles Regionales en Barra Lateral ---
# ==============================================================================
def _aplicar_perfil_regional() -> None:
    """Actualiza las variables globales al seleccionar una ciudad de México.

    Se ejecuta como callback `on_change` antes de redibujar los controles,
    propagando latitud, HSP, irradiancia y viento base hacia todos los módulos.

    Args:
        Ninguno. Lee `st.session_state["sitio_seleccionado"]`.

    Returns:
        None.
    """
    sitio = st.session_state.get("sitio_seleccionado", "Personalizado")
    if sitio in PERFILES_MEXICO:
        perfil = PERFILES_MEXICO[sitio]
        st.session_state["latitud_sitio"] = float(perfil["latitud"])
        st.session_state["longitud_sitio"] = float(perfil["longitud"])
        st.session_state["horas_sol_pico"] = float(perfil["hsp"])
        st.session_state["irradiancia_sitio_w_m2"] = float(perfil["irradiancia"])
        st.session_state["eolico_v0"] = float(perfil["viento_base"])


def _render_sidebar() -> None:
    """Renderiza la barra lateral con selector regional y parámetros globales.

    Cada vez que el usuario modifica cualquiera de estos controles, Streamlit
    re-ejecuta el script completo en milisegundos (sin recargar el navegador) y
    propaga los nuevos valores vía `st.session_state` hacia todos los módulos.

    Args:
        Ninguno. Lee y actualiza directamente `st.session_state`.

    Returns:
        None. Dibuja los widgets directamente en el contenedor `st.sidebar`.
    """
    with st.sidebar:
        st.markdown("### Parámetros Globales")
        st.caption("Variables base sincronizadas en todo el simulador.")

        opciones_sitio = list(PERFILES_MEXICO.keys()) + ["Personalizado"]
        st.selectbox(
            "Sitio / Perfil Regional (México)",
            options=opciones_sitio,
            key="sitio_seleccionado",
            on_change=_aplicar_perfil_regional,
            help="Precarga latitud, Horas Sol Pico (HSP), irradiancia promedio y viento base v₀ reales de México.",
        )

        # La latitud define la inclinación óptima de referencia (β ≈ |latitud|) en solar.py
        lat = st.number_input(
            "Latitud del sitio (°)",
            min_value=-65.0,
            max_value=65.0,
            step=0.5,
            key="latitud_sitio",
            on_change=marcar_perfil_personalizado,
            help="Alimenta al módulo Solar para calcular el ángulo de inclinación óptimo (β ≈ |latitud|).",
        )
        # Validación preventiva de rango geográfico antes de propagar al modelo solar
        _, ok_lat, msg_lat = validar_rango(lat, -65.0, 65.0, "Latitud")
        if not ok_lat:
            st.warning(msg_lat)

        # Longitud geográfica (°): sincronizada con el perfil regional y el marcador del mapa
        lon = st.number_input(
            "Longitud del sitio (°)",
            min_value=-180.0,
            max_value=180.0,
            step=0.5,
            key="longitud_sitio",
            on_change=marcar_perfil_personalizado,
            help="Coordenada de longitud geográfica del sitio; actualiza el marcador activo en el mapa de México.",
        )
        _, ok_lon, msg_lon = validar_rango(lon, -180.0, 180.0, "Longitud")
        if not ok_lon:
            st.warning(msg_lon)

        # Horas Sol Pico (h/día): multiplica la potencia integrada en energia.py
        st.slider(
            "Horas Sol Pico (h/día)",
            min_value=2.0,
            max_value=8.5,
            step=0.1,
            key="horas_sol_pico",
            on_change=marcar_perfil_personalizado,
            help="Alimenta al módulo Energía para convertir la integral doble de irradiancia a kWh/día y kWh/mes.",
        )
        # Demanda mensual (kWh/mes): referencia para calcular % de cobertura en impacto.py
        st.number_input(
            "Consumo mensual (kWh/mes)",
            min_value=50.0,
            max_value=10000.0,
            step=25.0,
            key="consumo_mensual_kwh",
            help="Alimenta al módulo Impacto para evaluar porcentaje de cobertura y excedentes inyectados.",
        )
        # Tarifa eléctrica (MXN/kWh): factor de conversión monetaria en impacto.py
        st.number_input(
            "Tarifa eléctrica (MXN/kWh)",
            min_value=0.5,
            max_value=12.0,
            step=0.1,
            key="tarifa_kwh",
            help="Alimenta al módulo Impacto para estimar el ahorro económico mensual y anual en MXN.",
        )

        with st.expander("¿Para qué sirven estos parámetros?", expanded=False):
            st.markdown(
                "- **Perfil Regional:** Sincroniza latitud, longitud, HSP, irradiancia y viento base `v₀` del sitio.\n"
                "- **Latitud y Longitud (°):** Definen la inclinación solar óptima en **Solar** y la ubicación activa en el mapa.\n"
                "- **Horas Sol Pico (h/día):** Escala la generación diaria y mensual en **Energía**.\n"
                "- **Consumo y Tarifa:** Calculan cobertura, ahorro y excedentes en **Impacto**."
            )

        st.divider()
        st.caption("Helio-Wind VectorLab · Equipo Nabla Chiapas")


# ==============================================================================
# --- 3. Mapa Interactivo de Potencial en México (Plotly) ---
# ==============================================================================
def _crear_mapa_mexico(sitio_actual: str, lat_actual: float, lon_actual: float) -> go.Figure:
    """Construye un mapa geográfico interactivo de las estaciones de `PERFILES_MEXICO`.

    Args:
        sitio_actual (str): Nombre de la ciudad seleccionada o `'Personalizado'`.
        lat_actual (float): Latitud activa del sitio (grados °).
        lon_actual (float): Longitud activa del sitio (grados °).

    Returns:
        go.Figure: Mapa Plotly `go.Scattergeo` centrado en México (`[14, 33]` lat,
        `[-118, -86]` lon) con fondo blanco, coloreado por irradiancia y marcador activo.
    """
    ciudades = list(PERFILES_MEXICO.keys())
    lats = [PERFILES_MEXICO[c]["latitud"] for c in ciudades]
    lons = [PERFILES_MEXICO[c]["longitud"] for c in ciudades]
    irrs = [PERFILES_MEXICO[c]["irradiancia"] for c in ciudades]
    hsps = [PERFILES_MEXICO[c]["hsp"] for c in ciudades]
    vientos = [PERFILES_MEXICO[c]["viento_base"] for c in ciudades]

    # Tamaño proporcional a la combinación de recurso solar (HSP) y eólico (v₀)
    tamanos = [12 + 1.6 * (h + v * 0.5) for h, v in zip(hsps, vientos)]
    # Etiquetas breves sobre el mapa y posiciones diferenciadas en Chiapas/Istmo para evitar encimes
    etiquetas_mapa = [c.split(",")[0] for c in ciudades]
    posiciones_mapa = {
        "La Ventosa, Oaxaca": "top left",
        "Arriaga, Chiapas": "bottom center",
        "Tuxtla Gutiérrez, Chiapas": "top right",
        "Suchiapa, Chiapas": "bottom right",
        "Ciudad de México": "bottom left",
        "Guadalajara, Jalisco": "top left",
        "Monterrey, Nuevo León": "top right",
        "Hermosillo, Sonora": "top center",
        "Mérida, Yucatán": "top center",
    }
    textpositions = [posiciones_mapa.get(c, "top center") for c in ciudades]
    customdata = list(zip(irrs, hsps, vientos, ciudades))

    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lat=lats,
            lon=lons,
            text=etiquetas_mapa,
            customdata=customdata,
            mode="markers+text",
            textposition=textpositions,
            textfont=dict(size=10, color="#0F172A"),
            marker=dict(
                size=tamanos,
                color=irrs,
                colorscale=[[0.0, "#FDE68A"], [0.5, "#F59E0B"], [1.0, "#B45309"]],
                colorbar=dict(title="W/m²", thickness=12, len=0.75),
                line=dict(color="#FFFFFF", width=1.5),
                opacity=0.92,
            ),
            hovertemplate=(
                "<b>%{customdata[3]}</b><br>"
                "Irradiancia promedio: %{customdata[0]:.0f} W/m²<br>"
                "Horas Sol Pico: %{customdata[1]:.1f} h/día<br>"
                "Viento base v₀: %{customdata[2]:.1f} m/s"
                "<extra></extra>"
            ),
            name="Estaciones",
            showlegend=False,
        )
    )

    # Anillo de resaltado para la ubicación actualmente activa (preset o personalizada)
    fig.add_trace(
        go.Scattergeo(
            lat=[lat_actual],
            lon=[lon_actual],
            mode="markers+text" if sitio_actual == "Personalizado" else "markers",
            text=["Sitio personalizado"] if sitio_actual == "Personalizado" else None,
            textposition="top center",
            textfont=dict(size=10, color="#0284C7"),
            marker=dict(
                size=26,
                color="rgba(2, 132, 199, 0.15)",
                line=dict(color="#0284C7", width=2.5),
            ),
            hovertemplate=(
                f"<b>Sitio activo: {sitio_actual}</b><br>"
                f"Latitud: {lat_actual:.3f}°<br>"
                f"Longitud: {lon_actual:.3f}°<extra></extra>"
            ),
            name=f"Seleccionado: {sitio_actual}",
            showlegend=False,
        )
    )

    aplicar_estilo_plotly(fig, "Potencial Solar y Eólico por Región en México", altura=350, es_3d=False)
    fig.update_layout(
        margin=dict(l=10, r=10, t=48, b=10),
        geo=dict(
            scope="north america",
            resolution=50,
            lataxis_range=[14, 33],
            lonaxis_range=[-118, -86],
            showland=True,
            landcolor="#F1F5F9",
            showocean=True,
            oceancolor="#FFFFFF",
            showcountries=True,
            countrycolor="#64748B",
            showsubunits=True,
            subunitcolor="#CBD5E1",
            bgcolor="#FFFFFF",
        ),
    )
    return fig


# ==============================================================================
# --- 4. Orquestación Principal e Interfaz por Pestañas ---
# ==============================================================================
def main() -> None:
    """Función principal de ejecución y navegación del simulador web.

    Flujo de ejecución en cada interacción del usuario:
        1. Carga la hoja CSS responsiva (`assets/styles.css`).
        2. Inicializa llaves por defecto en `st.session_state` si es la primera visita.
        3. Dibuja los parámetros globales y perfiles regionales en la barra lateral.
        4. Presenta el encabezado, el mapa interactivo de México y delega cada
           módulo dentro de su pestaña correspondiente (`st.tabs`).

    Args:
        Ninguno.

    Returns:
        None.
    """
    # --- Carga de estilos e inicialización de estado compartido ---
    ruta_base = Path(__file__).resolve().parent
    cargar_css(ruta_base / "assets" / "styles.css")
    inicializar_estado()

    _render_sidebar()

    # --- Encabezado institucional compacto ---
    st.markdown(
        """
        <div class="app-header">
            <span class="app-header-badge">Helio-Wind VectorLab · Equipo Nabla Chiapas</span>
            <h1>Helio-Wind VectorLab</h1>
            <p>Simulador Web Interactivo de Cálculo Vectorial aplicado a Sistemas de Generación Distribuidos (Solar–Eólico).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Mapa interactivo regional colapsable (mantiene la vista principal despejada) ---
    sitio_actual = str(st.session_state.get("sitio_seleccionado", "Tuxtla Gutiérrez, Chiapas"))
    lat_actual = float(st.session_state.get("latitud_sitio", 16.75))
    lon_actual = float(st.session_state.get("longitud_sitio", -93.12))
    irr_actual = float(st.session_state.get("irradiancia_sitio_w_m2", 960.0))
    v0_actual = float(st.session_state.get("eolico_v0", 3.9))
    with st.expander(
        f"Mapa interactivo de irradiancia y potencial en México — Sitio activo: {sitio_actual} ({lat_actual:.2f}°, {lon_actual:.2f}° · {irr_actual:.0f} W/m², v₀ = {v0_actual:.1f} m/s)",
        expanded=False,
    ):
        st.plotly_chart(_crear_mapa_mexico(sitio_actual, lat_actual, lon_actual), width="stretch")

    # --- Navegación segmentada entre módulos (sin recargar la página) ---
    # Al renderizarse los 5 bloques en el mismo ciclo de ejecución, los resultados
    # calculados en Solar/Eólico/Energía alimentan de inmediato al módulo Impacto.
    tab_solar, tab_eolico_campo, tab_eolico_ops, tab_energia, tab_impacto = st.tabs(
        [
            "Solar",
            "Eólico · Campo",
            "Eólico · Operadores",
            "Energía",
            "Impacto",
        ]
    )

    with tab_solar:
        solar.render()

    with tab_eolico_campo:
        eolico_campo.render()

    with tab_eolico_ops:
        eolico_operadores.render()

    with tab_energia:
        energia.render()

    with tab_impacto:
        impacto.render()

    # --- Pie de página discreto acorde al tema oscuro ---
    st.divider()
    st.caption(
        "Helio-Wind VectorLab · Desarrollado por Nabla Chiapas · "
        "Ingeniería en Tecnologías de la Información e Innovación Digital (4.º Cuatrimestre)"
    )


if __name__ == "__main__":
    main()
