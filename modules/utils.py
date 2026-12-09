"""
Módulo de Utilidades Transversales y Constantes Físicas (`modules/utils.py`).

Función dentro del simulador:
    Centraliza las constantes físicas estándar, los supuestos académicos del
    modelo, la validación de rangos numéricos, la inicialización de la memoria de
    sesión compartida (`st.session_state`) y las utilidades visuales reutilizables
    (inyección de CSS y estilo base transparente para gráficas Plotly).

Responsable del equipo (Nabla Chiapas):
    Alexander Arroyo Ruiz (Matrícula: 253426) — Arquitecto UI/Responsive, Integración, Despliegue y Manual.

Conceptos matemáticos y físicos de soporte:
    - Constantes físicas normalizadas: irradiancia STC (1000 W/m²), densidad del
      aire (1.225 kg/m³), límite teórico de Betz (16/27) y factor de emisión CO₂.
    - Gestión de estado compartido para encadenar cálculos entre módulos
      (potencia instantánea → integrales de energía → balance económico/ambiental).
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import streamlit as st

# ==============================================================================
# --- 1. Constantes Físicas y Supuestos del Modelo ---
# ==============================================================================
CONSTANTES_FISICAS: Dict[str, float] = {
    "IRRADIANCIA_STC_W_M2": 1000.0,       # Irradiancia solar estándar STC (W/m²)
    "EFICIENCIA_SOLAR_BASE": 0.20,        # Eficiencia nominal fotovoltaica (20%, adimensional)
    "HORAS_SOL_PICO_DEFAULT": 5.5,        # Horas Sol Pico promedio diario (h/día)
    "DENSIDAD_AIRE_KG_M3": 1.225,         # Densidad estándar del aire al nivel del mar (kg/m³)
    "LIMITE_BETZ": 16.0 / 27.0,           # Límite teórico máximo de aprovechamiento eólico (~0.5926)
    "COEF_POTENCIA_EOLICO_CP": 0.40,      # Coeficiente de potencia práctico Cp de turbina (adimensional)
    "DISPONIBILIDAD_EOLICA": 0.35,        # Factor de planta eólico promedio diario (35%, adimensional)
    "DIAS_POR_MES": 30.0,                 # Días estándar por mes comercial (días/mes)
    "FACTOR_EMISION_CO2_KG_KWH": 0.435,   # Factor de emisión de red eléctrica (kg CO₂/kWh)
    "TARIFA_ELECTRICA_MXN_KWH": 2.85,     # Tarifa eléctrica referencial (MXN/kWh)
}

SUPUESTOS_MODELO = [
    "Modelo solar bajo cielo despejado isotrópico con irradiancia máxima configurable.",
    "Efecto térmico y sombreado parcial simplificados mediante eficiencia global constante.",
    "Campo de viento estacionario bidimensional en plano horizontal a la altura del buje.",
    "Pérdidas de transmisión modeladas como campo vectorial de resistencia sobre el trayecto del cableado.",
    "Balance energético mensual calculado considerando 30 días estándar y factor de planta configurable.",
]

# Perfiles climáticos y geográficos referenciales de México para evaluación regional
PERFILES_MEXICO: Dict[str, Dict[str, float]] = {
    "La Ventosa, Oaxaca": {
        "latitud": 16.55,
        "longitud": -94.95,
        "hsp": 5.8,
        "irradiancia": 950.0,
        "viento_base": 9.8,
    },
    "Hermosillo, Sonora": {
        "latitud": 29.07,
        "longitud": -110.96,
        "hsp": 6.4,
        "irradiancia": 1050.0,
        "viento_base": 4.5,
    },
    "Monterrey, Nuevo León": {
        "latitud": 25.68,
        "longitud": -100.31,
        "hsp": 5.4,
        "irradiancia": 930.0,
        "viento_base": 5.5,
    },
    "Ciudad de México": {
        "latitud": 19.43,
        "longitud": -99.13,
        "hsp": 5.1,
        "irradiancia": 910.0,
        "viento_base": 3.8,
    },
    "Guadalajara, Jalisco": {
        "latitud": 20.66,
        "longitud": -103.35,
        "hsp": 5.6,
        "irradiancia": 960.0,
        "viento_base": 4.2,
    },
    "Mérida, Yucatán": {
        "latitud": 20.97,
        "longitud": -89.59,
        "hsp": 5.7,
        "irradiancia": 940.0,
        "viento_base": 5.2,
    },
    "Tuxtla Gutiérrez, Chiapas": {
        "latitud": 16.75,
        "longitud": -93.12,
        "hsp": 5.6,
        "irradiancia": 960.0,
        "viento_base": 3.9,
    },
    "Arriaga, Chiapas": {
        "latitud": 16.24,
        "longitud": -93.90,
        "hsp": 5.8,
        "irradiancia": 980.0,
        "viento_base": 8.6,
    },
    "Suchiapa, Chiapas": {
        "latitud": 16.615,
        "longitud": -93.100,
        "hsp": 5.6,
        "irradiancia": 965.0,
        "viento_base": 4.1,
    },
}

# Tecnologías fotovoltaicas disponibles y su factor de eficiencia/rendimiento nominal
TECNOLOGIAS_PANEL: Dict[str, Dict[str, float]] = {
    "Monocristalino": {
        "eficiencia": 0.21,
        "factor_rendimiento": 1.00,
    },
    "Policristalino": {
        "eficiencia": 0.17,
        "factor_rendimiento": 0.88,
    },
    "Amorfo": {
        "eficiencia": 0.10,
        "factor_rendimiento": 0.65,
    },
}


# ==============================================================================
# --- 2. Gestión de Estilos, Estado y Validación ---
# ==============================================================================
def cargar_css(ruta_css: Path) -> None:
    """Inyecta una hoja de estilos CSS personalizada en la interfaz de Streamlit.

    Args:
        ruta_css (Path): Ruta hacia el archivo `.css` (por ejemplo, `assets/styles.css`).

    Returns:
        None. Inserta un bloque `<style>` mediante `st.markdown` si el archivo existe.

    Principio aplicado:
        Personalización de la capa visual (tarjetas, barra segmentada y reglas
        responsivas `@media`) sin alterar la lógica de cálculo de los módulos.
    """
    if ruta_css.exists():
        contenido_css = ruta_css.read_text(encoding="utf-8")
        st.markdown(f"<style>{contenido_css}</style>", unsafe_allow_html=True)


def inicializar_estado() -> None:
    """Inicializa las variables compartidas en `st.session_state`.

    Este diccionario actúa como bus de datos en memoria para que todos los
    módulos intercambien valores en tiempo real sin recargar la página ni perder
    el estado de los controles cuando el usuario interactúa con otra pestaña.

    Args:
        Ninguno.

    Returns:
        None. Registra únicamente las llaves que aún no existen en `st.session_state`.
    """
    perfil_inicial = PERFILES_MEXICO["Tuxtla Gutiérrez, Chiapas"]
    valores_por_defecto: Dict[str, Any] = {
        # Perfil regional y parámetros globales (barra lateral en app.py)
        "sitio_seleccionado": "Tuxtla Gutiérrez, Chiapas",
        "latitud_sitio": perfil_inicial["latitud"],       # Latitud geográfica (grados °)
        "longitud_sitio": perfil_inicial["longitud"],     # Longitud geográfica (grados °)
        "consumo_mensual_kwh": 450.0,                     # Consumo eléctrico del usuario (kWh/mes)
        "tarifa_kwh": CONSTANTES_FISICAS["TARIFA_ELECTRICA_MXN_KWH"],  # Tarifa (MXN/kWh)
        "horas_sol_pico": perfil_inicial["hsp"],          # Horas Sol Pico (h/día)
        "irradiancia_sitio_w_m2": perfil_inicial["irradiancia"],  # Irradiancia media del sitio (W/m²)
        # Módulo 1: Solar (solar.py)
        "solar_inclinacion": 21.0,        # Ángulo de inclinación β del panel (grados °, 0-90)
        "solar_azimut": 0.0,              # Ángulo azimutal γ del panel (grados °, -180 a 180)
        "solar_tipo_panel": "Monocristalino",  # Tecnología del módulo fotovoltaico
        "solar_potencia_panel_w": 450.0,  # Potencia nominal por panel (W)
        "solar_voltaje_v": 41.5,          # Voltaje nominal de operación Vmp (V)
        "solar_corriente_a": 10.84,       # Corriente nominal de operación Imp (A)
        "solar_num_paneles": 6,           # Cantidad de paneles en el arreglo (N >= 1)
        "solar_eficiencia_panel": 0.21,   # Eficiencia nominal según tecnología (adimensional)
        "solar_factor_tecnologia": 1.00,  # Factor de rendimiento relativo de tecnología
        "solar_potencia_pico_kw": 2.70,   # Capacidad pico nominal instalada (kWp)
        "solar_area_m2": 12.86,           # Área activa del arreglo fotovoltaico (m²)
        "solar_factor_orientacion": 1.0,  # Factor coseno efectivo max(0, n̂ · ŝ) (adimensional)
        "solar_potencia_actual_kw": 2.4,  # Potencia solar instantánea estimada (kW)
        # Módulo 2: Eólico (eolico_campo.py y eolico_operadores.py)
        "eolico_v0": perfil_inicial["viento_base"],       # Velocidad base del viento (m/s)
        "eolico_turbulencia": 1.2,        # Intensidad del vórtice localizado (adimensional)
        "eolico_altura_m": 18.0,          # Altura del buje de la turbina sobre el suelo (m)
        "eolico_radio_aspas_m": 2.5,      # Radio R de las aspas del rotor (m)
        "eolico_pos_x": 0.0,              # Coordenada X del aerogenerador en el terreno (m)
        "eolico_pos_y": 0.0,              # Coordenada Y del aerogenerador en el terreno (m)
        "eolico_potencia_actual_kw": 1.5, # Potencia eólica instantánea estimada (kW)
        # Módulo 3: Energía -> alimenta a Módulo 4: Impacto
        "energia_solar_kwh_dia": 11.0,    # Generación solar diaria por integral doble (kWh/día)
        "energia_solar_kwh_mes": 330.0,   # Generación solar mensual acumulada (kWh/mes)
        "energia_eolica_kwh_dia": 10.0,   # Generación eólica diaria estimada (kWh/día)
        "energia_eolica_kwh_mes": 300.0,  # Generación eólica mensual acumulada (kWh/mes)
        "perdidas_kwh_dia": 0.9,          # Pérdidas diarias por integral de línea (kWh/día)
        "perdidas_kwh_mes": 27.0,         # Pérdidas mensuales por transmisión (kWh/mes)
        "energia_neta_kwh_mes": 603.0,    # Balance neto: Solar + Eólica - Pérdidas (kWh/mes)
    }

    for clave, valor in valores_por_defecto.items():
        if clave not in st.session_state:
            st.session_state[clave] = valor


def marcar_perfil_personalizado() -> None:
    """Cambia el selector regional a 'Personalizado' al editar variables manualmente.

    Args:
        Ninguno. Modifica `st.session_state["sitio_seleccionado"]` directamente.

    Returns:
        None.
    """
    st.session_state["sitio_seleccionado"] = "Personalizado"


def validar_rango(
    valor: float,
    minimo: float,
    maximo: float,
    nombre: str = "Parámetro",
) -> Tuple[float, bool, str]:
    """Valida que un parámetro numérico se encuentre dentro de un intervalo físico válido.

    Args:
        valor (float): Dato numérico ingresado por el usuario.
        minimo (float): Cota inferior permitida en las unidades del parámetro.
        maximo (float): Cota superior permitida en las unidades del parámetro.
        nombre (str): Etiqueta descriptiva para construir mensajes claros de alerta.

    Returns:
        Tuple[float, bool, str]: Tupla `(valor_ajustado, es_valido, mensaje)` donde
        `valor_ajustado` queda acotado a `[minimo, maximo]`.

    Principio aplicado:
        Acotamiento físico (clamping) para evitar entradas fuera de dominio en
        funciones trigonométricas, potencias o integrales definidas.
    """
    if valor < minimo:
        return (
            float(minimo),
            False,
            f"{nombre} ({valor}) es menor que el mínimo permitido ({minimo}). Se ajustó al límite.",
        )
    if valor > maximo:
        return (
            float(maximo),
            False,
            f"{nombre} ({valor}) excede el máximo permitido ({maximo}). Se ajustó al límite.",
        )
    return float(valor), True, ""


# ==============================================================================
# --- 3. Helpers Visuales Compartidos ---
# ==============================================================================
def mostrar_ficha_tecnica(
    titulo: str,
    descripcion: str,
    color_acento: str = "#06B6D4",
) -> None:
    """Renderiza una ficha técnica compacta de cabecera al inicio de cada pestaña.

    Args:
        titulo (str): Etiqueta técnica corta del módulo.
        descripcion (str): Resumen de 2–3 líneas sobre qué modela, qué operador
            resuelve y cómo interpretar sus gráficas (sin sintaxis LaTeX cruda).
        color_acento (str): Color hexadecimal de acento para el borde izquierdo.

    Returns:
        None.
    """
    st.markdown(
        f"""
        <div class="tech-brief" style="border-left-color: {color_acento};">
            <div class="tech-brief-title" style="color: {color_acento};">{titulo}</div>
            <div class="tech-brief-body">{descripcion}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def mostrar_tarjeta_matematica(titulo: str, contenido_markdown: str) -> None:
    """Renderiza una tarjeta nativa con fundamentación matemática y soporte KaTeX.

    Nota técnica:
        Se utiliza `st.container(border=True)` junto con `st.markdown(...)` puro
        (sin envoltorios `<div>` ni `unsafe_allow_html=True`) para que Streamlit
        procese correctamente las fórmulas LaTeX delimitadas por `$...$` y `$$...$$`.

    Args:
        titulo (str): Título breve del principio matemático explicado.
        contenido_markdown (str): Texto en Markdown con ecuaciones LaTeX válidas.

    Returns:
        None.
    """
    with st.container(border=True):
        st.markdown(f"**{titulo}**")
        st.markdown(contenido_markdown)


def aplicar_estilo_plotly(
    fig: Any,
    titulo: str,
    altura: int = 380,
    es_3d: bool = False,
) -> Any:
    """Aplica plantilla clara de alto contraste con fondo blanco a figuras Plotly.

    Args:
        fig (plotly.graph_objects.Figure): Figura Plotly previamente construida.
        titulo (str): Título principal de la gráfica.
        altura (int): Altura del lienzo en píxeles (`px`).
        es_3d (bool): Si es `True`, ajusta márgenes y rejillas de escena 3D blanca.

    Returns:
        plotly.graph_objects.Figure: La misma figura con `template="plotly_white"`,
        fondo blanco `#FFFFFF` y rejillas `#CBD5E1`.
    """
    margen = dict(l=12, r=12, t=48, b=12) if es_3d else dict(l=18, r=18, t=54, b=24)
    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=titulo,
            font=dict(size=13.5, color="#0F172A", family="sans-serif"),
            x=0.01,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="sans-serif", color="#334155", size=11.5),
        height=altura,
        margin=margen,
    )
    if es_3d:
        eje_3d = dict(
            gridcolor="#CBD5E1",
            zerolinecolor="#94A3B8",
            showbackground=True,
            backgroundcolor="#FFFFFF",
            color="#0F172A",
        )
        fig.update_layout(scene=dict(xaxis=eje_3d, yaxis=eje_3d, zaxis=eje_3d))
    else:
        fig.update_xaxes(
            showgrid=True,
            gridcolor="#CBD5E1",
            zerolinecolor="#94A3B8",
            color="#0F172A",
            automargin=True,
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="#CBD5E1",
            zerolinecolor="#94A3B8",
            color="#0F172A",
            automargin=True,
        )
    return fig
