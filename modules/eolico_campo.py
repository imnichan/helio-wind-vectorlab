"""
Módulo 2A — Aerogenerador Interactivo y Campo Vectorial del Viento (`modules/eolico_campo.py`).

Función dentro del simulador:
    Define simbólica y numéricamente el campo vectorial bidimensional del viento
    V(x, y) sobre un dominio espacial de [-100 m, 100 m]², grafica las líneas de
    corriente y vectores de velocidad con Matplotlib, calcula la potencia eólica
    extraíble según altura del buje y radio de aspas, y renderiza un esquema
    interactivo del aerogenerador en Plotly.

Responsable del equipo (Nabla Chiapas):
    Agustin Mauricio Gomez (Matrícula: 253404) — Líder de Módulo 2 (Eólico) y Campo Vectorial.

Conceptos de Cálculo Vectorial implementados:
    - Campo vectorial bidimensional V: R² → R², V(x, y) = (Vx(x, y), Vy(x, y)).
    - Norma euclidiana del campo ||V(x, y)|| = sqrt(Vx² + Vy²) como rapidez local.
    - Líneas de flujo / corriente (curvas tangentes al campo vectorial en cada punto).
    - Superposición de flujo uniforme, aceleración orográfica gaussiana y vórtice rotacional.
"""

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

from .utils import (
    CONSTANTES_FISICAS,
    aplicar_estilo_plotly,
    marcar_perfil_personalizado,
    mostrar_ficha_tecnica,
    mostrar_tarjeta_matematica,
)


# ==============================================================================
# --- 1. Modelo Matemático del Campo Vectorial y Turbina ---
# ==============================================================================
@st.cache_resource
def obtener_campo_viento_simbolico() -> Dict[str, object]:
    """Define simbólicamente el campo vectorial del viento V(x, y) = (Vx, Vy).

    Se comparte y reutiliza directamente en `eolico_operadores.py` para garantizar
    que la divergencia y el rotacional se calculen sobre exactamente el mismo campo.

    Args:
        Ninguno.

    Returns:
        Dict[str, object]: Diccionario con los símbolos (`x`, `y`, `v0`, `turb`),
        las expresiones simbólicas (`vx_expr`, `vy_expr`) y sus funciones numéricas
        compiladas (`fn_vx`, `fn_vy`).

    Ecuación matemática implementada:
        V_x(x, y) = v_0(1 + 0.35·e^(-r₁²/2500)) - turb·((y+20)/35)·e^(-r₂²/1600)
        V_y(x, y) = 0.18·v_0·sin(x/45) + turb·((x-30)/35)·e^(-r₂²/1600)
    """
    # Coordenadas espaciales (m), velocidad base v0 (m/s) e intensidad de vórtice
    x, y, v0, turb = sp.symbols("x y v0 turb", real=True)

    # Término de vórtice centrado en (30, -20) m que introduce rotacional localizado
    nucleo_vortice = sp.exp(-((x - 30) ** 2 + (y + 20) ** 2) / 1600)
    # Término de aceleración orográfica centrado en (-25, 15) m (efecto Venturi)
    aceleracion = sp.exp(-((x + 25) ** 2 + (y - 15) ** 2) / 2500)

    # Componentes escalares del campo vectorial V(x, y) = Vx î + Vy ĵ
    vx_expr = v0 * (1 + 0.35 * aceleracion) - turb * ((y + 20) / 35) * nucleo_vortice
    vy_expr = 0.18 * v0 * sp.sin(x / 45) + turb * ((x - 30) / 35) * nucleo_vortice

    # Vectorización a NumPy para evaluar mallas 2D en milisegundos
    fn_vx = sp.lambdify((x, y, v0, turb), vx_expr, "numpy")
    fn_vy = sp.lambdify((x, y, v0, turb), vy_expr, "numpy")

    return {
        "x": x,
        "y": y,
        "v0": v0,
        "turb": turb,
        "vx_expr": vx_expr,
        "vy_expr": vy_expr,
        "fn_vx": fn_vx,
        "fn_vy": fn_vy,
    }


def evaluar_campo_en_malla(
    v0: float,
    turbulencia: float,
    limite_m: float = 100.0,
    n_puntos: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evalúa el campo vectorial del viento y su rapidez sobre una malla 2D uniforme.

    Args:
        v0 (float): Velocidad base incidente del viento (m/s).
        turbulencia (float): Factor multiplicador del vórtice rotacional (adimensional).
        limite_m (float): Semilado del dominio cuadrado `[-limite_m, limite_m]` (m).
        n_puntos (int): Cantidad de nodos por eje de la malla cartesiana.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            Mallas `(X, Y, Vx, Vy, rapidez)` en metros y m/s.
    """
    campo = obtener_campo_viento_simbolico()
    ejes = np.linspace(-limite_m, limite_m, n_puntos)
    X, Y = np.meshgrid(ejes, ejes)
    Vx = np.asarray(campo["fn_vx"](X, Y, v0, turbulencia), dtype=float)
    Vy = np.asarray(campo["fn_vy"](X, Y, v0, turbulencia), dtype=float)
    # Rapidez escalar ||V|| = sqrt(Vx² + Vy²)
    rapidez = np.hypot(Vx, Vy)
    return X, Y, Vx, Vy, rapidez


def calcular_potencia_eolica_kw(
    velocidad_viento: float,
    altura_buje_m: float,
    radio_aspas_m: float,
) -> Tuple[float, float]:
    """Calcula la potencia eléctrica eólica considerando perfil de altura y límite de Betz.

    Args:
        velocidad_viento (float): Rapidez local del viento ||V|| a 10 m de referencia (m/s).
        altura_buje_m (float): Altura del eje del rotor sobre el terreno (m).
        radio_aspas_m (float): Radio R de las aspas del aerogenerador (m).

    Returns:
        Tuple[float, float]:
            - `potencia_kw` (float): Potencia eólica instantánea generada (kW).
            - `v_altura` (float): Rapidez ajustada a la altura del buje (m/s).

    Ecuación matemática implementada:
        v(h) = ||V|| · (h / 10)^0.14
        P = 0.5 · ρ_aire · (π R²) · Cp · v(h)³ / 1000
    """
    # Corrección por altura mediante ley de potencia atmosférica (exponente 0.14)
    v_altura = velocidad_viento * ((max(altura_buje_m, 2.0) / 10.0) ** 0.14)
    area_barrido = np.pi * (radio_aspas_m ** 2)

    # Curva operativa: por debajo de 2.5 m/s no arranca (cut-in) y sobre 25 m/s se frena (cut-out)
    if v_altura < 2.5 or v_altura > 25.0:
        return 0.0, v_altura

    potencia_w = (
        0.5
        * CONSTANTES_FISICAS["DENSIDAD_AIRE_KG_M3"]
        * area_barrido
        * CONSTANTES_FISICAS["COEF_POTENCIA_EOLICO_CP"]
        * (v_altura ** 3)
    )
    return potencia_w / 1000.0, v_altura


def calcular_magnitud_cinetica_viento(rapidez_ms: float) -> Tuple[float, float, float]:
    """Calcula la energía cinética específica y la densidad de potencia cinética del viento.

    Args:
        rapidez_ms (float): Rapidez del viento ||V|| evaluada a la altura de interés (m/s).

    Returns:
        Tuple[float, float, float]:
            - `energia_cinetica_j_kg` (float): Energía cinética específica e_c = ½||V||² (J/kg).
            - `densidad_potencia_w_m2` (float): Densidad de potencia P_din/A = ½ρ||V||³ (W/m²).
            - `densidad_betz_w_m2` (float): Techo máximo extraíble bajo límite de Betz (16/27 · P_din/A) (W/m²).

    Ecuaciones matemáticas implementadas:
        e_c = 1/2 · ||V||²   [J/kg]
        P_din / A = 1/2 · ρ_aire · ||V||³   [W/m²]
        P_Betz / A = (16/27) · (P_din / A)  [W/m²]
    """
    rho = CONSTANTES_FISICAS["DENSIDAD_AIRE_KG_M3"]
    energia_cinetica_j_kg = 0.5 * (rapidez_ms ** 2)
    densidad_potencia_w_m2 = 0.5 * rho * (rapidez_ms ** 3)
    densidad_betz_w_m2 = CONSTANTES_FISICAS["LIMITE_BETZ"] * densidad_potencia_w_m2
    return energia_cinetica_j_kg, densidad_potencia_w_m2, densidad_betz_w_m2


# ==============================================================================
# --- 2. Visualización del Campo y Aerogenerador ---
# ==============================================================================
def _graficar_campo_viento(
    v0: float, turbulencia: float, pos_x: float, pos_y: float
) -> plt.Figure:
    """Genera el mapa de campo vectorial (flechas + líneas de corriente) en Matplotlib.

    Args:
        v0 (float): Velocidad base del viento (m/s).
        turbulencia (float): Intensidad de vórtice (adimensional).
        pos_x (float): Coordenada X seleccionada para el aerogenerador (m).
        pos_y (float): Coordenada Y seleccionada para el aerogenerador (m).

    Returns:
        plt.Figure: Figura Matplotlib con fondo transparente, mapa de contornos de
        rapidez `||V||`, líneas de flujo (`streamplot`), vectores (`quiver`) y marcador.
    """
    X, Y, Vx, Vy, rapidez = evaluar_campo_en_malla(v0, turbulencia, limite_m=100.0, n_puntos=21)

    fig, ax = plt.subplots(figsize=(6.2, 4.9), dpi=120)
    # Fondo blanco limpio para integrarse en el tema claro de alto contraste
    fig.patch.set_facecolor("#FFFFFF")
    fig.patch.set_alpha(1.0)
    ax.set_facecolor("#FFFFFF")

    contorno = ax.contourf(X, Y, rapidez, levels=16, cmap="GnBu_r", alpha=0.80)
    cbar = fig.colorbar(contorno, ax=ax, shrink=0.86, pad=0.03)
    cbar.set_label("Rapidez ||V|| (m/s)", color="#0F172A", fontsize=9)
    cbar.ax.tick_params(colors="#334155", labelsize=8)
    cbar.outline.set_edgecolor("#CBD5E1")

    # Líneas de corriente tangentes al campo vectorial V(x, y) y malla de flechas
    ax.streamplot(X, Y, Vx, Vy, color="#0F172A", density=1.05, linewidth=0.75, arrowsize=0.95)
    ax.quiver(X[::2, ::2], Y[::2, ::2], Vx[::2, ::2], Vy[::2, ::2], color="#0284C7", alpha=0.90)

    # Marcador de la ubicación actual del aerogenerador sobre el terreno
    ax.scatter(
        [pos_x], [pos_y], color="#F59E0B", s=110, zorder=5,
        edgecolors="#0F172A", linewidth=1.8, label="Aerogenerador",
    )
    ax.set_title("Campo Vectorial del Viento V(x, y)", color="#0F172A", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Coordenada X (m)", color="#334155", fontsize=9)
    ax.set_ylabel("Coordenada Y (m)", color="#334155", fontsize=9)
    ax.tick_params(colors="#334155", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")
    legend = ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8)
    for text in legend.get_texts():
        text.set_color("#0F172A")
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def _construir_svg_aerogenerador(
    altura_m: float,
    radio_m: float,
    vx_local: float,
    v_altura: float,
    potencia_kw: float,
    p_din_area: float,
) -> str:
    """Construye un componente HTML/SVG animado y paramétrico del aerogenerador.

    La velocidad de giro (`@keyframes spin`) es inversamente proporcional a `v_altura`,
    el radio del rotor y la altura de la torre escalan con los sliders, y las líneas de
    flujo horizontal junto con el HUD técnico reaccionan en tiempo real.

    Args:
        altura_m (float): Altura del buje sobre el terreno (m).
        radio_m (float): Radio de las aspas R (m).
        vx_local (float): Componente X del viento para sentido del flujo (m/s).
        v_altura (float): Rapidez del viento a la altura del buje (m/s).
        potencia_kw (float): Potencia eólica instantánea calculada (kW).
        p_din_area (float): Densidad de potencia cinética disponible (W/m²).

    Returns:
        str: Documento HTML autocontenido con estilos CSS y SVG responsivo.
    """
    # Escalado proporcional en coordenadas SVG (viewBox 460 × 410, suelo en y=362)
    altura_norm = float(np.clip((altura_m - 8.0) / 32.0, 0.0, 1.0))
    r_px = float(28.0 + ((radio_m - 1.0) / 5.0) * 58.0)
    cy_max = 362.0 - r_px - 22.0
    cy_min = max(78.0 + r_px, 148.0)
    cy = cy_max - altura_norm * max(18.0, cy_max - cy_min)
    cx = 278.0

    # Cinemática de rotación: periodo inversamente proporcional a ||V|| (detenido fuera de [2.5, 25])
    if 2.5 <= v_altura <= 25.0:
        spin_dur = float(np.clip(7.5 / max(v_altura, 1.0), 0.35, 3.2))
        spin_state = "running"
        estado_txt = "OPERANDO"
        estado_color = "#10B981"
    elif v_altura < 2.5:
        spin_dur = 6.0
        spin_state = "paused"
        estado_txt = "ESPERA (<2.5 m/s)"
        estado_color = "#F59E0B"
    else:
        spin_dur = 6.0
        spin_state = "paused"
        estado_txt = "FRENO CUT-OUT"
        estado_color = "#EF4444"

    # Flujo de viento dinámico (color, longitud y velocidad de desplazamiento de líneas)
    factor_vel = float(np.clip(v_altura / 14.0, 0.25, 1.0))
    flow_dur = float(np.clip(2.4 / max(v_altura, 1.2), 0.22, 2.0))
    color_flujo = "#38BDF8" if v_altura < 5.0 else ("#06B6D4" if v_altura < 9.5 else "#22D3EE")
    sentido_inv = vx_local < 0

    y_inicio_flujo = max(72.0, cy - 0.85 * r_px)
    y_fin_flujo = min(346.0, cy + 0.85 * r_px)
    alturas_flujo = np.linspace(y_inicio_flujo, y_fin_flujo, 5)
    largo_flujo = 70.0 + 75.0 * factor_vel
    x_f1 = 22.0
    x_f2 = x_f1 + largo_flujo

    lineas_viento_svg = []
    for y_f in alturas_flujo:
        punta_x = x_f1 if sentido_inv else x_f2
        punta_dx = 8.0 if sentido_inv else -8.0
        lineas_viento_svg.append(
            f'<line x1="{x_f1:.1f}" y1="{y_f:.1f}" x2="{x_f2:.1f}" y2="{y_f:.1f}" '
            f'stroke="{color_flujo}" stroke-width="{1.4 + 1.4*factor_vel:.2f}" '
            f'stroke-dasharray="10 7" class="wind-line" opacity="0.88" />'
            f'<polyline points="{punta_x + punta_dx:.1f},{y_f - 4:.1f} {punta_x:.1f},{y_f:.1f} {punta_x + punta_dx:.1f},{y_f + 4:.1f}" '
            f'fill="none" stroke="{color_flujo}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />'
        )

    # Forma aerodinámica de cada pala respecto al centro (cx, cy)
    pala_l = r_px * 0.94
    pala_path = (
        f"M {cx:.1f},{cy:.1f} "
        f"L {cx - 5.2:.1f},{cy - pala_l * 0.22:.1f} "
        f"L {cx - 1.6:.1f},{cy - pala_l:.1f} "
        f"L {cx + 2.4:.1f},{cy - pala_l * 0.20:.1f} Z"
    )
    anim_flow_dir = "reverse" if sentido_inv else "normal"

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{
        background: #FFFFFF;
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        color: #0F172A;
        overflow: hidden;
      }}
      .wrap {{
        width: 100%;
        height: 430px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        background: #FFFFFF;
      }}
      .title-bar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 4px 8px 6px 8px;
        font-family: sans-serif;
      }}
      .title-text {{
        font-size: 13.5px;
        font-weight: 700;
        color: #0F172A;
      }}
      .status-pill {{
        font-family: 'JetBrains Mono', ui-monospace, monospace;
        font-size: 10.5px;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 999px;
        color: {estado_color};
        background: #F8FAFC;
        border: 1px solid {estado_color};
      }}
      .hud-grid {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
        padding: 0 6px 6px 6px;
      }}
      .hud-cell {{
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 5px 8px;
      }}
      .hud-lbl {{
        font-size: 9.5px;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
      }}
      .hud-val {{
        font-size: 12.5px;
        font-weight: 700;
        color: #0284C7;
        margin-top: 1px;
      }}
      svg {{
        width: 100%;
        height: 345px;
        display: block;
      }}
      .rotor {{
        transform-box: view-box;
        transform-origin: {cx:.1f}px {cy:.1f}px;
        animation: spin {spin_dur:.3f}s linear infinite;
        animation-play-state: {spin_state};
      }}
      .wind-line {{
        animation: windflow {flow_dur:.3f}s linear infinite {anim_flow_dir};
      }}
      @keyframes spin {{
        from {{ transform: rotate(0deg); }}
        to {{ transform: rotate(360deg); }}
      }}
      @keyframes windflow {{
        from {{ stroke-dashoffset: 34; }}
        to {{ stroke-dashoffset: 0; }}
      }}
    </style>
    </head>
    <body>
      <div class="wrap">
        <div class="title-bar">
          <span class="title-text">Aerogenerador Reactivo (H = {altura_m:.0f} m · R = {radio_m:.2f} m)</span>
          <span class="status-pill">{estado_txt}</span>
        </div>
        <div class="hud-grid">
          <div class="hud-cell">
            <div class="hud-lbl">||V|| al buje</div>
            <div class="hud-val">{v_altura:.2f} m/s</div>
          </div>
          <div class="hud-cell">
            <div class="hud-lbl">Potencia</div>
            <div class="hud-val" style="color:#10B981;">{potencia_kw:.2f} kW</div>
          </div>
          <div class="hud-cell">
            <div class="hud-lbl">Densidad cin.</div>
            <div class="hud-val" style="color:#F59E0B;">{p_din_area:,.0f} W/m²</div>
          </div>
        </div>
        <svg viewBox="0 0 460 390" preserveAspectRatio="xMidYMid meet">
          <defs>
            <pattern id="cadgrid" width="24" height="24" patternUnits="userSpaceOnUse">
              <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#E2E8F0" stroke-width="0.8" />
            </pattern>
            <radialGradient id="sweptGlow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stop-color="#0284C7" stop-opacity="0.12" />
              <stop offset="100%" stop-color="#0284C7" stop-opacity="0.02" />
            </radialGradient>
          </defs>

          <rect x="4" y="4" width="452" height="382" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1" />
          <rect x="4" y="4" width="452" height="382" rx="10" fill="url(#cadgrid)" />

          <!-- Terreno -->
          <line x1="18" y1="362" x2="442" y2="362" stroke="#059669" stroke-width="3.5" stroke-linecap="round" />
          <text x="436" y="378" text-anchor="end" fill="#475569" font-size="10">COTA 0.0 m</text>

          <!-- Cota de altura de torre -->
          <line x1="398" y1="{cy:.1f}" x2="398" y2="362" stroke="#94A3B8" stroke-width="1" stroke-dasharray="3 3" />
          <line x1="392" y1="{cy:.1f}" x2="404" y2="{cy:.1f}" stroke="#64748B" stroke-width="1.2" />
          <line x1="392" y1="362" x2="404" y2="362" stroke="#64748B" stroke-width="1.2" />
          <text x="408" y="{(cy + 362) / 2:.1f}" fill="#475569" font-size="10">H={altura_m:.0f}m</text>

          <!-- Flujo laminar del viento incidente -->
          {''.join(lineas_viento_svg)}

          <!-- Círculo de área barrida A = π R² -->
          <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_px:.1f}" fill="url(#sweptGlow)" stroke="#64748B" stroke-width="1.4" stroke-dasharray="5 4" />
          <text x="{cx:.1f}" y="{cy + r_px + 14:.1f}" text-anchor="middle" fill="#475569" font-size="10">R = {radio_m:.2f} m</text>

          <!-- Torre troncocónica -->
          <polygon points="{cx - 9:.1f},362 {cx + 9:.1f},362 {cx + 4:.1f},{cy:.1f} {cx - 4:.1f},{cy:.1f}" fill="#64748B" stroke="#475569" stroke-width="1" />
          <rect x="{cx - 12:.1f}" y="357" width="24" height="6" rx="2" fill="#334155" />

          <!-- Rotor animado (3 aspas a 120°) -->
          <g class="rotor">
            <path d="{pala_path}" fill="#0284C7" stroke="#0F172A" stroke-width="0.9" />
            <path d="{pala_path}" fill="#0284C7" stroke="#0F172A" stroke-width="0.9" transform="rotate(120 {cx:.1f} {cy:.1f})" />
            <path d="{pala_path}" fill="#0284C7" stroke="#0F172A" stroke-width="0.9" transform="rotate(240 {cx:.1f} {cy:.1f})" />
          </g>

          <!-- Buje / Góndola -->
          <circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="#0F172A" stroke="#FFFFFF" stroke-width="2" />
          <circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.5" fill="#38BDF8" />
        </svg>
      </div>
    </body>
    </html>
    """


def _graficar_aerogenerador_interactivo(
    altura_m: float,
    radio_m: float,
    vx_local: float,
    vy_local: float,
    potencia_kw: float,
) -> go.Figure:
    """Dibuja un esquema 2D interactivo del aerogenerador reactivo al viento y dimensiones.

    Args:
        altura_m (float): Altura del buje respecto al suelo (m).
        radio_m (float): Radio del círculo de barrido de las aspas (m).
        vx_local (float): Componente X del viento en la ubicación elegida (m/s).
        vy_local (float): Componente Y del viento en la ubicación elegida (m/s).
        potencia_kw (float): Potencia instantánea calculada (kW).

    Returns:
        go.Figure: Gráfica Plotly escalada proporcionalmente con torre, rotor de
        3 aspas y 5 flechas horizontales de viento reactivas en longitud y color.
    """
    rapidez = float(np.hypot(vx_local, vy_local))
    # Fase de giro visual de las 3 aspas (120° entre sí) dependiente de ||V||
    fase = (rapidez * 0.25) % (2 * np.pi)
    angulos_aspas = [fase + k * 2 * np.pi / 3 for k in range(3)]

    # Proporción dinámica para que el rotor destaque claramente frente a la torre
    medio_ancho = max(radio_m * 2.8, altura_m * 0.42)
    y_superior = altura_m + radio_m + max(2.8, radio_m * 0.85)

    fig = go.Figure()

    # Suelo
    fig.add_trace(
        go.Scatter(
            x=[-medio_ancho, medio_ancho], y=[0, 0], mode="lines",
            line=dict(color="#0D9488", width=5), name="Terreno",
        )
    )

    # Torre del aerogenerador
    fig.add_trace(
        go.Scatter(
            x=[0, 0], y=[0, altura_m], mode="lines",
            line=dict(color="#475569", width=9), name="Torre",
        )
    )

    # Círculo de barrido del rotor A = π·R²
    theta = np.linspace(0, 2 * np.pi, 80)
    fig.add_trace(
        go.Scatter(
            x=radio_m * np.cos(theta),
            y=altura_m + radio_m * np.sin(theta),
            mode="lines",
            line=dict(color="#64748B", width=1.8, dash="dot"),
            name="Área barrida",
        )
    )

    # Tres aspas radiales del rotor
    for idx, ang in enumerate(angulos_aspas):
        x_punta = radio_m * np.cos(ang)
        y_punta = altura_m + radio_m * np.sin(ang)
        fig.add_trace(
            go.Scatter(
                x=[0, x_punta],
                y=[altura_m, y_punta],
                mode="lines",
                line=dict(color="#0EA5E9", width=5.5),
                name="Aspas" if idx == 0 else None,
                showlegend=(idx == 0),
            )
        )

    # Buje central
    fig.add_trace(
        go.Scatter(
            x=[0], y=[altura_m], mode="markers",
            marker=dict(size=13, color="#0F172A"), name="Buje",
        )
    )

    # Cinco flechas horizontales incidiendo sobre el rotor (longitud y color reactivos a ||V||)
    factor_vel = float(np.clip(rapidez / 14.0, 0.28, 1.0))
    if rapidez < 4.5:
        color_viento = "#38BDF8"
    elif rapidez < 8.5:
        color_viento = "#0EA5E9"
    elif rapidez < 12.0:
        color_viento = "#0284C7"
    else:
        color_viento = "#0D9488"

    sentido = 1.0 if vx_local >= 0 else -1.0
    long_flecha = medio_ancho * (0.28 + 0.42 * factor_vel)
    x_origen = -sentido * medio_ancho * 0.92
    x_destino = x_origen + sentido * long_flecha
    alturas_flechas = np.linspace(
        max(1.2, altura_m - 0.85 * radio_m),
        altura_m + 0.85 * radio_m,
        5,
    )
    for y_f in alturas_flechas:
        fig.add_annotation(
            x=x_destino,
            y=float(y_f),
            ax=x_origen,
            ay=float(y_f),
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.25,
            arrowwidth=1.6 + 1.4 * factor_vel,
            arrowcolor=color_viento,
        )

    aplicar_estilo_plotly(fig, f"Aerogenerador Reactivo ({potencia_kw:.2f} kW)", altura=470, es_3d=False)
    fig.update_layout(
        title_y=0.96,
        title_yanchor="top",
        margin=dict(t=60, b=115, l=50, r=20),
        xaxis=dict(
            title=dict(text="Ancho (m)", standoff=10),
            range=[-medio_ancho, medio_ancho],
            zeroline=False,
        ),
        yaxis=dict(title="Altura (m)", range=[-1.2, y_superior], scaleanchor="x", scaleratio=1),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
            tracegroupgap=8,
        ),
    )
    return fig


# ==============================================================================
# --- 3. Controles e Interfaz en Tiempo Real ---
# ==============================================================================
def render() -> None:
    """Renderiza el Módulo 2A (Campo Vectorial Eólico) dentro de su pestaña.

    Lee y actualiza en vivo la posición `(pos_x, pos_y)` y parámetros físicos en
    `st.session_state` para que tanto `eolico_operadores.py` como `energia.py`
    reaccionen de forma instantánea.

    Args:
        Ninguno.

    Returns:
        None.
    """
    mostrar_ficha_tecnica(
        "MÓDULO 2A · CAMPO VECTORIAL DEL VIENTO",
        "Modela el viento bidimensional V(x, y) = (Vx, Vy) y evalúa la rapidez ||V||, energía cinética específica "
        "y potencia cúbica extraíble en el punto de instalación. Interpreta la gráfica izquierda como líneas de flujo "
        "y el diagrama derecho como el rotor animado en tiempo real.",
        color_acento="#06B6D4",
    )
    col_ctrl, col_viz = st.columns([3, 7], gap="large")

    # --- Panel izquierdo: Controles del campo y turbina ---
    with col_ctrl:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Parámetros del Viento y Turbina</div>', unsafe_allow_html=True)
            v0 = st.slider(
                "Velocidad base v₀ (m/s)",
                2.0,
                16.0,
                step=0.5,
                key="eolico_v0",
                on_change=marcar_perfil_personalizado,
            )
            turbulencia = st.slider("Intensidad de vórtice", 0.0, 4.0, step=0.2, key="eolico_turbulencia")
            altura_m = st.slider("Altura del buje (m)", 8.0, 40.0, step=1.0, key="eolico_altura_m")
            radio_m = st.slider("Radio de aspas R (m)", 1.0, 6.0, step=0.25, key="eolico_radio_aspas_m")
            pos_x = st.slider("Posición X (m)", -90.0, 90.0, step=5.0, key="eolico_pos_x")
            pos_y = st.slider("Posición Y (m)", -90.0, 90.0, step=5.0, key="eolico_pos_y")

    # --- Evaluación del campo en la coordenada (pos_x, pos_y) ---
    campo = obtener_campo_viento_simbolico()
    vx_loc = float(campo["fn_vx"](pos_x, pos_y, v0, turbulencia))
    vy_loc = float(campo["fn_vy"](pos_x, pos_y, v0, turbulencia))
    v_loc = float(np.hypot(vx_loc, vy_loc))

    potencia_kw, v_altura = calcular_potencia_eolica_kw(v_loc, altura_m, radio_m)
    e_cinetica, p_din_area, p_betz_area = calcular_magnitud_cinetica_viento(v_altura)
    # Publicamos la potencia eólica hacia energia.py e impacto.py
    st.session_state["eolico_potencia_actual_kw"] = potencia_kw

    # --- Panel derecho: Métricas y visualizaciones ---
    with col_viz:
        m1, m2, m3 = st.columns(3)
        m1.metric("Vector local V(x, y)", f"({vx_loc:.2f}, {vy_loc:.2f}) m/s")
        m2.metric("Rapidez al buje", f"{v_altura:.2f} m/s", f"Base: {v_loc:.2f} m/s")
        m3.metric("Potencia eólica", f"{potencia_kw:.2f} kW", f"Cp = {CONSTANTES_FISICAS['COEF_POTENCIA_EOLICO_CP']:.2f}")

        k_col1, k_col2 = st.columns(2)
        k_col1.metric(
            "Energía cinética específica (½||V||²)",
            f"{e_cinetica:.1f} J/kg",
            f"Rapidez al buje: {v_altura:.2f} m/s",
        )
        k_col2.metric(
            "Densidad de potencia cinética (½ρ||V||³)",
            f"{p_din_area:,.1f} W/m²",
            f"Límite de Betz (16/27): {p_betz_area:,.1f} W/m²",
        )

        # Comparación explícita de ley cúbica frente a un sitio de viento moderado (3.8 m/s, CDMX)
        v_ref_moderada = 3.8
        factor_cubico = (v_altura / v_ref_moderada) ** 3 if v_ref_moderada > 0 else 0.0
        sitio_actual = str(st.session_state.get("sitio_seleccionado", "Sitio actual"))
        st.caption(
            f"Escalamiento cúbico en **{sitio_actual}**: con ||V|| = {v_altura:.2f} m/s al buje, "
            f"la densidad de potencia cinética equivale a **{factor_cubico:.1f}×** la de una ciudad "
            f"de viento moderado (3.8 m/s), reflejando la relación cúbica P ∝ ||V||³ bajo el límite de Betz."
        )

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            with st.container(border=True):
                fig_campo = _graficar_campo_viento(v0, turbulencia, pos_x, pos_y)
                st.pyplot(fig_campo, width="stretch")
                # Liberamos la figura de memoria tras renderizar para evitar fugas en reruns
                plt.close(fig_campo)
        with col_g2:
            with st.container(border=True):
                html_turb = _construir_svg_aerogenerador(
                    altura_m, radio_m, vx_loc, v_altura, potencia_kw, p_din_area
                )
                st.iframe(html_turb, height=440)

    # --- 4. Documentación Matemática Colapsable para Defensa ---
    with st.expander("Modelo matemático y ecuaciones", expanded=False):
        mostrar_tarjeta_matematica(
            "Campo Vectorial, Energía Cinética y Límite de Betz",
            r"""El viento sobre el terreno se representa como un campo vectorial bidimensional $\vec{V}(x, y) = V_x(x, y)\,\hat{i} + V_y(x, y)\,\hat{j}$. A partir de su magnitud $\|\vec{V}\|$, la energía cinética específica y la densidad de potencia cinética crecen cuadrática y cúbicamente:

$$e_c = \frac{1}{2}\|\vec{V}\|^2\;\;[\text{J/kg}] \qquad \frac{P_{\text{din}}}{A} = \frac{1}{2}\,\rho\,\|\vec{V}\|^3\;\;[\text{W/m}^2]$$

Bajo el **límite teórico de Betz** ($C_{p,\max} = \frac{16}{27} \approx 0.593$), la potencia eléctrica extraíble por la turbina es:

$$P_{\text{eólica}} = \frac{1}{2}\,\rho\,\pi\,R^2\,C_p\,\|\vec{V}\|^3$$""",
        )

    # TODO (Integrante 3): Añadir perfil vertical de viento v(z) y rosa de los vientos histórica.
