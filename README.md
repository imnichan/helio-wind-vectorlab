<div align="center">
  <img src="docs/logo.png" alt="Logo Helio-Wind VectorLab" width="180" />

  <h1>Helio-Wind VectorLab</h1>

  <p>
    <strong>Simulador Web Interactivo de Cálculo Vectorial aplicado a Sistemas de Generación Distribuidos</strong>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B%20(3.13)-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Streamlit-%3E%3D1.40.0-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
    <img src="https://img.shields.io/badge/SymPy-%3E%3D1.13.0-3B5526?style=flat-square&logo=sympy&logoColor=white" alt="SymPy" />
    <img src="https://img.shields.io/badge/NumPy-%3E%3D2.0.0-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy" />
    <img src="https://img.shields.io/badge/SciPy-%3E%3D1.14.0-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy" />
    <img src="https://img.shields.io/badge/Plotly-%3E%3D5.24.0-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
    <img src="https://img.shields.io/badge/Matplotlib-%3E%3D3.9.0-11557C?style=flat-square" alt="Matplotlib" />
  </p>

  <p>
    <a href="https://PENDIENTE-URL-ORACLE">Demo en vivo</a> ·
    <a href="docs/manual_usuario.md">Manual de Usuario</a> ·
    <a href="#arquitectura-del-proyecto">Arquitectura</a> ·
    <a href="#instalación-y-ejecución-local">Instalación</a>
  </p>
</div>

---

## Descripción General

**Helio-Wind VectorLab** es un laboratorio computacional interactivo desarrollado en **Python + Streamlit** por el equipo **Nabla Chiapas** para modelar, analizar y visualizar sistemas híbridos de generación distribuida (**solar fotovoltaica y eólica**) mediante métodos simbólicos y numéricos de **Cálculo Vectorial**.

El simulador parte de condiciones geográficas y climáticas reales de **Chiapas y México** (arrancando por defecto en **Tuxtla Gutiérrez, Chiapas** y contrastando corredores de alto recurso como **Arriaga, Chiapas** y **La Ventosa, Oaxaca**), conectando todos los módulos en tiempo real mediante `st.session_state` sin recargar la página.

### Características Clave

- **Consola Técnica Oscura y Responsiva:** Tema oscuro CAD/telemetría configurado en [`.streamlit/config.toml`](.streamlit/config.toml) (`#0B1120`, `#111827`, acento `#06B6D4`) y hojas de estilo personalizadas en [`assets/styles.css`](assets/styles.css) con cuadrícula blueprint, tipografía `JetBrains Mono` en métricas y adaptación para computadora y teléfono móvil (`@media (max-width: 768px)`).
- **Perfiles Regionales de México y Mapa Interactivo:** Diccionario `PERFILES_MEXICO` en [`modules/utils.py`](modules/utils.py) con 8 ubicaciones representativas (**Tuxtla Gutiérrez** y **Arriaga** en Chiapas, **La Ventosa**, **Hermosillo**, **Monterrey**, **Ciudad de México**, **Guadalajara** y **Mérida**) más edición `Personalizado` y visualización geográfica con `plotly.graph_objects.Scattergeo`.
- **Optimización Solar por Vector Gradiente (`SymPy` + `Plotly`):** Cálculo simbólico y numérico de $\nabla P(\beta, \gamma)$, escena 3D interactiva del panel solar ($\hat{n}$ vs. $\hat{s}$), superficie $P(\beta, \gamma)$ y ajuste automático al punto óptimo ($\nabla P = 0$).
- **Aerogenerador SVG Paramétrico Animado (`HTML5/SVG + CSS`):** Renderizado mediante `st.iframe` en [`modules/eolico_campo.py`](modules/eolico_campo.py), con velocidad angular (`@keyframes spin`) inversamente proporcional a la rapidez del viento, escalado dinámico de altura y radio $R$, 5 líneas de flujo animadas y HUD técnico integrado.
- **Energía Cinética y Límite de Betz:** Evaluación en tiempo real de la energía cinética específica ($e_c = \frac{1}{2}\|\vec{V}\|^2$), densidad de potencia cinética ($P_{\text{din}}/A = \frac{1}{2}\rho\|\vec{V}\|^3$), techo teórico de Betz ($\frac{16}{27}$) y escalamiento cúbico comparativo.
- **Operadores Vectoriales y Zonas Aptas:** Derivación simbólica de divergencia ($\nabla \cdot \vec{V}$) y rotacional vertical ($(\nabla \times \vec{V})_z$), mapas de calor y clasificación espacial (*Apta*, *Precaución*, *No apta*).
- **Integración Energética (`SciPy`) e Impacto:** Cuadratura doble adaptativa (`dblquad`) para irradiancia superficial, integral de línea (`quad`) para pérdidas en cableado recto o curvo, y balance económico/ambiental (ahorro en MXN, $\text{CO}_2$ evitado y proyección anual).

---

## Fundamento Matemático por Módulo

| Módulo | Conceptos de Cálculo Vectorial | Ecuaciones Principales | Funciones y Librerías Reales |
| :--- | :--- | :--- | :--- |
| **[`modules/solar.py`](modules/solar.py)** | Vectores unitarios en $\mathbb{R}^3$, producto escalar, derivadas parciales y vector gradiente | $P(\beta,\gamma)=P_{\text{pico}}\max(0,\hat{n}\cdot\hat{s})$<br>$\nabla P=\left(\frac{\partial P}{\partial\beta},\frac{\partial P}{\partial\gamma}\right)$ | `_construir_modelo_simbolico_solar()`, `calcular_potencia_y_gradiente()`, `_crear_figura_panel_3d()`, `_crear_figura_superficie_potencia()` (`SymPy`, `NumPy`, `Plotly Mesh3d/Surface`) |
| **[`modules/eolico_campo.py`](modules/eolico_campo.py)** | Campo vectorial 2D, norma euclidiana, líneas de corriente, energía cinética y potencia cúbica | $\vec{V}(x,y)=(V_x,V_y)$<br>$e_c=\frac{1}{2}\|\vec{V}\|^2,\;\frac{P_{\text{din}}}{A}=\frac{1}{2}\rho\|\vec{V}\|^3$<br>$P=\frac{1}{2}\rho\pi R^2 C_p v^3$ | `obtener_campo_viento_simbolico()`, `evaluar_campo_en_malla()`, `calcular_potencia_eolica_kw()`, `calcular_magnitud_cinetica_viento()`, `_graficar_campo_viento()`, `_construir_svg_aerogenerador()` (`SymPy`, `Matplotlib`, `SVG/CSS` en `st.iframe`) |
| **[`modules/eolico_operadores.py`](modules/eolico_operadores.py)** | Divergencia, rotacional en $\mathbb{R}^2$ (componente $\hat{k}$) y optimización restringida | $\nabla\cdot\vec{V}=\frac{\partial V_x}{\partial x}+\frac{\partial V_y}{\partial y}$<br>$(\nabla\times\vec{V})_z=\frac{\partial V_y}{\partial x}-\frac{\partial V_x}{\partial y}$ | `_construir_operadores_simbolicos()`, `evaluar_operadores_y_aptitud()`, `_evaluar_punto()`, `_heatmap_operador()` (`SymPy`, `NumPy`, `Plotly Heatmap`) |
| **[`modules/energia.py`](modules/energia.py)** | Integral doble sobre región rectangular $R$ e integral de línea sobre curva paramétrica $C$ | $E_{\text{solar}}=\eta\,\text{HSP}\iint_R I(x,y)\,dA$<br>$E_{\text{pérd}}=\int_C \vec{F}_{\text{pérd}}\cdot d\vec{r}$ | `calcular_integral_doble_irradiancia()`, `calcular_integral_linea_perdidas()`, `_graficar_irradiancia_superficie()`, `_graficar_trayectoria_perdidas()` (`SciPy dblquad/quad`, `SymPy`, `Plotly Surface/Scatter`) |
| **[`modules/impacto.py`](modules/impacto.py)** | Balance energético neto, conversión lineal económica y ambiental | $E_{\text{neta}}=\max(0,E_{\text{solar}}+E_{\text{eólica}}-E_{\text{pérd}})$<br>$M_{\text{CO}_2}=E_{\text{neta}}\cdot f_{\text{red}}$ | `calcular_indicadores_impacto()`, `_graficar_comparativa_mensual()`, `_graficar_proyeccion_anual()` (`NumPy`, `Plotly Bar/Scatter`) |

---

## Galería de Vista Previa

| Escritorio — Módulo Solar y Gradiente | Escritorio — Campo Eólico y Turbina SVG |
| :---: | :---: |
| ![Módulo Solar en Escritorio](docs/screenshots/01_solar_escritorio.png) | ![Módulo Eólico Campo](docs/screenshots/02_eolico_campo.png) |
| **Escritorio — Divergencia, Rotacional y Zonas Aptas** | **Escritorio — Integrales Doble y de Línea** |
| ![Módulo Eólico Operadores](docs/screenshots/03_eolico_operadores.png) | ![Módulo Energía](docs/screenshots/04_energia.png) |
| **Escritorio — Balance e Impacto Ambiental** | **Vista Responsiva — Teléfono Móvil** |
| ![Módulo Impacto](docs/screenshots/05_impacto.png) | ![Vista Móvil Responsiva](docs/screenshots/06_vista_movil.png) |

---

## Arquitectura del Proyecto

```text
helio-wind-vectorlab/
├── .streamlit/
│   └── config.toml                # Tema oscuro de ingeniería (#0B1120 / #111827 / #06B6D4)
├── .gitignore                     # Exclusión de .venv, __pycache__, .env y secretos
├── README.md                      # Documentación técnica del repositorio
├── requirements.txt               # Dependencias exactas de Python
├── app.py                         # Punto de entrada, barra lateral regional, mapa Scattergeo y pestañas
├── assets/
│   └── styles.css                 # Cuadrícula CAD, tarjetas de telemetría, JetBrains Mono y media queries
├── docs/
│   ├── logo.png                   # Logotipo oficial de Helio-Wind VectorLab
│   ├── team_logo.png              # Logotipo oficial del equipo Nabla Chiapas
│   ├── manual_usuario.md          # Manual de usuario del simulador
│   └── screenshots/               # Capturas de pantalla para escritorio y móvil
└── modules/
    ├── __init__.py                # Exportación de submódulos del paquete
    ├── utils.py                   # Constantes, PERFILES_MEXICO, validación, session_state y estilo Plotly
    ├── solar.py                   # Módulo 1: Panel 3D, superficie P(β, γ) y vector gradiente ∇P
    ├── eolico_campo.py            # Módulo 2A: Campo de viento (Matplotlib), energía cinética y turbina SVG
    ├── eolico_operadores.py       # Módulo 2B: Divergencia, rotacional y clasificación de zonas aptas
    ├── energia.py                 # Módulo 3: Integral doble de irradiancia e integral de línea de pérdidas
    └── impacto.py                 # Módulo 4: Ahorro económico (MXN), CO₂ evitado y comparativa anual
```

---

## Instalación y Ejecución Local

### Requisitos previos (Debian / Ubuntu Linux)

```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip
```

### Configuración del entorno y arranque

1. **Clonar o ingresar a la carpeta del proyecto:**

```bash
cd helio-wind-vectorlab
```

2. **Crear y activar el entorno virtual `.venv`:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. **Instalar las dependencias desde `requirements.txt`:**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **Ejecutar la aplicación web en Streamlit:**

```bash
streamlit run app.py
```

La consola quedará disponible localmente en `http://localhost:8501`.

### Verificación de sintaxis y pruebas automatizadas

Para validar la compilación de todos los módulos y ejecutar la prueba integral de renderizado y reactividad (`streamlit.testing.v1.AppTest`):

```bash
.venv/bin/python -m py_compile app.py modules/__init__.py modules/utils.py modules/solar.py modules/eolico_campo.py modules/eolico_operadores.py modules/energia.py modules/impacto.py
.venv/bin/python -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app.py', default_timeout=30).run(); assert not at.exception and not at.error; print('OK:', len(at.tabs), 'pestañas sin errores')"
```

---

## Equipo Desarrollador — Nabla Chiapas

<div align="center">
  <img src="docs/team_logo.png" alt="Logo Equipo Nabla Chiapas" width="140" />
</div>

- **Contexto académico:** Examen Extraordinario — Cálculo Vectorial | Desarrollo de Software (4.º Cuatrimestre)
- **Carrera:** Ingeniería en Tecnologías de la Información e Innovación Digital
- **Docente:** Dr. Alonso Guadalupe Hernández Mendoza
- **Enfoque regional:** Chiapas, México (*Tuxtla Gutiérrez* y *Arriaga* integrados con perfiles de referencia nacional)

| Rol | Integrante | Archivos asignados | Responsabilidad técnica y matemática |
| :--- | :--- | :--- | :--- |
| **1. Arquitectura, UI/UX y Perfiles Regionales** | `[Nombre Integrante 1]` | `app.py`, `assets/styles.css`, `modules/utils.py` | Integración general, tema oscuro CAD, mapa `Scattergeo`, perfiles `PERFILES_MEXICO` y gestión de `st.session_state`. |
| **2. Módulo Solar y Gradiente** | `[Nombre Integrante 2]` | `modules/solar.py` | Modelo $P(\beta, \gamma)$ por producto escalar, cálculo simbólico del gradiente $\nabla P$ en SymPy, panel 3D y orientación óptima. |
| **3. Campo Vectorial Eólico y Turbina SVG** | `[Nombre Integrante 3]` | `modules/eolico_campo.py` | Campo vectorial $\vec{V}(x,y)$ en Matplotlib, aerogenerador SVG animado paramétrico, energía cinética específica y límite de Betz. |
| **4. Operadores Vectoriales Eólicos** | `[Nombre Integrante 4]` | `modules/eolico_operadores.py` | Cálculo simbólico/numérico de divergencia ($\nabla \cdot \vec{V}$) y rotacional ($(\nabla \times \vec{V})_z$) más clasificación de zonas aptas. |
| **5. Integración Energética y Pérdidas** | `[Nombre Integrante 5]` | `modules/energia.py` | Integral doble de irradiancia ($\iint_R I\,dA$) e integral de línea de pérdidas ($\int_C \vec{F}\cdot d\vec{r}$) en SciPy (`kWh/día`, `kWh/mes`). |
| **6. Impacto Económico, Ambiental y Docs** | `[Nombre Integrante 6]` | `modules/impacto.py`, `docs/manual_usuario.md` | Balance generación vs. consumo, ahorro en MXN, mitigación de $\text{CO}_2$, proyección estacional y manual de usuario. |
