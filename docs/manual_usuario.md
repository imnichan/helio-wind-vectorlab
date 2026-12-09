# Manual de Usuario — Simulador Web Interactivo de Cálculo Vectorial

*(Borrador base — diseñado para mantenerse en un máximo de 3 páginas al exportarse a PDF)*

---

## 1. Propósito de la aplicación

Este simulador web interactivo permite analizar el comportamiento de un **sistema de generación distribuida híbrido (solar fotovoltaico y eólico)** mediante herramientas formales de **Cálculo Vectorial**:

- **Gradiente ($\nabla P$):** Optimización de la orientación e inclinación de un panel solar.
- **Campos vectoriales ($\vec{V}$), divergencia ($\nabla \cdot \vec{V}$) y rotacional ($\nabla \times \vec{V}$):** Evaluación del flujo de viento y detección de zonas aptas para aerogeneradores.
- **Integrales dobles ($\iint_R I \, dA$) e integrales de línea ($\int_C \vec{F} \cdot d\vec{r}$):** Cuantificación de la energía captada sobre una superficie y de las pérdidas en trayectorias de transmisión.
- **Análisis de impacto:** Traducción energética a ahorro económico ($\$$) y mitigación de emisiones ($\text{kg CO}_2$).

---

## 2. Requisitos de acceso e inicio rápido

1. Abra la aplicación en su navegador web (computadora de escritorio o teléfono móvil) ingresando a la versión en producción ([https://helio-wind.duckdns.org](https://helio-wind.duckdns.org)) o, en ejecución local, a la dirección indicada por Streamlit (habitualmente `http://localhost:8501`).
2. En el **panel lateral izquierdo** (accesible mediante el botón `>` en la esquina superior izquierda en dispositivos móviles) configure los **parámetros globales** del escenario:
   - Ubicación / latitud aproximada del sitio.
   - Consumo eléctrico mensual del usuario ($\text{kWh/mes}$).
   - Tarifa eléctrica de referencia y costo por kWh.
3. Navegue entre los cinco apartados superiores (**Solar**, **Eólico: Campo**, **Eólico: Operadores**, **Energía** e **Impacto**) mediante las pestañas interactivas. Todos los cálculos y gráficas se actualizan en tiempo real al mover los controles.

---

## 3. Guía por módulo

### 3.1 Módulo Solar (`solar`)
- **Controles:** Deslizadores de **inclinación ($\beta$)** respecto a la horizontal ($0^\circ\text{–}90^\circ$) y **orientación/azimut ($\gamma$)** respecto al sur ($-180^\circ\text{–}180^\circ$).
- **Visualizaciones:**
  - Representación 3D interactiva del panel fotovoltaico y del vector normal $\hat{n}$ frente al vector de incidencia solar $\hat{s}$.
  - Superficie 3D de potencia $P(\beta, \gamma)$ con el punto de operación actual resaltado.
- **Cálculo vectorial:** Muestra el vector gradiente $\nabla P(\beta, \gamma) = \left(\frac{\partial P}{\partial \beta}, \frac{\partial P}{\partial \gamma}\right)$, indicando la dirección de máximo crecimiento de potencia.
- **Botón "Aplicar orientación óptima":** Calcula el punto donde $\nabla P \approx \vec{0}$ y ajusta automáticamente los ángulos óptimos del panel.

### 3.2 Módulo Eólico — Campo Vectorial (`eolico_campo`)
- **Controles:** Velocidad base del viento ($v_0$), intensidad de ráfaga/turbulencia y altura del buje del aerogenerador.
- **Visualizaciones:**
  - Gráfica interactiva del aerogenerador cuyo tamaño/rotación y potencia estimada responden a la velocidad del viento en la zona seleccionada.
  - Mapa del **campo vectorial del viento** $\vec{V}(x, y) = \big(V_x(x,y), V_y(x,y)\big)$ con flechas y líneas de corriente.

### 3.3 Módulo Eólico — Operadores Vectoriales (`eolico_operadores`)
- **Operadores calculados:**
  - **Divergencia ($\nabla \cdot \vec{V}$):** Indica expansión o compresión local del flujo de aire (zonas de aceleración/frenado).
  - **Rotacional ($\|\nabla \times \vec{V}\|$):** Mide la vorticidad o turbulencia rotacional del viento.
- **Zonas aptas:** El mapa clasifica la región en zonas **Aptas**, **De precaución** y **No aptas** según umbrales de velocidad útil y bajo rotacional.

### 3.4 Módulo Energía (`energia`)
- **Integral doble de irradiancia:** Calcula la energía solar incidente sobre el arreglo fotovoltaico de dimensiones $L \times W$ mediante $\iint_R I(x,y)\,dx\,dy$.
- **Integral de línea de pérdidas:** Evalúa las pérdidas acumuladas a lo largo de la trayectoria del cableado $C$ mediante $\int_C \vec{F}_{\text{pérd}}(x,y) \cdot d\vec{r}$.
- **Resultados:** Se reportan en **kWh/día** y **kWh/mes**, alimentando al módulo de impacto.

### 3.5 Módulo Impacto (`impacto`)
- **Indicadores clave (KPIs):** Energía neta generada, ahorro económico mensual/anual y emisiones evitadas en $\text{kg CO}_2$.
- **Gráfica comparativa:** Contrasta la **energía generada** (solar + eólica neta) frente a la **energía consumida** por la vivienda o instalación, permitiendo evaluar el porcentaje de cobertura.

---

## 4. Recomendaciones de uso y limitaciones del modelo

- Los valores mostrados corresponden a un **modelo matemático idealizado con fines didácticos**; no sustituyen un estudio geotécnico ni una ingeniería de detalle certificada.
- En pantallas móviles se recomienda girar el dispositivo o utilizar el gesto táctil sobre las gráficas Plotly para rotar las superficies 3D o hacer zoom.
