"""
Paquete `modules` del Simulador Web Interactivo de Cálculo Vectorial.

Agrupa los submódulos matemáticos, físicos y de visualización:
- `utils`: Constantes compartidas, validaciones y supuestos del modelo.
- `solar`: Módulo 1 — Gradiente, gráfica 3D y panel solar interactivo.
- `eolico_campo`: Módulo 2A — Aerogenerador y campo vectorial del viento.
- `eolico_operadores`: Módulo 2B — Divergencia, rotacional y zonas aptas.
- `energia`: Módulo 3 — Integral doble de irradiancia e integral de línea de pérdidas.
- `impacto`: Módulo 4 — Ahorro económico, CO₂ evitado y comparativa energética.
"""

from . import utils, solar, eolico_campo, eolico_operadores, energia, impacto

__all__ = [
    "utils",
    "solar",
    "eolico_campo",
    "eolico_operadores",
    "energia",
    "impacto",
]
