markdown

# moe-harness-shared

**Orquestador de Mixture of Experts con arquitectura Shared Expert + Specialized Heads, que elimina el olvido catastrófico al lanzar nuevos productos.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)

---

## 🚀 ¿Qué resuelve?

El harness clásico (`moe-harness` en C:\38) creaba un experto independiente por cada producto. Esto funcionaba, pero al actualizar un experto para un nuevo dominio, sufría olvido catastrófico.

Este repositorio **integra la arquitectura Shared Expert + Specialized Heads** validada en `shared-experts-moe-scale`. Ahora:

- Un **shared expert** (tronco común) se entrena con todos los productos históricos.
- Cada nuevo producto **solo añade una cabeza especializada** (capa lineal).
- Al actualizar un producto (cambio de dominio), **se congela el shared** y solo se entrena su cabeza.
- **Resultado**: sin olvido, mejora en ambos dominios, escalabilidad lineal.

## 📊 Beneficios clave

- **Sin olvido**: la adaptación mejora el rendimiento en datos antiguos y nuevos.
- **Escalable**: añadir 1000 productos cuesta ~22 MB de RAM adicional (solo cabezas).
- **Eficiente**: entrenamiento de 1000 cabezas en ~80 segundos (ver `shared-experts-moe-scale`).

## 🛠️ Instalación y uso

````bash
git clone https://github.com/maga-484/moe-harness-shared.git
cd moe-harness-shared
pip install -r requirements.txt
python entrenar_selector.py          # entrena el selector con datos históricos
python -c "from harness.orquestador_shared import SharedMoEHarness; h = SharedMoEHarness(); catalogo = [{'id':'TEST01','variation':0.08,'loss_exp':0.072,'loss_den':0.105}]; h.pipeline_completo(catalogo)"
📁 Estructura
text
moe-harness-shared/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── entrenar_selector.py
├── harness/
│   ├── __init__.py
│   ├── shared_model.py          # SharedExpertMoE
│   ├── selector.py              # ProductSelector
│   ├── lanzador_shared.py       # SharedSiloLanzador
│   └── orquestador_shared.py    # SharedMoEHarness
├── models_shared/               # modelos guardados (selector y shared)
└── tests/
📄 Licencia
MIT

🙋‍♀️ Autora
Magali Ofelia Gafe – GitHub https://github.com/maga-484/

Parte del ecosistema Identity Experts MoE.

text

### `LICENSE` (mismo contenido que en C:\42, con el año 2026)

### `.gitignore` (igual que en C:\42)

### `requirements.txt`
torch>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
joblib>=1.3.0
pandas>=2.0.0

text

### `entrenar_selector.py` (si no existe, créalo)

```python
import pandas as pd
import os
from harness.selector import ProductSelector

os.makedirs("models_shared", exist_ok=True)

datos = pd.DataFrame({
    'variation': [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
    'loss_exp': [0.0708, 0.0758, 0.0717, 0.0736, 0.0757, 0.0678, 0.0689, 0.0712, 0.0687, 0.0780],
    'loss_den': [0.1023, 0.1029, 0.1021, 0.0995, 0.1052, 0.0984, 0.0998, 0.1015, 0.1009, 0.1050],
})
datos['ventaja'] = datos['loss_den'] - datos['loss_exp']
datos['exito'] = ((datos['loss_exp'] < 0.1) & (datos['ventaja'] > 0)).astype(int)

selector = ProductSelector(model_path="models_shared/selector_model.pkl")
selector.entrenar(datos, features=['variation', 'loss_exp', 'loss_den', 'ventaja'])
````
