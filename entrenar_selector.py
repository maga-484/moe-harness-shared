import pandas as pd
from harness.selector import ProductSelector

datos = pd.DataFrame({
    'variation': [0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50],
    'loss_exp': [0.0708,0.0758,0.0717,0.0736,0.0757,0.0678,0.0689,0.0712,0.0687,0.0780],
    'loss_den': [0.1023,0.1029,0.1021,0.0995,0.1052,0.0984,0.0998,0.1015,0.1009,0.1050],
})
datos['ventaja'] = datos['loss_den'] - datos['loss_exp']
datos['exito'] = ((datos['loss_exp'] < 0.1) & (datos['ventaja'] > 0)).astype(int)

selector = ProductSelector(model_path="models_shared/selector_model.pkl")
selector.entrenar(datos, features=['variation','loss_exp','loss_den','ventaja'])