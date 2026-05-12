import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

class ProductSelector:
    def __init__(self, model_path=None):
        self.model = None
        self.model_path = model_path
        if model_path and os.path.exists(model_path):
            self.model = joblib.load(model_path)
            print(f"✅ Selector cargado desde {model_path}")
        else:
            print("⚠️ Selector sin modelo. Usa entrenar() primero.")

    def entrenar(self, datos, features, target='exito', test_size=0.2, random_state=42):
        X = datos[features]
        y = datos[target]
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        self.model = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=random_state)
        self.model.fit(X_train, y_train)
        accuracy = (self.model.predict(X_test) == y_test).mean()
        print(f"📊 Selector entrenado. Precisión: {accuracy*100:.1f}%")
        if self.model_path:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            joblib.dump(self.model, self.model_path)
            print(f"💾 Modelo guardado en {self.model_path}")
        return accuracy

    def predecir(self, features):
        if self.model is None:
            raise ValueError("Selector no entrenado. Llama a entrenar() primero.")
        probas = self.model.predict_proba(features)
        if probas.shape[1] == 1:
            clases = self.model.classes_
            return 1.0 if clases[0] == 1 else 0.0
        return probas[0][1]

    def seleccionar_catalogo(self, catalogo, umbral=0.6):
        if self.model is None:
            raise ValueError("Selector no entrenado.")
        seleccionados = []
        for prod in catalogo:
            ventaja = prod['loss_den'] - prod['loss_exp']
            feat = np.array([[prod['variation'], prod['loss_exp'], prod['loss_den'], ventaja]])
            prob = self.predecir(feat)
            if prob >= umbral:
                seleccionados.append(prod)
                print(f"✅ {prod.get('id','?')}: SELECCIONADO (prob={prob*100:.1f}%)")
            else:
                print(f"❌ {prod.get('id','?')}: DESCARTADO (prob={prob*100:.1f}%)")
        return seleccionados