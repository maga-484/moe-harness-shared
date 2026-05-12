import os
import torch
from .shared_model import SharedExpertMoE
from .lanzador_shared import SharedSiloLanzador
from .selector import ProductSelector

class SharedMoEHarness:
    def __init__(self, input_dim=32, hidden_dim=128, output_dim=32, model_dir="models_shared"):
        self.modelo = SharedExpertMoE(input_dim, hidden_dim, output_dim)
        self.lanzador = SharedSiloLanzador(self.modelo)
        self.selector = ProductSelector(model_path=f"{model_dir}/selector_model.pkl")
        os.makedirs(model_dir, exist_ok=True)
        self.model_dir = model_dir

    def guardar_modelo(self):
        torch.save(self.modelo.state_dict(), f"{self.model_dir}/shared_model.pth")

    def pipeline_completo(self, catalogo, umbral=0.6):
        selec = self.selector.seleccionar_catalogo(catalogo, umbral)
        for prod in selec:
            head_id, id_hier = self.lanzador.lanzar(prod['id'], variacion=prod['variation'])
            print(f"Lanzado {prod['id']} -> id_hier={id_hier} (head={head_id})")
        self.guardar_modelo()
        return selec