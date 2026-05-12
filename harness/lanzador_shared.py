import os, csv, time, torch, random
from .shared_model import SharedExpertMoE

def generar_id_aleatorio():
    a = random.randint(0,999); b = random.randint(0,99)
    c = random.randint(0,99); d = random.randint(0,99)
    e = random.randint(0,99); f = random.randint(0,99)
    g = random.randint(0,99); h = random.randint(0,99)
    return f"{a:03d}.{b:02d}.{c:02d}.{d:02d}.{e:02d}.{f:02d}.{g:02d}.{h:02d}"

class SharedSiloLanzador:
    def __init__(self, modelo_global, directorio_expertos="expertos_shared", registro_csv="productos_shared.csv"):
        self.modelo = modelo_global
        self.directorio_expertos = directorio_expertos
        self.registro_csv = registro_csv
        os.makedirs(directorio_expertos, exist_ok=True)

    def lanzar(self, producto_id, id_hierarquico=None, variacion=0.1, entrenar=True):
        if id_hierarquico is None:
            id_hierarquico = generar_id_aleatorio()
        # Agregar nueva cabeza
        head_id = self.modelo.add_head()
        # Simulación de entrenamiento (en producción usar datos reales)
        if entrenar:
            self._entrenar_cabeza(head_id, variacion)
        # Registrar
        self._registrar(producto_id, id_hierarquico, head_id)
        return head_id, id_hierarquico

    def _entrenar_cabeza(self, head_id, variacion):
        from data.generator import generate_silo_data
        X, y = generate_silo_data(seed=head_id+1000, variation=variacion)
        opt = torch.optim.Adam(self.modelo.heads[head_id].parameters(), lr=0.001)
        loss_fn = torch.nn.MSELoss()
        for _ in range(30):
            opt.zero_grad()
            pred = self.modelo(X, head_id)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()

    def _registrar(self, producto_id, id_hierarquico, head_id):
        file_exists = os.path.isfile(self.registro_csv)
        with open(self.registro_csv, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['producto_id','id_hierarquico','head_id','created_at'])
            if not file_exists:
                writer.writeheader()
            writer.writerow({'producto_id':producto_id, 'id_hierarquico':id_hierarquico,
                             'head_id':head_id, 'created_at':time.time()})