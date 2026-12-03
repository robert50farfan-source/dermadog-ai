"""Mide un modelo de DermaDog y guarda las métricas en JSON (línea base aprobada el 2026-12-03).

Hace dos mediciones:
  test     Solo el clasificador (sin nitidez ni CLIP) sobre el test reconstruido sin fuga: las filas de
           verificacion/particiones_nuevas.csv con split_new == "test" (389 imágenes), leídas desde
           <datos>/<rel>. Se comprueba el md5 de cada archivo contra el CSV.
  externa  El pipeline completo de la app (nitidez, CLIP, umbral de confianza) sobre las 44 fotos
           externas listadas en verificacion/externas/externas.csv. Las imágenes no están en Git:
           se descargan de las URL del CSV. Aquí se mide la regla de tiñas clasificadas como sanas.

Las particiones originales de Kaggle (valid/ y test/) ya no se usan como vara: 237 de las 433 imágenes
de su test tienen una variante en train.

Preprocesamiento:
  --preprocesamiento app            -> backend/app/transforms.py (el que usa la app)
  --preprocesamiento entrenamiento  -> verificacion/referencia.py (deben coincidir desde H1)

Ejemplos:
  python verificacion/linea_base.py --datos data --salida verificacion/resultados/actual.json
  python verificacion/linea_base.py --datos data --modelo training/salidas/mejor.pt \
      --salida verificacion/resultados/candidato.json
"""
import argparse
import csv
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from backend.app import model_utils  # noqa: E402
from backend.app.gradcam import GradCAM  # noqa: E402
from verificacion.referencia import CLASS_TO_IDX, transformacion_evaluacion  # noqa: E402

PARTICIONES = RAIZ / "verificacion/particiones_nuevas.csv"
EXTERNAS = RAIZ / "verificacion/externas"

# Condición de externas.csv -> clase del modelo.
# Las filas "control" y "fuera_de_clases" quedan en el detalle pero no entran en las métricas.
CONDICION_A_CLASE = {
    "dermatitis": "Dermatitis",
    "infecciones_fungicas": "Fungal_infections",
    "saludable": "Healthy",
    "hipersensibilidad": "Hypersensitivity",
    "demodicosis": "demodicosis",
    "tina": "ringworm",
}
NO_CONCLUYENTE = "no_concluyente"


def preprocesamiento_de_la_app():
    """Lo que la app le aplica a la imagen antes del modelo."""
    from backend.app.transforms import get_eval_transforms
    return get_eval_transforms()


def cargar_modelo(ruta):
    """Acepta un state_dict suelto o un checkpoint {"state_dict": ..., ...}."""
    contenido = torch.load(ruta, map_location="cpu")
    estado = contenido["state_dict"] if isinstance(contenido, dict) and "state_dict" in contenido else contenido
    modelo = model_utils.load_model(path="no-existe.pth", num_classes=len(CLASS_TO_IDX))
    modelo.load_state_dict(estado, strict=True)
    return modelo.eval()


class ParticionCSV(Dataset):
    """Imágenes de una partición de particiones_nuevas.csv, con su clase como índice del modelo."""

    def __init__(self, datos, filas, transformacion):
        self.rutas = [Path(datos) / f["rel"] for f in filas]
        self.etiquetas = [CLASS_TO_IDX[f["clase"]] for f in filas]
        self.transformacion = transformacion

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as img:
            return self.transformacion(img.convert("RGB")), self.etiquetas[i]


def filas_de_particion(ruta_csv, datos, particion):
    with open(ruta_csv, encoding="utf-8") as fh:
        filas = [f for f in csv.DictReader(fh) if f["split_new"] == particion]
    if not filas:
        sys.exit(f"{ruta_csv} no tiene filas con split_new == {particion!r}")
    desconocidas = {f["clase"] for f in filas} - set(CLASS_TO_IDX)
    if desconocidas:
        sys.exit(f"Clases que el modelo no conoce en {ruta_csv}: {sorted(desconocidas)}")
    # Exactamente el conjunto que se definió al reconstruir las particiones
    distintas = [f["rel"] for f in filas
                 if not (Path(datos) / f["rel"]).exists()
                 or hashlib.md5((Path(datos) / f["rel"]).read_bytes()).hexdigest() != f["md5"]]
    if distintas:
        sys.exit(f"{len(distintas)} imágenes faltan o no coinciden con el md5 del CSV, p. ej. {distintas[:3]}")
    return filas


def medir_test(modelo, filas, datos, transformacion):
    conjunto = ParticionCSV(datos, filas, transformacion)
    reales, predichas = [], []
    with torch.no_grad():
        for x, y in DataLoader(conjunto, batch_size=32, shuffle=False, num_workers=2):
            predichas += modelo(x).argmax(1).tolist()
            reales += y.tolist()

    nombres = list(CLASS_TO_IDX)
    indices = list(range(len(nombres)))
    reporte = classification_report(reales, predichas, labels=indices, target_names=nombres,
                                    output_dict=True, zero_division=0)
    print(classification_report(reales, predichas, labels=indices, target_names=nombres,
                                digits=4, zero_division=0))
    return {
        "n": len(reales),
        "exactitud": reporte["accuracy"],
        "f1_macro": f1_score(reales, predichas, average="macro"),
        "por_clase": {c: {k: reporte[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in nombres},
        "clases": nombres,
        "matriz_confusion": confusion_matrix(reales, predichas, labels=indices).tolist(),
    }


def medir_externa(modelo, carpeta):
    """Pasa cada foto externa por model_utils.predict_image, igual que /predict."""
    model_utils.initialize()  # carga CLIP y el mapeo de clases
    if model_utils.clip_model is None:
        sys.exit("CLIP no cargó: la medición externa no sería del pipeline completo")
    if model_utils.idx_to_class != {v: k for k, v in CLASS_TO_IDX.items()}:
        sys.exit("class_to_idx.json no coincide con verificacion/referencia.py")
    # Se mide el modelo pedido, no el que cargó initialize()
    model_utils.model = modelo
    model_utils.grad_cam = GradCAM(modelo, modelo.layer4)

    with open(Path(carpeta) / "externas.csv", encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    faltan = [f["archivo"] for f in filas if not (Path(carpeta) / f["archivo"]).exists()]
    if faltan:
        sys.exit(f"Faltan {len(faltan)} fotos externas en {carpeta} (descárguelas de url_imagen), p. ej. {faltan[:3]}")

    detalle = []
    for f in filas:
        r = model_utils.predict_image(io.BytesIO((Path(carpeta) / f["archivo"]).read_bytes()))
        detalle.append({
            "archivo": f["archivo"],
            "condicion_esperada": f["condicion_esperada"],
            "status": r["status"],
            "clase": r["class_key"],
            "confianza": r["confidence"],
        })

    evaluables = [d for d in detalle if d["condicion_esperada"] in CONDICION_A_CLASE]
    reales = [CONDICION_A_CLASE[d["condicion_esperada"]] for d in evaluables]
    predichas = [d["clase"] if d["status"] == "ok" else NO_CONCLUYENTE for d in evaluables]
    clases = list(CLASS_TO_IDX)
    recall = recall_score(reales, predichas, labels=clases, average=None, zero_division=0)
    tinas_sanas = [d["archivo"] for d, p in zip(evaluables, predichas)
                   if d["condicion_esperada"] == "tina" and p == "Healthy"]
    columnas = clases + [NO_CONCLUYENTE]
    return {
        "n": len(detalle),
        "n_evaluables": len(evaluables),
        "correctas": sum(r == p for r, p in zip(reales, predichas)),
        "no_concluyentes": predichas.count(NO_CONCLUYENTE),
        "errores_emitidos": sum(p not in (r, NO_CONCLUYENTE) for r, p in zip(reales, predichas)),
        "recall": {c: float(v) for c, v in zip(clases, recall)},
        "tinas_como_sanas": len(tinas_sanas),
        "tinas_como_sanas_archivos": tinas_sanas,
        # Filas: clase real; columnas: predicción o no concluyente
        "matriz_confusion": {
            "filas": clases,
            "columnas": columnas,
            "valores": confusion_matrix(reales, predichas, labels=columnas).tolist()[:len(clases)],
        },
        "detalle": detalle,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", required=True, help="carpeta raíz del dataset (las rutas rel del CSV parten de aquí)")
    p.add_argument("--particion", default="test", choices=["test", "valid"], help="valor de split_new")
    p.add_argument("--particiones", default=str(PARTICIONES))
    p.add_argument("--externas", default=str(EXTERNAS))
    p.add_argument("--sin-externa", action="store_true",
                   help="omite la prueba externa (comparar.py rechaza un resultado sin ella)")
    p.add_argument("--modelo", default="backend/models/model_final_resnet50.pth")
    p.add_argument("--preprocesamiento", default="app", choices=["app", "entrenamiento"])
    p.add_argument("--salida", required=True)
    args = p.parse_args()

    ruta_modelo = Path(args.modelo)
    if ruta_modelo.stat().st_size < 1_000_000:
        sys.exit(f"{ruta_modelo} es un puntero de Git LFS. Ejecute `git lfs pull` primero.")

    transformacion = preprocesamiento_de_la_app() if args.preprocesamiento == "app" else transformacion_evaluacion()
    filas = filas_de_particion(args.particiones, args.datos, args.particion)
    modelo = cargar_modelo(ruta_modelo)

    resultado = {
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modelo": str(ruta_modelo),
        "sha256_modelo": hashlib.sha256(ruta_modelo.read_bytes()).hexdigest(),
        "preprocesamiento": args.preprocesamiento,
        "particiones": Path(args.particiones).name,
        "particion": args.particion,
        "test": medir_test(modelo, filas, args.datos, transformacion),
    }
    print(f"F1 macro ({args.particion}, n={resultado['test']['n']}): {resultado['test']['f1_macro']:.4f}")

    if not args.sin_externa:
        resultado["externa"] = medir_externa(modelo, args.externas)
        e = resultado["externa"]
        print(f"Externa: {e['correctas']}/{e['n_evaluables']} correctas, {e['no_concluyentes']} no concluyentes, "
              f"{e['errores_emitidos']} errores, {e['tinas_como_sanas']} tiñas clasificadas como sanas")

    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    Path(args.salida).write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Guardado en {args.salida}")


if __name__ == "__main__":
    main()
