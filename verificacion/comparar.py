"""Compara un resultado candidato con la línea base. Sale con código 1 si empeora.

Ambos JSON salen de verificacion/linea_base.py (formato con "test" y "externa", desde el 2026-12-03).

Reglas (ajustables solo por el humano):
  En el test reconstruido (particiones_nuevas.csv, split_new == "test"):
    - F1 macro no puede bajar más de 0,01.
    - El recall de ninguna clase puede bajar más de 0,05.
  En la prueba externa (44 fotos, pipeline completo):
    - Las tiñas clasificadas como "Healthy" no pueden aumentar (valor de referencia: 3).
  Si se pasan resultados del set de oro, la tasa de aciertos no puede bajar.

Uso:
  python verificacion/comparar.py verificacion/linea_base.json verificacion/resultados/candidato.json \
      [--oro-base verificacion/resultados/oro_base.json --oro-candidato verificacion/resultados/oro_candidato.json]
"""
import argparse
import json
import sys
from pathlib import Path

TOLERANCIA_F1 = 0.01
TOLERANCIA_RECALL = 0.05


def leer(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def tinas_como_sanas_test(test):
    clases = test["clases"]
    return test["matriz_confusion"][clases.index("ringworm")][clases.index("Healthy")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base")
    p.add_argument("candidato")
    p.add_argument("--oro-base")
    p.add_argument("--oro-candidato")
    args = p.parse_args()

    base, cand = leer(args.base), leer(args.candidato)
    if "test" not in base or "test" not in cand:
        sys.exit("RECHAZADO: algún JSON tiene el formato anterior; vuelva a medir con verificacion/linea_base.py")
    problemas = []
    bt, ct = base["test"], cand["test"]

    print(f"Test reconstruido ({base['particiones']}, split_new == {base['particion']!r})")
    print(f"{'Métrica':<30}{'Base':>10}{'Candidato':>12}")
    print(f"{'F1 macro':<30}{bt['f1_macro']:>10.4f}{ct['f1_macro']:>12.4f}")
    print(f"{'Exactitud':<30}{bt['exactitud']:>10.4f}{ct['exactitud']:>12.4f}")
    if ct["f1_macro"] < bt["f1_macro"] - TOLERANCIA_F1:
        problemas.append(f"F1 macro baja de {bt['f1_macro']:.4f} a {ct['f1_macro']:.4f}")

    for clase, valores in bt["por_clase"].items():
        r_base, r_cand = valores["recall"], ct["por_clase"][clase]["recall"]
        print(f"{'Recall ' + clase:<30}{r_base:>10.4f}{r_cand:>12.4f}")
        if r_cand < r_base - TOLERANCIA_RECALL:
            problemas.append(f"recall de {clase} baja de {r_base:.4f} a {r_cand:.4f}")
    # Informativo: la regla de tiña se aplica sobre la prueba externa
    print(f"{'Tiña predicha como sana':<30}{tinas_como_sanas_test(bt):>10}{tinas_como_sanas_test(ct):>12}")

    if (bt["n"], base["particiones"], base["particion"]) != (ct["n"], cand["particiones"], cand["particion"]):
        problemas.append("los resultados del test no se midieron sobre el mismo conjunto")

    if "externa" not in base:
        problemas.append("la línea base no tiene la prueba externa")
    elif "externa" not in cand:
        problemas.append("el candidato no tiene la prueba externa (se midió con --sin-externa)")
    else:
        be, ce = base["externa"], cand["externa"]
        print(f"\nPrueba externa (pipeline completo, {be['n_evaluables']} fotos de las seis condiciones)")
        print(f"{'Métrica':<30}{'Base':>10}{'Candidato':>12}")
        for clave, nombre in (("correctas", "Correctas"), ("no_concluyentes", "No concluyentes"),
                              ("errores_emitidos", "Errores emitidos"), ("tinas_como_sanas", "Tiña predicha como sana")):
            print(f"{nombre:<30}{be[clave]:>10}{ce[clave]:>12}")
        if ce["tinas_como_sanas"] > be["tinas_como_sanas"]:
            problemas.append(f"tiñas clasificadas como sanas (externa) suben de {be['tinas_como_sanas']} "
                             f"a {ce['tinas_como_sanas']}: {', '.join(ce['tinas_como_sanas_archivos'])}")
        if (be["n"], be["n_evaluables"]) != (ce["n"], ce["n_evaluables"]):
            problemas.append("la prueba externa no se midió sobre el mismo conjunto")

    if args.oro_base and args.oro_candidato:
        a_base, a_cand = leer(args.oro_base)["resumen"]["aciertos"], leer(args.oro_candidato)["resumen"]["aciertos"]
        print(f"{'Aciertos set de oro':<30}{a_base:>10}{a_cand:>12}")
        if a_cand < a_base:
            problemas.append(f"aciertos del set de oro bajan de {a_base} a {a_cand}")

    if problemas:
        print("\nRECHAZADO:\n- " + "\n- ".join(problemas))
        sys.exit(1)
    print("\nAPROBADO: el candidato no empeora la línea base.")


if __name__ == "__main__":
    main()
