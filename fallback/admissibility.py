# -*- coding: utf-8 -*-
"""
fallback/admissibility.py

Combina edge_types.json (esquema) y edge_stats.json (etiquetas de train) y escribe
fallback_tree.json: para cada clase, su ancestro admisible más cercano (o None).
Una arista padre->hijo es admisible si el tipo de arista permite leer al padre como una
descripción más general del hijo y el padre no suele estar ya en el mismo span (co-locación
baja; en contenedores, disyuntividad efectiva alta). --sweep muestra la cobertura por umbral.

    python fallback/admissibility.py --json-out fallback_tree.json   # entradas por defecto: spaces/mama/
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

# Umbrales por defecto. DISJ_MIN cae en un tramo plano de la curva de cobertura (ver --sweep).
DISJ_MIN = 0.75        # contenedor: fracción mínima de spans con un solo hecho
CO_MAX = 0.10          # clase->clase: co-locación máxima con el padre
SOPORTE_MIN = 20       # por debajo, 'sin_datos' (nunca 'no')
MIN_HIJOS = 2          # con un solo hijo, subir al contenedor no cambia nada

# Si el tipo de arista permite leer al padre como una descripción más general del hijo.
# Sólo `comment` no: un comentario no generaliza lo que comenta. Las demás dependen de
# la co-locación.
IMPLICA = {'specify_other': True, 'exact_value_of': True, 'refinement': True,
           'container': True, 'comment': False}


def admisible_clase(tipo, stat, co_max=CO_MAX, soporte_min=SOPORTE_MIN):
    """Devuelve (veredicto, score, razón) para una arista clase->clase."""
    kind = tipo['kind']
    if not IMPLICA.get(kind, True):
        return 'no', 0.0, f'{kind}: el padre no es una versión más general'
    if stat is None:
        return 'sin_datos', None, 'arista ausente de edge_stats'
    co, sop = stat['P_parent_given_child'], stat['support']
    if sop < soporte_min:
        return 'sin_datos', None, f'soporte {sop} < {soporte_min}'
    # score graduado: 1 - co-locación; el veredicto es el umbral sobre esto.
    score = round(1.0 - co, 6)
    if co <= co_max:
        return 'si', score, f'co-locación {co:.1%}'
    return 'no', score, f'co-locación {co:.1%} — el padre ya está en el span'


def admisible_contenedor(row, disj_min=DISJ_MIN, min_hijos=MIN_HIJOS):
    """Devuelve (veredicto, score, razón) para un contenedor (sección/grupo)."""
    dj = row.get('disjunctiveness_effective')
    if dj is None or row['n_off_any_desc'] == 0:
        return 'sin_datos', None, 'nunca observado en el gold'
    if row['n_annotatable_desc'] < min_hijos:
        return 'no', 0.0, f"{row['n_annotatable_desc']} hijo: bajar aquí es la identidad"
    if dj >= disj_min:
        return 'si', dj, f'{dj:.1%} de los spans lleva exactamente un hecho'
    return 'no', dj, f'sólo {dj:.1%} lleva un hecho — bajar colapsa varios'


def admisible_contenedor_cond(row_cond, row_marg, disj_min=DISJ_MIN,
                              min_hijos=MIN_HIJOS):
    """Devuelve (veredicto, score, razón) para la arista G->C con G contenedor, condicionada a C.

    Es la condición de exclusividad de las aristas clase->clase, donde el padre nunca es gold:
    disj(G | C) es la fracción de spans de C sin otro gold que descienda de G. Si otro gold
    del span ya implica G, emitir G acierta aunque C no estuviera.
    """
    if row_marg and row_marg.get('n_annotatable_desc', 0) < min_hijos:
        return 'no', 0.0, f"{row_marg['n_annotatable_desc']} hijo: bajar aquí es la identidad"
    if row_cond is None:
        return 'sin_datos', None, 'par (contenedor, hijo) ausente'
    dj = row_cond.get('disj_cond')
    if dj is None:
        return 'sin_datos', None, f"soporte {row_cond.get('cond_occ', 0)} insuficiente"
    if dj >= disj_min:
        return 'si', dj, f'{dj:.1%} de los spans DE ESTE HIJO lleva un solo hecho'
    return 'no', dj, (f'sólo {dj:.1%} de los spans de este hijo lleva un solo hecho — '
                      f'el resto del gold ya implica {row_cond["container"]}')


def construir(edge_types, edge_stats, disj_min=DISJ_MIN, co_max=CO_MAX,
              soporte_min=SOPORTE_MIN, min_hijos=MIN_HIJOS, cond_path=None):
    """Devuelve (fallback_tree, aristas, contenedores, resumen).

    `fallback_tree[vid]` es el ancestro admisible más cercano, o None. Se recorre la cadena
    completa: una arista inadmisible se salta y se sigue subiendo.

    Con `cond_path` (JSON con `pairs` de (container, child) y su `disj_cond`) los
    contenedores se juzgan condicionados al hijo original, también después de un salto.
    """
    et = json.load(open(edge_types, encoding='utf-8'))
    es = json.load(open(edge_stats, encoding='utf-8'))
    stats = {(r['parent'], r['child']): r for r in es['class_edges']}
    conts = {r['parent']: r for r in es['structural_parents']}

    cond = None
    if cond_path:
        cd = json.load(open(cond_path, encoding='utf-8'))
        cond = {(r['container'], r['child']): r for r in cd['pairs']}

    _VACIO = {'disjunctiveness_effective': None, 'n_off_any_desc': 0,
              'n_annotatable_desc': 0}

    def veredicto(p, c, e):
        """Veredicto de usar `p` como destino de `c`. `e` es la fila de tipología de la
        arista estructural del esquema, que aporta `population` y `kind`."""
        if e['population'] == 'class':
            return admisible_clase(e, stats.get((p, c)), co_max, soporte_min)
        if cond is not None:
            return admisible_contenedor_cond(cond.get((p, c)), conts.get(p),
                                             disj_min, min_hijos)
        return admisible_contenedor(conts.get(p, _VACIO), disj_min, min_hijos)

    aristas, ok_edge = [], set()
    tipo = {(e['parent'], e['child']): e for e in et['edges']}
    for e in et['edges']:
        k = (e['parent'], e['child'])
        v, sc, why = veredicto(e['parent'], e['child'], e)
        aristas.append({**{kk: e[kk] for kk in
                           ('parent', 'child', 'parent_name', 'child_name',
                            'population', 'kind')},
                        'veredicto': v, 'score': sc, 'razon': why})
        if v == 'si':
            ok_edge.add(k)

    # cadena de ancestros por var_id, desde el meta sidecar del propio edge_types
    padre = {e['child']: e['parent'] for e in et['edges']}
    arbol, dist = {}, Counter()
    for hijo in padre:
        cur, saltos, destino = hijo, 0, None
        # La cota evita un bucle infinito si `padre` tuviera un ciclo (no se comprueba).
        while cur in padre and saltos <= len(padre):
            p = padre[cur]
            saltos += 1
            if cond is None:
                ok = (p, cur) in ok_edge
            else:
                # Se condiciona al hijo original, no al nodo intermedio: disj(abuelo | hijo).
                ok = veredicto(p, hijo, tipo[(p, cur)])[0] == 'si'
            if ok:
                destino = p
                break
            cur = p           # arista inadmisible: la saltamos y seguimos subiendo
        arbol[hijo] = destino
        dist[saltos if destino else -1] += 1

    resumen = {
        'umbrales': {'disj_min': disj_min, 'co_max': co_max,
                     'soporte_min': soporte_min, 'min_hijos': min_hijos},
        'modo_contenedor': 'condicional_al_hijo' if cond_path else 'marginal',
        'cond_path': cond_path,
        'n_aristas': len(aristas),
        'aristas_por_veredicto': dict(Counter(a['veredicto'] for a in aristas)),
        'clase_por_veredicto': dict(Counter(a['veredicto'] for a in aristas
                                            if a['population'] == 'class')),
        'contenedor_por_veredicto': dict(Counter(a['veredicto'] for a in aristas
                                                 if a['population'] == 'structural')),
        'clases_con_destino': sum(1 for v in arbol.values() if v),
        'clases_sin_destino': sum(1 for v in arbol.values() if not v),
        'saltos_hasta_el_destino': {str(k): v for k, v in sorted(dist.items())},
    }
    return arbol, aristas, {g: conts.get(g) for g in conts}, resumen


def cobertura(arbol, edge_stats):
    """Fracción del gold (ponderada por frecuencia) cuya clase tiene destino admisible.

    Devuelve (cobertura, [(n, vid), ...] de las clases con gold y sin destino)."""
    cnt = json.load(open(edge_stats, encoding='utf-8'))['node_offset_counts']
    tot = sum(cnt.values()) or 1
    con = sum(n for v, n in cnt.items() if arbol.get(v))
    huerf = sorted(((n, v) for v, n in cnt.items() if n and not arbol.get(v)), reverse=True)
    return con / tot, huerf


def main():
    ap = argparse.ArgumentParser(description='Árbol de fallback podado.')
    ap.add_argument('--edge-types', default='spaces/mama/edge_types_mama.json')
    ap.add_argument('--edge-stats', default='spaces/mama/edge_stats_mama.json')
    ap.add_argument('--json-out', default='fallback_tree.json')
    ap.add_argument('--disj-min', type=float, default=DISJ_MIN)
    ap.add_argument('--co-max', type=float, default=CO_MAX)
    ap.add_argument('--conditional', nargs='?', const='fallback/child_conditional.json',
                    default=None,
                    help='JSON de pares (contenedor, hijo) con disj_cond: juzga los '
                         'contenedores condicionados al hijo')
    ap.add_argument('--sweep', action='store_true',
                    help='barrer el umbral y reportar la curva de cobertura')
    a = ap.parse_args()

    if a.sweep:
        print(f"{'disj_min':>9} {'contenedores ok':>16} {'clases con destino':>19} "
              f"{'cobertura gold':>15}")
        for th in (0.95, 0.90, 0.85, 0.80, 0.78, 0.75, 0.73, 0.70, 0.65, 0.60):
            arb, ar, _c, res = construir(a.edge_types, a.edge_stats, disj_min=th,
                                         co_max=a.co_max, cond_path=a.conditional)
            nok = sum(1 for x in ar if x['population'] == 'structural'
                      and x['veredicto'] == 'si')
            cov, _ = cobertura(arb, a.edge_stats)
            print(f"{th:>9.2f} {nok:>10}/{sum(1 for x in ar if x['population'] == 'structural')}     {res['clases_con_destino']:>13}/{len(arb)} "
                  f"{cov:>15.1%}")
        print("\n  (elegir el umbral en un tramo plano de la curva, no en un salto)")
        return

    arbol, aristas, _c, resumen = construir(a.edge_types, a.edge_stats,
                                            disj_min=a.disj_min, co_max=a.co_max,
                                            cond_path=a.conditional)
    cov, huerf = cobertura(arbol, a.edge_stats)
    resumen['cobertura_gold'] = round(cov, 6)

    print(f"umbrales: {resumen['umbrales']}   contenedores: {resumen['modo_contenedor']}")
    print(f"aristas   : {resumen['aristas_por_veredicto']}")
    print(f"  clase   : {resumen['clase_por_veredicto']}")
    print(f"  contened: {resumen['contenedor_por_veredicto']}")
    print(f"clases con destino admisible: {resumen['clases_con_destino']}/{len(arbol)}")
    print(f"saltos hasta el destino     : {resumen['saltos_hasta_el_destino']}"
          f"   (-1 = sin destino)")
    print(f"COBERTURA DEL GOLD          : {cov:.1%}")
    if huerf:
        print(f"\nclases con gold y SIN destino ({len(huerf)}):")
        for n, v in huerf[:10]:
            print(f"  {n:>7}  {v}")

    Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.json_out, 'w', encoding='utf-8') as f:
        json.dump({'resumen': resumen, 'arbol': arbol, 'aristas': aristas},
                  f, ensure_ascii=False, indent=1)
    print(f"\nescrito {a.json_out}")


if __name__ == '__main__':
    main()
