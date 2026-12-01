"""
Visualización científica de la Red Bayesiana (300 DPI)
Proyecto 2 - Probabilidad y Estadística (MOCA)

Genera:
  1. red_final.png        : DAG agrupado en 3 contenedores por Nivel temporal con ruteo ortogonal,
                            probabilidad marginal P(1) en cada nodo y fuerza bootstrap S(%) en cada arco.
  2. arbol_relaciones.png : Árbol jerárquico Padre -> Hijo desde cada raíz con fórmulas P(Nodo | Padres).
También imprime el árbol jerárquico directamente en consola.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pgmpy.inference import VariableElimination


NOMBRES_CAJA = {
    "Ag aviario":      "Ag aviario",
    "enfisema":        "enfisema",
    "TratPrevio":      "TratPrevio",
    "HumoL":           "HumoL",
    "BIOPSIA P":       "BIOPSIA P",
    "mosaico":         "mosaico",
    "DiagPrevio":      "DiagPrevio",
    "aves":            "aves",
    "Fuma":            "Fuma",
    "hipocratismo":    "hipocratismo",
    "hemoptisis":      "hemoptisis",
    "tos":             "tos",
    "DerrameP":        "DerrameP",
    "HRTC vidrio":     "HRTC vidrio",
    "reticular basal": "reticular basal",
    "bronquiectasias": "bronquiectasias",
    "Grupo_Severidad": "Grupo_Severidad",
    "dolor toracico":  "dolor toracico",
    "panal":           "panal",
    "sexo":            "Sexo",
    "disnea":          "Disnea",
    "fiebre":          "Fiebre",
    "micronodulos":    "Micronódulos",
    "consolidacion":   "Consolidación",
}

NOMBRES_ARBOL = {
    "Ag aviario":      "Antígeno aviario",
    "enfisema":        "Enfisema",
    "TratPrevio":      "Tratamiento previo",
    "HumoL":           "Humo de leña",
    "BIOPSIA P":       "Biopsia pulmonar",
    "mosaico":         "Patrón en mosaico",
    "DiagPrevio":      "Diagnóstico previo",
    "aves":            "Exposición a aves",
    "Fuma":            "Tabaquismo (Fuma)",
    "hipocratismo":    "Hipocratismo digital",
    "hemoptisis":      "Hemoptisis",
    "tos":             "Tos crónica",
    "DerrameP":        "Derrame pleural",
    "HRTC vidrio":     "HRTC vidrio deslustrado",
    "reticular basal": "Reticular basal",
    "bronquiectasias": "Bronquiectasias",
    "Grupo_Severidad": "Grupo de Severidad",
    "dolor toracico":  "Dolor torácico",
    "panal":           "Panal de abejas",
    "sexo":            "Sexo",
    "disnea":          "Disnea",
    "fiebre":          "Fiebre",
    "micronodulos":    "Micronódulos",
    "consolidacion":   "Consolidación",
}

OBJETIVOS = {"panal", "Grupo_Severidad"}

ESTILOS = {
    "estandar":   {"fc": "#EBF2FA", "ec": "#5B84B1", "tc": "#1B365D", "sub": "#3B5570", "lw": 1.3},
    "colision":   {"fc": "#FEF3C7", "ec": "#D4A017", "tc": "#6E4B00", "sub": "#7D5A08", "lw": 1.8},
    "panal":      {"fc": "#B54A0E", "ec": "#7E2E04", "tc": "#FFFFFF", "sub": "#FDEBD0", "lw": 2.0},
    "severidad":  {"fc": "#E5E7EB", "ec": "#6B7280", "tc": "#1F2937", "sub": "#4B5563", "lw": 1.8},
    # Estilos para el árbol jerárquico
    "exposicion": {"fc": "#D6EAF8", "ec": "#2471A3", "tc": "#154360", "lw": 1.8},
    "sintoma":    {"fc": "#D1F2EB", "ec": "#148F77", "tc": "#0E6251", "lw": 1.8},
    "estudio":    {"fc": "#FDEBD0", "ec": "#CA6F1E", "tc": "#7E5109", "lw": 1.8},
    "objetivo":   {"fc": "#FADBD8", "ec": "#C0392B", "tc": "#78281F", "lw": 2.5},
}


def _estilo_dag(nodo):
    if nodo == "panal":
        return ESTILOS["panal"]
    if nodo == "DerrameP":
        return ESTILOS["colision"]
    if nodo == "Grupo_Severidad":
        return ESTILOS["severidad"]
    return ESTILOS["estandar"]


def _estilo_arbol(nodo, nivel_mapa):
    if nodo in OBJETIVOS:
        return ESTILOS["objetivo"]
    lvl = nivel_mapa.get(nodo, 3)
    if lvl in (0, 1):
        return ESTILOS["exposicion"]
    if lvl == 2:
        return ESTILOS["sintoma"]
    return ESTILOS["estudio"]


def _calcular_marginales(modelo, nodos):
    marginales = {}
    if modelo is None:
        return marginales
    motor = VariableElimination(modelo)
    for n in nodos:
        if n in modelo.nodes():
            r = motor.query([n], show_progress=False)
            estados = r.state_names[n]
            idx1 = estados.index(1) if 1 in estados else (estados.index(1.0) if 1.0 in estados else 0)
            marginales[n] = float(r.values[idx1])
    return marginales


def _dibujar_ruta_ortogonal(ax, puntos, etiqueta=None, pos_etq=None, es_wl=False):
    """Dibuja una polilínea ortogonal limpia con punta de flecha en el último segmento."""
    color = "#2C3E50" if es_wl else "#666F7A"
    lw = 2.3 if es_wl else 1.15

    # Tramos intermedios
    if len(puntos) > 2:
        xs = [p[0] for p in puntos[:-1]]
        ys = [p[1] for p in puntos[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, solid_joinstyle="round", zorder=2)

    # Último tramo con flecha
    p_pen, p_fin = puntos[-2], puntos[-1]
    arr = FancyArrowPatch(
        p_pen, p_fin,
        arrowstyle="-|>,head_length=5.5,head_width=3.4",
        color=color, linewidth=lw, zorder=2,
    )
    ax.add_patch(arr)

    if etiqueta and pos_etq is not None:
        ax.text(
            pos_etq[0], pos_etq[1], etiqueta,
            ha="center", va="center",
            fontsize=7.3 if es_wl else 7.1,
            fontweight="bold" if es_wl else "normal",
            color="#1F4E2E" if es_wl else "#335238",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#F4FAF4", edgecolor="none", alpha=0.92),
            zorder=3,
        )


def dibujar_grafo_dag(grafo, flechas, obligatorias, nivel_mapa, todas_columnas, modelo, ruta_salida):
    """
    Dibuja el DAG agrupado en 3 contenedores por Nivel temporal (estilo limpio ortogonal)
    incorporando P(1) dentro de cada caja, soporte bootstrap S(%) exacto y leyenda explicativa.
    """
    marginales = _calcular_marginales(modelo, grafo.nodes())
    fuerza_mapa = {(a, b): f for a, b, f in flechas}

    # Proporción ~1.12:1 (ideal para la diapositiva y alta legibilidad en artículo)
    fig, ax = plt.subplots(figsize=(13.6, 12.1), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # 1. Tres contenedores por Nivel temporal
    contenedores = [
        # (x0, y0, w, h, fc, ec, titulo)
        (10.0, 11.4, 9.0, 7.6, "#F3F7FD", "#C5D7EE", "Nivel 1 · Exposiciones y antecedentes"),
        (0.3,  3.2,  7.4, 5.2, "#FDF7EE", "#E8D3B0", "Nivel 2 · Síntomas"),
        (8.3,  0.4, 12.6, 8.0, "#FDF3F3", "#E8C5C5", "Nivel 3 · Tomografía, biopsia y severidad"),
    ]
    for x0, y0, cw, ch, fc, ec, tit in contenedores:
        panel = FancyBboxPatch(
            (x0, y0), cw, ch,
            boxstyle="round,pad=0.05,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=0,
        )
        ax.add_patch(panel)
        ax.text(
            x0 + cw / 2.0, y0 + ch - 0.36, tit,
            ha="center", va="center", fontsize=9.2, fontweight="bold",
            color="#2C3E50", zorder=1,
        )

    # 2. Coordenadas (centro) y tamaños de cada nodo (ancho adaptativo según texto)
    pos = {
        # Nivel 1
        "Ag aviario":      (16.7, 17.5),
        "HumoL":           (12.2, 14.8),
        "TratPrevio":      (15.3, 14.8),
        "Fuma":            (12.2, 12.3),
        "aves":            (14.3, 12.3),
        "DiagPrevio":      (16.5, 12.3),

        # Nivel 2
        "hipocratismo":    (2.3,  6.7),
        "hemoptisis":      (4.7,  6.7),
        "tos":             (6.7,  6.7),
        "dolor toracico":  (2.3,  4.2),

        # Nivel 3
        "enfisema":        (16.0, 7.1),
        "Grupo_Severidad": (19.3, 7.1),
        "mosaico":         (14.3, 4.9),
        "BIOPSIA P":       (16.7, 4.9),
        "HRTC vidrio":     (9.8,  2.7),
        "bronquiectasias": (12.3, 2.7),
        "reticular basal": (14.9, 2.7),
        "DerrameP":        (17.5, 2.7),
        "panal":           (13.6, 1.05),
    }

    anchos = {
        "Ag aviario": 2.2, "TratPrevio": 2.0, "DiagPrevio": 2.1, "HumoL": 1.65,
        "Fuma": 1.65, "aves": 1.55, "hipocratismo": 2.2, "hemoptisis": 1.85,
        "tos": 1.35, "dolor toracico": 2.25, "enfisema": 1.8, "Grupo_Severidad": 2.45,
        "mosaico": 1.7, "BIOPSIA P": 2.0, "HRTC vidrio": 2.1, "bronquiectasias": 2.35,
        "reticular basal": 2.25, "DerrameP": 1.95, "panal": 1.8,
    }
    bh = 0.96  # altura de cada caja (espacio cómodo para nombre + P(1))

    def top(n, dx=0.0):
        return (pos[n][0] + dx, pos[n][1] + bh / 2.0 + 0.04)

    def bot(n, dx=0.0):
        return (pos[n][0] + dx, pos[n][1] - bh / 2.0 - 0.04)

    def left(n, dy=0.0):
        return (pos[n][0] - anchos[n] / 2.0 - 0.04, pos[n][1] + dy)

    # 3. Rutas ortogonales limpias para las 23 aristas (cero cruces sobre cajas)
    s = lambda u, v: f"{fuerza_mapa[(u, v)] * 100:.1f}%".replace(".0%", "%")

    # Salidas ordenadas de izquierda a derecha desde la base de Ag aviario (9 salidas)
    ag_x = [pos["Ag aviario"][0] + dx for dx in (-0.92, -0.70, -0.48, -0.26, -0.04, 0.18, 0.40, 0.62, 0.84)]
    ag_y = pos["Ag aviario"][1] - bh / 2.0 - 0.04

    rutas = [
        # --- Internas Nivel 1 ---
        # Ag aviario -> Fuma (extremo izquierdo de Nivel 1)
        ([(ag_x[0], ag_y), (ag_x[0], 16.55), (10.55, 16.55), (10.55, 12.3), left("Fuma")],
         s("Ag aviario", "Fuma"), (10.55, 14.4), False),
        # Ag aviario -> HumoL
        ([(ag_x[1], ag_y), (ag_x[1], 16.25), (12.2, 16.25), top("HumoL")],
         s("Ag aviario", "HumoL"), (12.2, 15.75), False),
        # HumoL -> Fuma
        ([bot("HumoL"), top("Fuma")],
         s("HumoL", "Fuma"), (12.2, 13.55), False),
        # Ag aviario -> aves
        ([(ag_x[3], ag_y), (ag_x[3], 15.95), (13.65, 15.95), (13.65, 13.45), (14.05, 13.45), top("aves", -0.25)],
         s("Ag aviario", "aves"), (13.65, 14.8), False),
        # Ag aviario -> TratPrevio
        ([(ag_x[4], ag_y), (ag_x[4], 15.65), (15.3, 15.65), top("TratPrevio")],
         s("Ag aviario", "TratPrevio"), (15.3, 15.65), False),
        # TratPrevio -> aves
        ([bot("TratPrevio", -0.35), (14.95, 13.65), (14.55, 13.65), top("aves", 0.25)],
         s("TratPrevio", "aves"), (14.55, 13.30), False),
        # TratPrevio -> DiagPrevio
        ([bot("TratPrevio", 0.35), (15.65, 13.65), (16.5, 13.65), top("DiagPrevio")],
         s("TratPrevio", "DiagPrevio"), (16.5, 13.30), False),

        # --- Nivel 1 -> Nivel 2 ---
        # Ag aviario -> dolor toracico (borde izquierdo de Nivel 2)
        ([(ag_x[2], ag_y), (ag_x[2], 16.10), (13.25, 16.10), (13.25, 10.65), (0.65, 10.65), (0.65, 4.2), left("dolor toracico")],
         s("Ag aviario", "dolor toracico"), (1.25, 10.65), False),
        # Ag aviario -> hipocratismo
        ([(ag_x[5], ag_y), (ag_x[5], 15.40), (17.95, 15.40), (17.95, 10.30), (1.95, 10.30), top("hipocratismo", -0.35)],
         s("Ag aviario", "hipocratismo"), (2.15, 9.65), False),
        # TratPrevio -> hipocratismo
        ([bot("TratPrevio", 0.0), (15.3, 10.00), (2.65, 10.00), top("hipocratismo", 0.35)],
         s("TratPrevio", "hipocratismo"), (3.10, 9.25), False),
        # Ag aviario -> hemoptisis
        ([(ag_x[6], ag_y), (ag_x[6], 15.10), (18.25, 15.10), (18.25, 9.65), (4.7, 9.65), top("hemoptisis")],
         s("Ag aviario", "hemoptisis"), (4.7, 9.10), False),
        # Ag aviario -> tos
        ([(ag_x[7], ag_y), (ag_x[7], 14.80), (18.55, 14.80), (18.55, 9.30), (6.7, 9.30), top("tos")],
         s("Ag aviario", "tos"), (6.7, 8.85), False),

        # --- Interna Nivel 2 ---
        # hipocratismo -> dolor toracico
        ([bot("hipocratismo"), top("dolor toracico")],
         s("hipocratismo", "dolor toracico"), (2.3, 5.45), False),

        # --- Nivel 1 -> Nivel 3 ---
        # DiagPrevio -> Grupo_Severidad
        ([bot("DiagPrevio"), (16.5, 8.95), (19.3, 8.95), top("Grupo_Severidad")],
         s("DiagPrevio", "Grupo_Severidad"), (18.95, 8.95), False),
        # Ag aviario -> DerrameP (autopista vertical limpia por el borde derecho)
        ([(ag_x[8], ag_y), (ag_x[8], 14.50), (17.85, 14.50), (17.85, 8.70), (17.85, 3.60), top("DerrameP", 0.35)],
         s("Ag aviario", "DerrameP"), (17.85, 6.00), False),

        # --- Internas Nivel 3 ---
        # enfisema -> mosaico
        ([bot("enfisema", -0.35), (15.65, 6.05), (14.3, 6.05), top("mosaico")],
         s("enfisema", "mosaico"), (14.3, 5.75), False),
        # enfisema -> BIOPSIA P
        ([bot("enfisema", 0.35), (16.35, 6.05), (16.7, 6.05), top("BIOPSIA P")],
         s("enfisema", "BIOPSIA P"), (16.7, 5.75), False),
        # BIOPSIA P -> HRTC vidrio
        ([bot("BIOPSIA P", -0.60), (16.10, 4.05), (9.8, 4.05), top("HRTC vidrio")],
         s("BIOPSIA P", "HRTC vidrio"), (9.8, 3.60), False),
        # BIOPSIA P -> bronquiectasias
        ([bot("BIOPSIA P", -0.20), (16.50, 3.82), (12.3, 3.82), top("bronquiectasias")],
         s("BIOPSIA P", "bronquiectasias"), (12.3, 3.45), False),
        # BIOPSIA P -> reticular basal
        ([bot("BIOPSIA P", 0.20), (16.90, 3.60), (14.9, 3.60), top("reticular basal")],
         s("BIOPSIA P", "reticular basal"), (14.9, 3.35), False),
        # BIOPSIA P -> DerrameP
        ([bot("BIOPSIA P", 0.55), (17.25, 3.50), top("DerrameP", -0.25)],
         s("BIOPSIA P", "DerrameP"), (17.25, 3.65), False),

        # --- Whitelist obligatorias -> panal ---
        ([bot("bronquiectasias"), (12.3, 1.82), (13.25, 1.82), top("panal", -0.35)],
         "obligatoria (100%)", (11.75, 1.98), True),
        ([bot("reticular basal"), (14.9, 1.82), (13.95, 1.82), top("panal", 0.35)],
         "obligatoria (100%)", (15.45, 1.98), True),
    ]

    for pts, etq, p_etq, es_wl in rutas:
        _dibujar_ruta_ortogonal(ax, pts, etiqueta=etq, pos_etq=p_etq, es_wl=es_wl)

    # 4. Dibujar las 19 cajas con nombre + P(1) marginal
    for n in grafo.nodes():
        x, y = pos[n]
        bw = anchos[n]
        st = _estilo_dag(n)
        caja = FancyBboxPatch(
            (x - bw / 2.0, y - bh / 2.0), bw, bh,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=st["fc"], edgecolor=st["ec"], linewidth=st["lw"], zorder=4,
        )
        ax.add_patch(caja)
        ax.text(
            x, y + 0.16, NOMBRES_CAJA.get(n, n),
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            color=st["tc"], zorder=5,
        )
        if n in marginales:
            ax.text(
                x, y - 0.21, f"P(1) = {marginales[n] * 100:.1f}%",
                ha="center", va="center", fontsize=7.0, color=st["sub"], zorder=5,
            )

    sueltas = sorted([c for c in todas_columnas if c not in grafo.nodes()])
    sueltas_str = ", ".join(NOMBRES_ARBOL.get(v, v) for v in sueltas)

    ax.set_xlim(0.0, 21.2)
    ax.set_ylim(0.1, 19.3)
    ax.axis("off")

    fig.suptitle(
        "Red Bayesiana Consenso Agrupada por Niveles Temporales",
        fontsize=14.0, fontweight="bold", color="#1A252F", y=0.975,
    )
    ax.set_title(
        "23 arcos dirigidos (N = 75, B = 200 réplicas bootstrap, S ≥ 50%) · Los valores en flechas indican fuerza bootstrap S(%), no probabilidades",
        fontsize=8.8, color="#566573", pad=4,
    )

    leyenda = [
        mpatches.Patch(facecolor=ESTILOS["estandar"]["fc"], edgecolor=ESTILOS["estandar"]["ec"], linewidth=1.3, label="Variable clínica (con P(1) marginal)"),
        mpatches.Patch(facecolor=ESTILOS["colision"]["fc"], edgecolor=ESTILOS["colision"]["ec"], linewidth=1.6, label="Colisionador puente (DerrameP)"),
        mpatches.Patch(facecolor=ESTILOS["panal"]["fc"], edgecolor=ESTILOS["panal"]["ec"], linewidth=1.8, label="Desenlace: panal (Whitelist 100%)"),
        mpatches.Patch(facecolor=ESTILOS["severidad"]["fc"], edgecolor=ESTILOS["severidad"]["ec"], linewidth=1.6, label="Cohorte: Grupo_Severidad"),
    ]
    fig.legend(
        handles=leyenda, loc="lower center", ncol=2, fontsize=8.3,
        frameon=True, facecolor="#F8F9F9", edgecolor="#D5D8DC",
        bbox_to_anchor=(0.5, 0.042),
    )
    if sueltas:
        fig.text(
            0.5, 0.012,
            f"Variables basales independientes sin arcos en el consenso (In=0, Out=0): {sueltas_str}.",
            ha="center", va="center", fontsize=8.0, style="italic", color="#566573",
        )

    plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.11)
    plt.savefig(ruta_salida, dpi=300)
    plt.close(fig)
    return ruta_salida


def _armar_filas_arbol(grafo, raiz, fuerza_mapa, wl_set):
    filas = []
    expandidos = set()

    def dfs(nodo, prof, padre=None):
        todos_padres = sorted(list(grafo.predecessors(nodo)))
        ya_expandido = nodo in expandidos
        fuerza = fuerza_mapa.get((padre, nodo), None) if padre else None
        es_wl = (padre, nodo) in wl_set if padre else False

        filas.append({
            "nodo": nodo,
            "padre": padre,
            "prof": prof,
            "todos_padres": todos_padres,
            "multi": len(todos_padres) > 1,
            "es_ref": ya_expandido,
            "fuerza": fuerza,
            "es_wl": es_wl,
        })
        if ya_expandido:
            return
        expandidos.add(nodo)

        hijos = sorted(
            list(grafo.successors(nodo)),
            key=lambda c: (-grafo.out_degree(c), -fuerza_mapa.get((nodo, c), 0.0), c),
        )
        for h in hijos:
            dfs(h, prof + 1, padre=nodo)

    dfs(raiz, 0, padre=None)
    return filas


def dibujar_arbol_relaciones(grafo, flechas, obligatorias, nivel_mapa, modelo, ruta_salida):
    """Dibuja el Árbol Jerárquico Padre -> Hijo desde cada raíz con fórmulas P(Nodo | Padres)."""
    marginales = _calcular_marginales(modelo, grafo.nodes())
    fuerza_mapa = {(a, b): f for a, b, f in flechas}
    wl_set = set(obligatorias)

    raices = sorted(
        [n for n in grafo.nodes() if grafo.in_degree(n) == 0 and grafo.out_degree(n) > 0],
        key=lambda r: -grafo.out_degree(r),
    )

    arboles = [(r, _armar_filas_arbol(grafo, r, fuerza_mapa, wl_set)) for r in raices]
    total_filas = sum(len(fs) for _, fs in arboles) + len(arboles) * 2

    fig_h = max(9.5, total_filas * 0.44)
    fig, ax = plt.subplots(figsize=(16.5, fig_h), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    x_step = 2.6
    box_w = 2.55
    box_h = 0.64
    y_cursor = total_filas * 0.95

    for idx_a, (raiz, filas) in enumerate(arboles):
        nombre_r = NOMBRES_ARBOL.get(raiz, raiz)
        ax.text(
            0.0, y_cursor + 0.55,
            f"Árbol {idx_a + 1} — Raíz Causal: {nombre_r}  (Out-degree = {grafo.out_degree(raiz)})",
            ha="left", va="center", fontsize=11.0, fontweight="bold", color="#1B4F72",
        )
        ax.plot([0.0, 18.8], [y_cursor + 0.25, y_cursor + 0.25], color="#D5D8DC", linewidth=1.0)
        y_cursor -= 0.45

        ultimo_nivel = {}
        for item in filas:
            d = item["prof"]
            n = item["nodo"]
            x = 1.45 + d * x_step
            y = y_cursor
            estilo = _estilo_arbol(n, nivel_mapa)
            lbl = NOMBRES_ARBOL.get(n, n)
            p_str = f"P(1)={marginales[n] * 100:.1f}%" if n in marginales else ""

            if d > 0 and (d - 1) in ultimo_nivel:
                px, py = ultimo_nivel[d - 1]
                x_tronco = px - box_w * 0.22
                y_ini = py - box_h / 2.0 - 0.04
                x_fin = x - box_w / 2.0 - 0.06
                col = "#1B4F72" if item["es_wl"] else "#5D6D7E"
                lw = 2.2 if item["es_wl"] else 1.4

                ax.plot([x_tronco, x_tronco], [y_ini, y], color=col, linewidth=lw, zorder=2)
                arr = FancyArrowPatch(
                    (x_tronco, y), (x_fin, y),
                    arrowstyle="-|>,head_length=5.5,head_width=3.5",
                    color=col, linewidth=lw, zorder=2,
                )
                ax.add_patch(arr)

                if item["fuerza"] is not None:
                    s_txt = f"{item['fuerza'] * 100:.0f}%*" if item["es_wl"] else f"{item['fuerza'] * 100:.1f}%"
                    ax.text(
                        (x_tronco + x_fin) / 2.0, y + 0.13, s_txt,
                        ha="center", va="bottom", fontsize=6.5,
                        fontweight="bold" if item["es_wl"] else "normal",
                        color=col, zorder=3,
                    )

            fc = "#F4F6F7" if item["es_ref"] else estilo["fc"]
            ls = "--" if item["es_ref"] else "-"
            caja = FancyBboxPatch(
                (x - box_w / 2.0, y - box_h / 2.0),
                box_w, box_h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor=fc, edgecolor=estilo["ec"],
                linewidth=1.5 if item["es_ref"] else estilo["lw"],
                linestyle=ls, zorder=4,
            )
            ax.add_patch(caja)
            ax.text(
                x, y + 0.10 if p_str else y, lbl,
                ha="center", va="center", fontsize=8.3, fontweight="bold",
                color="#566573" if item["es_ref"] else estilo["tc"], zorder=5,
            )
            if p_str:
                ax.text(
                    x, y - 0.16, p_str,
                    ha="center", va="center", fontsize=6.9, color="#566573", zorder=5,
                )

            padres_lbl = ", ".join(NOMBRES_ARBOL.get(p, p) for p in item["todos_padres"])
            if d == 0:
                cond = f"Prior raíz: P({lbl})"
            elif item["es_ref"]:
                cond = f"[ref. 2 padres: {padres_lbl}]"
            elif item["es_wl"]:
                cond = f"Whitelist  |  P({lbl} | {padres_lbl})"
            elif item["multi"]:
                cond = f"2 padres  |  P({lbl} | {padres_lbl})"
            else:
                cond = f"P({lbl} | {padres_lbl})"

            ax.text(
                x + box_w / 2.0 + 0.22, y, cond,
                ha="left", va="center", fontsize=7.6,
                style="italic" if item["es_ref"] else "normal",
                color="#1B4F72" if item["es_wl"] else ("#7F8C8D" if item["es_ref"] else "#2C3E50"),
                zorder=5,
            )

            ultimo_nivel[d] = (x, y)
            y_cursor -= 0.92
        y_cursor -= 0.75

    ax.set_xlim(-0.3, 19.6)
    ax.set_ylim(y_cursor + 0.2, total_filas * 0.95 + 1.1)
    ax.axis("off")

    fig.suptitle(
        "Árbol Jerárquico de Dependencias Condicionales (Padre → Hijo)",
        fontsize=14.5, fontweight="bold", color="#1A252F", y=0.975,
    )
    ax.set_title(
        "Despliegue por nodo raíz con la distribución condicional P(Nodo | Padres) gobernada por cada arco  (* = Whitelist obligatoria; línea punteada = enlace secundario de nodo con 2 padres)",
        fontsize=9.2, color="#566573", pad=6,
    )

    plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.03)
    plt.savefig(ruta_salida, dpi=300)
    plt.close(fig)
    return ruta_salida


def imprimir_arbol_consola(grafo, flechas, obligatorias, modelo):
    """Imprime en consola el árbol jerárquico Padre -> Hijo con P(1) y S(%)."""
    marginales = _calcular_marginales(modelo, grafo.nodes())
    fuerza_mapa = {(a, b): f for a, b, f in flechas}
    wl_set = set(obligatorias)

    raices = sorted(
        [n for n in grafo.nodes() if grafo.in_degree(n) == 0 and grafo.out_degree(n) > 0],
        key=lambda r: -grafo.out_degree(r),
    )

    print("\nÁrbol jerárquico de dependencias (Padre -> Hijo):")
    for raiz in raices:
        p_r = f"P(1)={marginales[raiz]*100:.1f}%" if raiz in marginales else ""
        print(f"  ● {raiz} [Raíz | {p_r}]")
        expandidos = {raiz}

        def _rec(nodo, prefijo):
            hijos = sorted(
                list(grafo.successors(nodo)),
                key=lambda c: (-grafo.out_degree(c), -fuerza_mapa.get((nodo, c), 0.0), c),
            )
            for idx, h in enumerate(hijos):
                ultimo = idx == len(hijos) - 1
                rama = "└── " if ultimo else "├── "
                sig_pref = prefijo + ("    " if ultimo else "│   ")
                st = fuerza_mapa.get((nodo, h), 0.0) * 100
                wl_txt = ", Whitelist" if (nodo, h) in wl_set else ""
                padres_all = sorted(list(grafo.predecessors(h)))
                if h in expandidos:
                    print(f"{prefijo}{rama}{h} [S={st:.1f}%{wl_txt} | ref. 2 padres: {', '.join(padres_all)}]")
                else:
                    expandidos.add(h)
                    p_h = f", P(1)={marginales[h]*100:.1f}%" if h in marginales else ""
                    print(f"{prefijo}{rama}{h} [S={st:.1f}%{wl_txt}{p_h} | P({h} | {', '.join(padres_all)})]")
                    _rec(h, sig_pref)

        _rec(raiz, "    ")
