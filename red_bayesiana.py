# =============================================================
#  Red bayesiana para fibrosis pulmonar
#  Proyecto 2 - Probabilidad y Estadística (MOCA)
#  Equipo: Max Rivera, José Gallardo, Gerardo Bustos
#
#  Cómo correrlo:   python red_bayesiana.py
#  Sin teclado:     python red_bayesiana.py --sin-interactivo
#  Necesita:        pip install -r requirements.txt
#
#  Pasos del programa:
#   1. Leer los datos del Excel (conservando celdas vacías)
#   2. Reglas de dirección (flechas prohibidas y obligatorias)
#   3. Bootstrap: correr Hill-Climbing + BIC 200 veces
#   4. Red final: consenso, raíces, hubs y árbol Padre -> Hijo
#   5. Tablas de probabilidad (CPT) con corrección de Laplace
#   6. Ganancia de información (Información Mutua: pares vs moda)
#   7. Preguntas a la red (inferencia exacta con Bayes)
#   8. Validación cruzada integral:
#        - panal (ROC-AUC, PR-AUC, Brier Score y 3 cortes)
#        - Grupo_Severidad "a ciegas" sin DiagPrevio (5A y ablación 5B)
#   9. Exportar resultados JSON y gráficos (DAG y Árbol, 300 DPI)
#  10. Preguntas propias interactivas (opcional)
# =============================================================

import os
import sys
import json
import math
import argparse
import warnings
import itertools

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import networkx as nx

from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    mutual_info_score,
    confusion_matrix,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve,
)

from pgmpy.estimators import HillClimbSearch, BayesianEstimator
from pgmpy.inference import VariableElimination
try:
    from pgmpy.models import DiscreteBayesianNetwork as RedBayesiana
except ImportError:
    from pgmpy.models import BayesianNetwork as RedBayesiana
try:
    from pgmpy.estimators import ExpertKnowledge
except ImportError:
    from pgmpy.causal_discovery import ExpertKnowledge

CARPETA = os.path.dirname(os.path.abspath(__file__))
if CARPETA not in sys.path:
    sys.path.insert(0, CARPETA)

from graficos import dibujar_grafo_dag, dibujar_arbol_relaciones, imprimir_arbol_consola

# ---------------- Configuración principal ----------------
ARCHIVO = "DatosPacientesAR_B.xlsx"
REPETICIONES = 200
UMBRAL = 0.50
GUARDADO = "repeticiones_bootstrap.json"
SALIDA_JSON = "resultados_analisis.json"

NIVEL = {
    "sexo": 0,
    "Fuma": 1, "HumoL": 1, "aves": 1, "Ag aviario": 1, "DiagPrevio": 1, "TratPrevio": 1,
    "disnea": 2, "tos": 2, "dolor toracico": 2, "hemoptisis": 2, "fiebre": 2, "hipocratismo": 2,
    "DerrameP": 3, "HRTC vidrio": 3, "reticular basal": 3, "bronquiectasias": 3, "panal": 3,
    "micronodulos": 3, "mosaico": 3, "consolidacion": 3, "enfisema": 3, "BIOPSIA P": 3,
    "Grupo_Severidad": 3,
}

OBLIGATORIAS = [("reticular basal", "panal"), ("bronquiectasias", "panal")]

CONJUNTO_A = [
    "Fuma", "HumoL", "aves", "Ag aviario",
    "tos", "dolor toracico", "hemoptisis", "hipocratismo",
]
CONJUNTO_B = [
    "disnea", "tos", "dolor toracico", "hemoptisis", "fiebre", "hipocratismo",
    "reticular basal", "bronquiectasias", "HRTC vidrio",
]
CONJUNTO_AB = sorted(list(set(CONJUNTO_A + CONJUNTO_B)))


# ---------------- Funciones auxiliares limpias ----------------
def cargar_datos():
    """Lee el Excel conservando las celdas vacías como NA/NaN (sin imputar)."""
    df_crudo = pd.read_excel(os.path.join(CARPETA, ARCHIVO))
    df_crudo["Grupo_Severidad"] = [1 if str(x).startswith("D") else 2 for x in df_crudo["ID"]]
    df_num = df_crudo.drop(columns=["ID"]).copy()
    datos_cat = df_num.astype("Int64").astype("category")
    columnas = list(datos_cat.columns)
    opciones = {c: [int(v) for v in datos_cat[c].cat.categories] for c in columnas}
    return df_num, datos_cat, columnas, opciones


def construir_prohibidas(columnas):
    """Genera las flechas prohibidas por orden temporal (y ninguna hacia sexo)."""
    prohibidas = []
    for a in columnas:
        for b in columnas:
            if a != b and (NIVEL[a] > NIVEL[b] or b == "sexo"):
                prohibidas.append((a, b))
    return sorted(list(set(prohibidas)))


def obtener_repeticiones(datos_cat, prohibidas, forzar_recalculo=False):
    """Carga las 200 repeticiones bootstrap guardadas o las calcula desde cero."""
    ruta_guardado = os.path.join(CARPETA, GUARDADO)
    if os.path.exists(ruta_guardado) and not forzar_recalculo:
        with open(ruta_guardado, "r", encoding="utf-8") as f:
            return [[tuple(fl) for fl in rep] for rep in json.load(f)], True

    reglas = ExpertKnowledge(forbidden_edges=prohibidas, required_edges=OBLIGATORIAS)
    repeticiones = []
    for i in range(REPETICIONES):
        muestra = datos_cat.sample(n=len(datos_cat), replace=True, random_state=i)
        busqueda = HillClimbSearch(muestra)
        red = busqueda.estimate(
            scoring_method="bic-d",
            max_indegree=3,
            expert_knowledge=reglas,
            tabu_length=10,
            max_iter=500,
            show_progress=False,
        )
        repeticiones.append(list(red.edges()))
        if (i + 1) % 20 == 0:
            print(f"   {i + 1} de {REPETICIONES}")
    with open(ruta_guardado, "w", encoding="utf-8") as f:
        json.dump(repeticiones, f)
    return repeticiones, False


def construir_consenso(repeticiones, umbral=UMBRAL):
    """Calcula fuerza y dirección de cada par y construye el DAG consenso."""
    conteo_par = {}
    conteo_flecha = {}
    for rep in repeticiones:
        for a, b in rep:
            par = tuple(sorted([a, b]))
            conteo_par[par] = conteo_par.get(par, 0) + 1
            conteo_flecha[(a, b)] = conteo_flecha.get((a, b), 0) + 1

    flechas = []
    detalles = []
    for (a, b), veces in conteo_par.items():
        ab = conteo_flecha.get((a, b), 0)
        ba = conteo_flecha.get((b, a), 0)
        origen, destino = (a, b) if ab >= ba else (b, a)
        fuerza = veces / len(repeticiones)
        direccion = max(ab, ba) / veces
        if (fuerza >= umbral and direccion > 0.5) or (origen, destino) in OBLIGATORIAS:
            flechas.append((origen, destino, fuerza))
            detalles.append({
                "origen": origen,
                "destino": destino,
                "fuerza": float(fuerza),
                "direccion": float(direccion),
                "whitelist": (origen, destino) in OBLIGATORIAS,
            })

    flechas.sort(key=lambda x: (-x[2], x[0], x[1]))
    detalles.sort(key=lambda x: (-x["fuerza"], x["origen"], x["destino"]))
    grafo = nx.DiGraph([(a, b) for a, b, _ in flechas])
    assert nx.is_directed_acyclic_graph(grafo), "¡Error: el grafo consenso contiene ciclos!"
    return grafo, flechas, detalles


def construir_modelo(tabla_cat, arcos, columnas, opciones):
    """Ajusta las tablas de probabilidad (CPT) con suavizado de Laplace y state_names explícitos."""
    modelo = RedBayesiana(arcos)
    modelo.add_nodes_from(columnas)
    estimador = BayesianEstimator(modelo, tabla_cat, state_names=opciones)
    for cpd in estimador.get_parameters(prior_type="dirichlet", pseudo_counts=1):
        modelo.add_cpds(cpd)
    return modelo


def _ic95_auc(y_real, y_prob, n_boot=1000, semilla=42):
    rng = np.random.RandomState(semilla)
    aucs = []
    n = len(y_real)
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(y_real[idx])) > 1:
            aucs.append(roc_auc_score(y_real[idx], y_prob[idx]))
    bajo, alto = np.percentile(aucs, [2.5, 97.5])
    return [float(bajo), float(alto)]


def _metricas_en_corte(y_real, y_prob, corte):
    y_pred = (y_prob >= corte).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_real, y_pred, labels=[0, 1]).ravel()
    return {
        "umbral": float(corte),
        "matriz": {"VP": int(vp), "FP": int(fp), "VN": int(vn), "FN": int(fn)},
        "exactitud": float(accuracy_score(y_real, y_pred)),
        "sensibilidad": float(recall_score(y_real, y_pred, zero_division=0)),
        "especificidad": float(vn / (vn + fp) if (vn + fp) > 0 else 0.0),
        "precision": float(precision_score(y_real, y_pred, zero_division=0)),
        "f1": float(f1_score(y_real, y_pred, zero_division=0)),
    }


def _comparar_cortes(y_real, y_prob):
    fpr, tpr, umbrales_roc = roc_curve(y_real, y_prob)
    j = tpr - fpr
    finitos = np.where(np.isfinite(umbrales_roc))[0]
    corte_youden = float(umbrales_roc[finitos[np.argmax(j[finitos])]])

    candidatos = np.unique(np.concatenate([y_prob, [0.50]]))
    mejor_f1, corte_f1 = -1.0, 0.50
    for c in candidatos:
        sc = f1_score(y_real, (y_prob >= c).astype(int), zero_division=0)
        if sc > mejor_f1 or (math.isclose(sc, mejor_f1) and abs(c - 0.50) < abs(corte_f1 - 0.50)):
            mejor_f1, corte_f1 = sc, float(c)

    return {
        "youden": _metricas_en_corte(y_real, y_prob, corte_youden),
        "corte_050": _metricas_en_corte(y_real, y_prob, 0.50),
        "f1_optimo": _metricas_en_corte(y_real, y_prob, corte_f1),
    }


def calcular_informacion_mutua(df_num, columnas):
    """Calcula Información Mutua en nats y bits: pares observados sin imputar vs imputación por moda."""
    ln2 = math.log(2.0)
    predictoras = [c for c in columnas if c not in ["Grupo_Severidad", "panal"]]

    # Copia local temporal SOLO para columna comparativa con imputación por moda
    imputador = SimpleImputer(strategy="most_frequent")
    x_imp = pd.DataFrame(imputador.fit_transform(df_num[predictoras]), columns=predictoras, index=df_num.index)

    mi_sev_moda = mutual_info_classif(x_imp, df_num["Grupo_Severidad"], discrete_features=True, random_state=42)
    idx_panal = df_num["panal"].dropna().index
    mi_pan_moda = mutual_info_classif(
        x_imp.loc[idx_panal], df_num.loc[idx_panal, "panal"], discrete_features=True, random_state=42
    )

    filas = []
    for i, var in enumerate(predictoras):
        m_sev = df_num[var].notna() & df_num["Grupo_Severidad"].notna()
        mi_s = float(mutual_info_score(df_num.loc[m_sev, var], df_num.loc[m_sev, "Grupo_Severidad"]))

        m_pan = df_num[var].notna() & df_num["panal"].notna()
        mi_p = float(mutual_info_score(df_num.loc[m_pan, var], df_num.loc[m_pan, "panal"]))

        filas.append({
            "variable": var,
            "nivel": int(NIVEL[var]),
            "n_sev": int(m_sev.sum()),
            "mi_sev_nats": mi_s,
            "mi_sev_bits": mi_s / ln2,
            "mi_sev_moda_nats": float(mi_sev_moda[i]),
            "n_panal": int(m_pan.sum()),
            "mi_panal_nats": mi_p,
            "mi_panal_bits": mi_p / ln2,
            "mi_panal_moda_nats": float(mi_pan_moda[i]),
        })

    cruce_nats = float(mutual_info_score(df_num.loc[idx_panal, "panal"], df_num.loc[idx_panal, "Grupo_Severidad"]))
    return {
        "ranking_severidad": sorted(filas, key=lambda r: r["mi_sev_nats"], reverse=True),
        "ranking_panal": sorted(filas, key=lambda r: r["mi_panal_nats"], reverse=True),
        "cruce_panal_severidad": {
            "n_validos": int(len(idx_panal)),
            "nats": cruce_nats,
            "bits": cruce_nats / ln2,
        },
    }


def analizar_topologia(grafo, columnas):
    """Clasifica nodos raíz causales activos, variables aisladas y hubs de salida."""
    g_completo = nx.DiGraph()
    g_completo.add_nodes_from(columnas)
    g_completo.add_edges_from(grafo.edges())

    in_deg = dict(g_completo.in_degree())
    out_deg = dict(g_completo.out_degree())

    raices_activas = sorted([n for n in columnas if in_deg[n] == 0 and out_deg[n] > 0])
    aislados = sorted([n for n in columnas if in_deg[n] == 0 and out_deg[n] == 0])
    hubs = [
        {
            "nodo": n,
            "nivel": int(NIVEL[n]),
            "in_degree": int(in_deg[n]),
            "out_degree": int(out_deg[n]),
            "hijos": sorted(list(g_completo.successors(n))),
        }
        for n, d in sorted(out_deg.items(), key=lambda x: (-x[1], x[0]))
        if d > 0
    ]
    return {
        "nodos_conectados": int(grafo.number_of_nodes()),
        "num_flechas": int(grafo.number_of_edges()),
        "raices_activas": raices_activas,
        "aislados": aislados,
        "hubs_salida": hubs,
    }


def evaluar_panal_integral(df_num, datos_cat, arcos, columnas, opciones, modelo_global):
    """Evalúa panal (N=62) en 10-Fold y 5-Fold CV (ROC-AUC, PR-AUC, Brier y 3 cortes) + in-sample."""
    con_dato = datos_cat[datos_cat["panal"].notna()].copy().reset_index(drop=True)
    y_real = np.array([1 if v == 1 else 0 for v in con_dato["panal"]], dtype=int)
    prevalencia = float(np.mean(y_real))
    brier_nulo = float(prevalencia * (1.0 - prevalencia))

    def _correr_cv(k):
        y_prob = np.zeros(len(con_dato))
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
        for tr, te in skf.split(con_dato, y_real):
            m_fold = construir_modelo(con_dato.iloc[tr], arcos, columnas, opciones)
            motor_f = VariableElimination(m_fold)
            for idx in te:
                fila = con_dato.iloc[idx]
                ev = {c: int(fila[c]) for c in columnas if c != "panal" and pd.notna(fila[c])}
                r = motor_f.query(["panal"], evidence=ev, show_progress=False)
                y_prob[idx] = float(r.values[r.state_names["panal"].index(1)])
        return {
            "k_folds": k,
            "roc_auc": float(roc_auc_score(y_real, y_prob)),
            "roc_auc_ic95": _ic95_auc(y_real, y_prob),
            "pr_auc": float(average_precision_score(y_real, y_prob)),
            "brier_score": float(brier_score_loss(y_real, y_prob)),
            "cortes": _comparar_cortes(y_real, y_prob),
        }

    cv10 = _correr_cv(10)
    cv5 = _correr_cv(5)

    # Referencia in-sample y diagnóstico de los 4 estratos parentales
    motor_g = VariableElimination(modelo_global)
    y_prob_in = np.zeros(len(con_dato))
    for i in range(len(con_dato)):
        fila = con_dato.iloc[i]
        ev = {c: int(fila[c]) for c in columnas if c != "panal" and pd.notna(fila[c])}
        r = motor_g.query(["panal"], evidence=ev, show_progress=False)
        y_prob_in[i] = float(r.values[r.state_names["panal"].index(1)])

    sub = df_num[["bronquiectasias", "reticular basal", "panal"]].dropna()
    estratos = []
    for br in [1, 2]:
        for rt in [1, 2]:
            celda = sub[(sub["bronquiectasias"] == br) & (sub["reticular basal"] == rt)]
            n_c = int(len(celda))
            n_pos = int((celda["panal"] == 1).sum())
            r = motor_g.query(["panal"], evidence={"bronquiectasias": br, "reticular basal": rt}, show_progress=False)
            estratos.append({
                "bronquiectasias": br,
                "reticular_basal": rt,
                "n": n_c,
                "positivos": n_pos,
                "tasa_empirica": float(n_pos / n_c) if n_c else 0.0,
                "prob_laplace": float(r.values[r.state_names["panal"].index(1)]),
            })

    return {
        "n_evaluados": int(len(con_dato)),
        "positivos": int(np.sum(y_real)),
        "negativos": int(len(y_real) - np.sum(y_real)),
        "prevalencia_base": prevalencia,
        "brier_nulo": brier_nulo,
        "cv_10fold": cv10,
        "cv_5fold": cv5,
        "insample": {
            "roc_auc": float(roc_auc_score(y_real, y_prob_in)),
            "pr_auc": float(average_precision_score(y_real, y_prob_in)),
            "brier_score": float(brier_score_loss(y_real, y_prob_in)),
        },
        "estratos_cpt": estratos,
    }


def evaluar_severidad_a_ciegas(datos_cat, arcos, columnas, opciones):
    """Experimento 'a ciegas' de Grupo_Severidad en 5-Fold CV: 5A (DAG fijo) y 5B (ablación estructural)."""
    y_real = np.array([1 if v == 1 else 0 for v in datos_cat["Grupo_Severidad"]], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def _eval_congelado(vars_ev):
        y_prob = np.zeros(len(datos_cat))
        for tr, te in skf.split(datos_cat, y_real):
            m_fold = construir_modelo(datos_cat.iloc[tr], arcos, columnas, opciones)
            motor_f = VariableElimination(m_fold)
            for idx in te:
                fila = datos_cat.iloc[idx]
                ev = {c: int(fila[c]) for c in vars_ev if pd.notna(fila[c])}
                r = motor_f.query(["Grupo_Severidad"], evidence=ev, show_progress=False) if ev else motor_f.query(["Grupo_Severidad"], show_progress=False)
                y_prob[idx] = float(r.values[r.state_names["Grupo_Severidad"].index(1)])
        return {
            "roc_auc": float(roc_auc_score(y_real, y_prob)),
            "roc_auc_ic95": _ic95_auc(y_real, y_prob),
            "metricas_050": _metricas_en_corte(y_real, y_prob, 0.50),
        }

    escenarios_5a = {
        "con_diagprevio_referencia": [c for c in columnas if c != "Grupo_Severidad"],
        "sin_diagprevio_con_tratprevio": [c for c in columnas if c not in ["Grupo_Severidad", "DiagPrevio"]],
        "conjunto_A_clinica_exposiciones": CONJUNTO_A,
        "conjunto_B_clinica_hrct": CONJUNTO_B,
        "conjunto_AB_combinado": CONJUNTO_AB,
        "sin_diagprevio_ni_tratprevio": [c for c in columnas if c not in ["Grupo_Severidad", "DiagPrevio", "TratPrevio"]],
    }
    res_5a = {k: _eval_congelado(v) for k, v in escenarios_5a.items()}

    # Sub-experimento 5B: Ablación estructural (re-aprender sin DiagPrevio ni TratPrevio dentro de cada fold)
    sub_cols = [c for c in columnas if c not in ["DiagPrevio", "TratPrevio"]]
    sub_opc = {c: opciones[c] for c in sub_cols}
    prohib_aux = construir_prohibidas(sub_cols)
    ek_aux = ExpertKnowledge(forbidden_edges=prohib_aux, required_edges=OBLIGATORIAS)

    red_aux_global = HillClimbSearch(datos_cat[sub_cols]).estimate(
        scoring_method="bic-d", max_indegree=3, expert_knowledge=ek_aux,
        tabu_length=10, max_iter=500, show_progress=False,
    )
    padres_global_aux = sorted(list(red_aux_global.get_parents("Grupo_Severidad")))

    conjuntos_5b = {
        "conjunto_A": [c for c in CONJUNTO_A if c in sub_cols],
        "conjunto_B": [c for c in CONJUNTO_B if c in sub_cols],
        "todas_clinicas_sin_admin": [c for c in sub_cols if c != "Grupo_Severidad"],
    }
    probs_5b = {k: np.zeros(len(datos_cat)) for k in conjuntos_5b}
    padres_folds = []

    for tr, te in skf.split(datos_cat, y_real):
        tr_df = datos_cat.iloc[tr][sub_cols]
        red_f = HillClimbSearch(tr_df).estimate(
            scoring_method="bic-d", max_indegree=3, expert_knowledge=ek_aux,
            tabu_length=10, max_iter=500, show_progress=False,
        )
        padres_folds.append(sorted(list(red_f.get_parents("Grupo_Severidad"))))
        m_f = construir_modelo(tr_df, list(red_f.edges()), sub_cols, sub_opc)
        motor_f = VariableElimination(m_f)
        for nombre_set, vars_ev in conjuntos_5b.items():
            for idx in te:
                fila = datos_cat.iloc[idx]
                ev = {c: int(fila[c]) for c in vars_ev if pd.notna(fila[c])}
                r = motor_f.query(["Grupo_Severidad"], evidence=ev, show_progress=False) if ev else motor_f.query(["Grupo_Severidad"], show_progress=False)
                probs_5b[nombre_set][idx] = float(r.values[r.state_names["Grupo_Severidad"].index(1)])

    res_5b = {
        "padres_global_aux": padres_global_aux,
        "padres_por_fold": padres_folds,
        "metricas": {
            k: {
                "roc_auc": float(roc_auc_score(y_real, p)),
                "roc_auc_ic95": _ic95_auc(y_real, p),
                "metricas_050": _metricas_en_corte(y_real, p, 0.50),
            }
            for k, p in probs_5b.items()
        },
    }
    return {"subexperimento_5A": res_5a, "subexperimento_5B": res_5b}


def ejecutar_todo(sin_interactivo=False, forzar_bootstrap=False):
    # 1. Leer los datos
    df_num, datos_cat, columnas, opciones = cargar_datos()
    print("=" * 78)
    print("RED BAYESIANA - FIBROSIS PULMONAR (SOFTWARE SIMPLIFICADO)")
    print("=" * 78)
    print(f"Pacientes: {len(datos_cat)}   Variables: {len(columnas)}   Celdas vacías preservadas (NaN): {int(df_num.isna().sum().sum())}")

    # 2. Reglas de dirección
    prohibidas = construir_prohibidas(columnas)
    print(f"Flechas prohibidas: {len(prohibidas)}   Flechas obligatorias (Whitelist): {len(OBLIGATORIAS)}")

    # 3. Bootstrap
    repeticiones, desde_cache = obtener_repeticiones(datos_cat, prohibidas, forzar_recalculo=forzar_bootstrap)
    if desde_cache:
        print(f"Usando las {len(repeticiones)} repeticiones guardadas en '{GUARDADO}'.")

    # 4. Red final consenso y topología
    grafo, flechas, detalles_arcos = construir_consenso(repeticiones, umbral=UMBRAL)
    arcos = [(a, b) for a, b, _ in flechas]
    topologia = analizar_topologia(grafo, columnas)

    print(f"\nFlechas de la red final (fuerza >= {UMBRAL:.0%}): {len(flechas)}   Acíclica: {nx.is_directed_acyclic_graph(grafo)}")
    for d in detalles_arcos:
        etq = " [Whitelist]" if d["whitelist"] else ""
        print(f"   {d['origen']:16s} -> {d['destino']:16s}  S={d['fuerza']:5.1%}  D={d['direccion']:5.1%}{etq}")

    print(f"\nNodos raíz causales activos (In=0, Out>0): {topologia['raices_activas']}")
    print(f"Variables basales independientes (In=0, Out=0): {topologia['aislados']}")
    print("Hubs de salida principales:")
    for h in topologia["hubs_salida"][:4]:
        print(f"   {h['nodo']:16s} (Out={h['out_degree']}) -> {h['hijos']}")

    # 5. Tablas de probabilidad (CPT)
    modelo = construir_modelo(datos_cat, arcos, columnas, opciones)
    cpts_ok = bool(modelo.check_model()) and all(
        np.allclose(np.sum(cpd.get_values(), axis=0), 1.0) for cpd in modelo.get_cpds()
    )
    assert cpts_ok, "Error en la normalización de las CPTs."

    imprimir_arbol_consola(grafo, flechas, OBLIGATORIAS, modelo)

    print("\nTabla de probabilidad condicional de 'panal' dados sus padres:")
    print(modelo.get_cpds("panal"))

    # 6. Ganancia de información (Mutual Information)
    mi_res = calcular_informacion_mutua(df_num, columnas)
    print("\n" + "=" * 78)
    print("RANKING DE INFORMACIÓN MUTUA (PARES OBSERVADOS SIN IMPUTAR VS MODA)")
    print("=" * 78)
    print(f"{'Variable':<17} | {'MI Sev (nats/bits)':<19} | {'Moda Sev':<8} | {'MI Panal (nats/bits)':<19}")
    print("-" * 78)
    for r in mi_res["ranking_severidad"][:10]:
        print(
            f"{r['variable']:<17} | {r['mi_sev_nats']:.4f} / {r['mi_sev_bits']:.4f}     | "
            f"{r['mi_sev_moda_nats']:.4f}   | {r['mi_panal_nats']:.4f} / {r['mi_panal_bits']:.4f}"
        )
    cr = mi_res["cruce_panal_severidad"]
    print(f"Cruce mutuo panal <-> Grupo_Severidad (N={cr['n_validos']}): {cr['nats']:.4f} nats ({cr['bits']:.4f} bits)")

    # 7. Preguntas a la red (What-If)
    motor = VariableElimination(modelo)

    def prob_si(variable, evidencia):
        r = motor.query([variable], evidence=evidencia, show_progress=False)
        return float(r.values[r.state_names[variable].index(1)])

    base = prob_si("panal", {})
    preguntas = [
        ("Marginal base (sin evidencia)", {}),
        ("Bajo riesgo (Fuma=2, HumoL=2, aves=2, tos=2)", {"Fuma": 2, "HumoL": 2, "aves": 2, "tos": 2}),
        ("Exposición ambiental (Fuma=1, HumoL=1, Ag aviario=1)", {"Fuma": 1, "HumoL": 1, "Ag aviario": 1}),
        ("Sintomático con reticulación (tos=1, reticular basal=1)", {"tos": 1, "reticular basal": 1}),
        ("Severidad avanzada (Fuma=1, bronquiectasias=1, BIOPSIA P=1)", {"Fuma": 1, "bronquiectasias": 1, "BIOPSIA P": 1}),
        ("Fibrosis establecida (reticular basal=1, bronquiectasias=1)", {"reticular basal": 1, "bronquiectasias": 1}),
        ("Ausencia de daño HRCT (reticular basal=2, bronquiectasias=2)", {"reticular basal": 2, "bronquiectasias": 2}),
    ]
    whatif_res = []
    print("\n" + "=" * 78)
    print(f"INFERENCIA EXACTA WHAT-IF  [Base P(panal = sí) = {base:.2%}]")
    print("=" * 78)
    for texto, ev in preguntas:
        p = prob_si("panal", ev)
        rr = p / base
        whatif_res.append({"escenario": texto, "evidencia": ev, "p_panal_1": p, "rr": rr})
        print(f"   {texto:61s} {p:6.2%}  (RR={rr:.2f}x)")

    # 8. Validación cruzada integral (panal + Grupo_Severidad a ciegas)
    panal_res = evaluar_panal_integral(df_num, datos_cat, arcos, columnas, opciones, modelo)
    sev_res = evaluar_severidad_a_ciegas(datos_cat, arcos, columnas, opciones)

    c10 = panal_res["cv_10fold"]
    print("\n" + "=" * 78)
    print(f"VALIDACIÓN PROBABILÍSTICA INTEGRAL DE 'panal' (N = {panal_res['n_evaluados']})")
    print("=" * 78)
    print(
        f"10-Fold CV: ROC-AUC={c10['roc_auc']:.4f} [{c10['roc_auc_ic95'][0]:.4f}, {c10['roc_auc_ic95'][1]:.4f}] | "
        f"PR-AUC={c10['pr_auc']:.4f} (base={panal_res['prevalencia_base']:.4f}) | "
        f"Brier={c10['brier_score']:.4f} (nulo={panal_res['brier_nulo']:.4f})"
    )
    print(
        f"In-sample : ROC-AUC={panal_res['insample']['roc_auc']:.4f} | "
        f"PR-AUC={panal_res['insample']['pr_auc']:.4f} | Brier={panal_res['insample']['brier_score']:.4f}"
    )
    for nombre_c, lbl_c in [("youden", "Youden"), ("corte_050", "Corte 0.50"), ("f1_optimo", "F1-Óptimo")]:
        mc = c10["cortes"][nombre_c]
        print(
            f"   {lbl_c:<11s} (th={mc['umbral']:.4f}): Acc={mc['exactitud']:.1%}  "
            f"Sens={mc['sensibilidad']:.1%}  Spec={mc['especificidad']:.1%}  F1={mc['f1']:.4f}"
        )

    print("\n" + "=" * 78)
    print("EXPERIMENTO 'A CIEGAS' DE Grupo_Severidad (SIN DiagPrevio — 5-FOLD CV)")
    print("=" * 78)
    for nombre, sc in sev_res["subexperimento_5A"].items():
        m = sc["metricas_050"]
        print(
            f"   [5A] {nombre:<32s} AUC={sc['roc_auc']:.4f} | "
            f"Acc={m['exactitud']:.1%}  Sens={m['sensibilidad']:.1%}  Spec={m['especificidad']:.1%}"
        )
    print(f"   [5B Ablación sin DiagPrevio/TratPrevio] Padres global: {sev_res['subexperimento_5B']['padres_global_aux']}")
    for nombre, sc in sev_res["subexperimento_5B"]["metricas"].items():
        m = sc["metricas_050"]
        print(
            f"   [5B] {nombre:<32s} AUC={sc['roc_auc']:.4f} | "
            f"Acc={m['exactitud']:.1%}  Sens={m['sensibilidad']:.1%}  Spec={m['especificidad']:.1%}"
        )

    # 9. Exportar gráficos científicos (300 DPI) y reporte JSON
    ruta_dag = dibujar_grafo_dag(
        grafo, flechas, OBLIGATORIAS, NIVEL, columnas, modelo,
        os.path.join(CARPETA, "red_final.png"),
    )
    ruta_arbol = dibujar_arbol_relaciones(
        grafo, flechas, OBLIGATORIAS, NIVEL, modelo,
        os.path.join(CARPETA, "arbol_relaciones.png"),
    )

    estabilidad = {
        "n_pacientes": int(len(datos_cat)),
        "n_variables": int(len(columnas)),
        "celdas_vacias_preservadas": int(df_num.isna().sum().sum()),
        "grafo_aciclico": True,
        "num_flechas": int(len(flechas)),
        "max_indegree": int(max(dict(grafo.in_degree()).values())),
        "cpts_normalizadas": cpts_ok,
    }

    reporte = {
        "arcos_consenso": detalles_arcos,
        "bloque_1_informacion_mutua": mi_res,
        "bloque_2_topologia": topologia,
        "bloque_3_severidad_a_ciegas": sev_res,
        "bloque_4_evaluacion_panal": panal_res,
        "whatif": whatif_res,
        "bloque_5_estabilidad": estabilidad,
    }
    ruta_json = os.path.join(CARPETA, SALIDA_JSON)
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)

    print("\nArchivos generados:")
    print(f"   - Grafo DAG (300 DPI) : {os.path.basename(ruta_dag)}")
    print(f"   - Árbol Padre -> Hijo : {os.path.basename(ruta_arbol)}")
    print(f"   - Resultados JSON     : {os.path.basename(ruta_json)}")

    # 10. Preguntas propias (opcional)
    if sin_interactivo:
        return reporte

    print("\n" + "=" * 78)
    print("Puedes preguntar la probabilidad de 'panal' para un paciente.")
    print("Escribe variable=valor separados por coma. Ejemplo:  tos=1, reticular basal=1")
    print("(1 = sí, 2 = no). Deja vacío y da Enter para salir.")
    print("=" * 78)
    while True:
        try:
            texto = input("\nPaciente: ").strip()
        except EOFError:
            break
        if texto == "":
            break
        evidencia = {}
        for parte in texto.split(","):
            if "=" in parte:
                nombre, valor = parte.split("=", 1)
                nombre = nombre.strip()
                if nombre in columnas:
                    evidencia[nombre] = int(valor)
                else:
                    print(f"   No conozco la variable '{nombre}'")
        try:
            p = prob_si("panal", evidencia)
            print(f"   P(panal = sí) = {p:.1%}   (base: {base:.1%}, RR: {p / base:.2f}x)")
        except Exception:
            print("   No se pudo calcular: revisa que los valores sean 1 o 2.")
    return reporte


def main():
    parser = argparse.ArgumentParser(description="Red Bayesiana para Fibrosis Pulmonar (MOCA)")
    parser.add_argument("--sin-interactivo", action="store_true", help="Finaliza sin esperar preguntas por teclado")
    parser.add_argument("--recalcular-bootstrap", action="store_true", help="Vuelve a correr las 200 repeticiones bootstrap")
    args = parser.parse_args()
    ejecutar_todo(sin_interactivo=args.sin_interactivo, forzar_bootstrap=args.recalcular_bootstrap)


if __name__ == "__main__":
    main()
