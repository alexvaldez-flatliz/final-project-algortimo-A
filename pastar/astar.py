"""A* secuencial (baseline T1) y Batch A* paralelo (memoria compartida, Numba/OpenMP).

Se implementan tres algoritmos:

1. astar_seq_kernel      A* clásico (un nodo por iteración). Es T1 para el speedup absoluto.

2. batch_astar_kernel    Batch A* con OPEN DISTRIBUIDA (versión propuesta, escalable).
   OPEN se reparte en P heaps indexados. Cada vértice v tiene un único dueño
   owner[v] (hash por bloques). Solo el dueño escribe g[v], padre[v],
   cerrado[v] y su entrada en OPEN: no hay locks ni atómicos. Cada ronda:

     [serial]   Fase 1a  f_min = min de los topes; si g[t] <= f_min -> óptimo.
     [región A] Fase 1b  cada hilo extrae hasta m nodos de SU heap (k = m·P)
                Fase 2   expansión; cada candidato (v, g', u) va al buzón
                         ob[hilo, owner(v)] (= cand[i][j] agrupado por destino)
     [región B] Fase 3   el dueño reduce sus candidatos al mínimo g
                         (OrdenarPorDestino + MínimoPorG en O(n), sin ordenar),
                         actualiza g/padre, reabre, marca M[v]
                Fase 4   Compactar(M) y ActualizarOPEN sobre su propio heap

   Con adapt=True el tamaño de lote por hilo m se ajusta en cada ronda según el
   desperdicio estimado de la ronda anterior (controlador multiplicativo):
       desperdicio = reaperturas + expansiones fuera de orden, donde un nodo del lote
       está fuera de orden si su f supera al f_min de la ronda siguiente + ooo_tol
       (A* secuencial expande en orden no decreciente de f)
       desperdicio/expansiones > rho_hi  ->  m <- max(m_min, m/2)
       desperdicio/expansiones < rho_lo  ->  m <- min(m_max, m·5/4)
   Así se equilibran el costo de sincronización (m chico, muchas rondas) y el
   sobrecosto de búsqueda (m grande, muchas reaperturas).

3. batch_global_kernel   Batch A* con OPEN GLOBAL ÚNICA, fiel al PRAM del informe
   (ExtraerMinK exacto y ActualizarOPEN seriales). Sirve para mostrar
   experimentalmente el límite de Amdahl.

La optimalidad se conserva por la condición de parada g[t] <= f_min y la
reapertura de nodos. Podas seguras: no se generan candidatos con g' >= g[v] ni
con g' + h(v) >= g[t], y no se extraen nodos con f >= g[t].
"""
import numpy as np
from numba import njit, prange

from .graph import heuristic
from .heap import heap_pop, heap_push_or_decrease
from .timing import rdtsc

INF = np.inf

# Columnas de las estadísticas por hilo (filas acolchadas a 128 bytes: sin false sharing).
S_EXPANDED, S_BUSY_A, S_BUSY_B, S_GENERATED, S_IMPROVED, S_REOPENED, S_PUSHED, S_OOO = range(8)
STAT_W = 16
# Estadísticas globales.
G_ROUNDS, G_WALL_A, G_WALL_B, G_SERIAL, G_INIT, G_SEARCH, G_MSUM, G_SERIAL_UPD = range(8)
GSTAT_W = 8


# --------------------------------------------------------------------------- #
# A* secuencial
# --------------------------------------------------------------------------- #
@njit(cache=True)
def astar_seq_kernel(indptr, indices, weights, xs, ys, htype, src, dst,
                     g, parent, closed, fval, pos, heap, hsize, stats, trace, tick, tpar):
    V = indptr.shape[0] - 1
    c0 = rdtsc()
    for v in range(V):
        g[v] = INF
        parent[v] = -1
        closed[v] = 0
        pos[v] = -1
    hsize[0, 0] = 0
    tx = xs[dst]
    ty = ys[dst]
    c1 = rdtsc()

    g[src] = 0.0
    fval[src] = heuristic(src, htype, xs, ys, tx, ty)
    heap_push_or_decrease(heap, 0, hsize, pos, src, fval, g)
    expanded = 0
    reopened = 0
    pushed = 1
    generated = 0
    while hsize[0, 0] > 0:
        u = heap_pop(heap, 0, hsize, pos, fval, g)
        if u == dst:
            break
        closed[u] = 1
        if trace:  # orden de expansión (solo para visualizar)
            tick[u] = expanded
            tpar[u] = parent[u]
        expanded += 1
        gu = g[u]
        for e in range(indptr[u], indptr[u + 1]):
            v = indices[e]
            nv = gu + weights[e]
            generated += 1
            if nv < g[v]:
                g[v] = nv
                parent[v] = u
                fval[v] = nv + heuristic(v, htype, xs, ys, tx, ty)
                if closed[v]:
                    closed[v] = 0
                    reopened += 1
                heap_push_or_decrease(heap, 0, hsize, pos, v, fval, g)
                pushed += 1
    c2 = rdtsc()
    stats[0] = expanded
    stats[1] = reopened
    stats[2] = generated
    stats[3] = pushed
    stats[4] = c1 - c0
    stats[5] = c2 - c1
    return g[dst]


# --------------------------------------------------------------------------- #
# Piezas comunes de los kernels por lotes
# --------------------------------------------------------------------------- #
@njit(parallel=True)
def _init_state(V, P, g, parent, closed, pos, mark, hsize, ob_n, tstats, gstats):
    for v in prange(V):
        g[v] = INF
        parent[v] = -1
        closed[v] = 0
        pos[v] = -1
        mark[v] = 0
    for t in range(hsize.shape[0]):  # 1 fila (OPEN global) o P filas (distribuida)
        hsize[t, 0] = 0
    for t in range(P):
        for j in range(STAT_W):
            tstats[t, j] = 0
        for o in range(P):
            ob_n[t, o, 0] = 0
    for j in range(GSTAT_W):
        gstats[j] = 0


@njit(inline="always")
def _expand_into_mailboxes(t, cnt, sel, selg, indptr, indices, weights, xs, ys, htype,
                           tx, ty, gt, g, owner, ob_v, ob_g, ob_u, ob_n):
    """Fase 2: el hilo t expande sus `cnt` nodos; los candidatos van al buzón del dueño."""
    gen = 0
    for i in range(cnt):
        u = sel[t, i]
        gu = selg[t, i]
        for e in range(indptr[u], indptr[u + 1]):
            v = indices[e]
            nv = gu + weights[e]
            if nv >= g[v]:
                continue
            if nv + heuristic(v, htype, xs, ys, tx, ty) >= gt:
                continue
            o = owner[v]
            k = ob_n[t, o, 0]
            ob_v[t, o, k] = v
            ob_g[t, o, k] = nv
            ob_u[t, o, k] = u
            ob_n[t, o, 0] = k + 1
            gen += 1
    return gen


@njit(inline="always")
def _reduce_mailboxes(t, P, g, parent, mark, ob_v, ob_g, ob_u, ob_n, lbuf):
    """Fase 3: el dueño t reduce al mínimo los candidatos que recibió.

    Devuelve (|L|, mejoras). L = lista compacta de vértices modificados (M[v])."""
    nl = 0
    imp = 0
    for s in range(P):
        n = ob_n[s, t, 0]
        for i in range(n):
            v = ob_v[s, t, i]
            nv = ob_g[s, t, i]
            if nv < g[v]:
                g[v] = nv
                parent[v] = ob_u[s, t, i]
                imp += 1
                if mark[v] == 0:
                    mark[v] = 1
                    lbuf[t, nl] = v
                    nl += 1
        ob_n[s, t, 0] = 0
    return nl, imp


# --------------------------------------------------------------------------- #
# Batch A* con OPEN distribuida (+ lote adaptativo opcional)
# --------------------------------------------------------------------------- #
@njit(parallel=True, cache=True)
def batch_astar_kernel(indptr, indices, weights, xs, ys, htype, src, dst, P,
                       m0, m_min, m_max, adapt, signal, ooo_tol, rho_lo, rho_hi, owner,
                       g, parent, closed, fval, pos, mark, heap, hsize,
                       sel, selg, fsel, nsel, ob_v, ob_g, ob_u, ob_n, lbuf,
                       tstats, gstats, trace, tick, tthr, tpar):
    V = indptr.shape[0] - 1
    c_init = rdtsc()
    _init_state(V, P, g, parent, closed, pos, mark, hsize, ob_n, tstats, gstats)
    tx = xs[dst]
    ty = ys[dst]
    g[src] = 0.0
    fval[src] = heuristic(src, htype, xs, ys, tx, ty)
    heap_push_or_decrease(heap, owner[src], hsize, pos, src, fval, g)
    c_search = rdtsc()
    gstats[G_INIT] = c_search - c_init

    for t in range(P):
        nsel[t, 0] = 0
    m = m0
    prev_exp = 0
    prev_reo = 0
    prev_ooo = 0
    while True:
        # ---- Fase 1a (serial): parada y control del lote ---------------------
        c0 = rdtsc()
        fmin = INF
        for t in range(P):
            if hsize[t, 0] > 0:
                fv = fval[heap[t, 0]]
                if fv < fmin:
                    fmin = fv
        gt = g[dst]
        if gt <= fmin:  # óptimo (o, si ambos son inf, no existe camino)
            gstats[G_SERIAL] += rdtsc() - c0
            break
        if adapt:
            tot_exp = 0
            tot_reo = 0
            tot_ooo = 0
            for t in range(P):
                tot_exp += tstats[t, S_EXPANDED]
                tot_reo += tstats[t, S_REOPENED]
                tot_ooo += tstats[t, S_OOO]
            d_exp = tot_exp - prev_exp
            d_reo = tot_reo - prev_reo
            d_ooo = tot_ooo - prev_ooo
            prev_exp = tot_exp
            prev_reo = tot_reo
            prev_ooo = tot_ooo
            # desperdicio estimado: reaperturas (0), fuera de orden (1) o ambas (2)
            waste = d_reo if signal == 0 else (d_ooo if signal == 1 else d_reo + d_ooo)
            if d_exp > 0:
                if waste > rho_hi * d_exp:
                    m = max(m_min, m // 2)
                elif waste < rho_lo * d_exp:
                    m = min(m_max, m + max(1, m // 4))
        gstats[G_ROUNDS] += 1
        gstats[G_MSUM] += m
        c1 = rdtsc()

        # ---- Región A: Fase 1b (selección) + Fase 2 (expansión) -------------
        for t in prange(P):
            a0 = rdtsc()
            # nodos del lote anterior con f > f_min actual + tolerancia: expandidos fuera de orden
            ooo = 0
            for i in range(nsel[t, 0]):
                if fsel[t, i] > fmin + ooo_tol:
                    ooo += 1
            tstats[t, S_OOO] += ooo
            cnt = 0
            while cnt < m and hsize[t, 0] > 0:
                if fval[heap[t, 0]] >= gt:
                    break
                u = heap_pop(heap, t, hsize, pos, fval, g)
                closed[u] = 1
                sel[t, cnt] = u
                selg[t, cnt] = g[u]
                fsel[t, cnt] = fval[u]
                if trace:  # ronda y hilo que expandió u (solo para visualizar)
                    tick[u] = gstats[G_ROUNDS]
                    tthr[u] = t
                    tpar[u] = parent[u]
                cnt += 1
            nsel[t, 0] = cnt
            gen = _expand_into_mailboxes(t, cnt, sel, selg, indptr, indices, weights, xs, ys,
                                         htype, tx, ty, gt, g, owner, ob_v, ob_g, ob_u, ob_n)
            tstats[t, S_EXPANDED] += cnt
            tstats[t, S_GENERATED] += gen
            tstats[t, S_BUSY_A] += rdtsc() - a0
        c2 = rdtsc()

        # ---- Región B: Fase 3 (reducción) + Fase 4 (actualizar OPEN local) --
        for t in prange(P):
            b0 = rdtsc()
            nl, imp = _reduce_mailboxes(t, P, g, parent, mark, ob_v, ob_g, ob_u, ob_n, lbuf)
            reop = 0
            for i in range(nl):
                v = lbuf[t, i]
                mark[v] = 0
                if closed[v]:
                    closed[v] = 0
                    reop += 1
                fval[v] = g[v] + heuristic(v, htype, xs, ys, tx, ty)
                heap_push_or_decrease(heap, t, hsize, pos, v, fval, g)
            tstats[t, S_IMPROVED] += imp
            tstats[t, S_REOPENED] += reop
            tstats[t, S_PUSHED] += nl
            tstats[t, S_BUSY_B] += rdtsc() - b0
        c3 = rdtsc()
        gstats[G_SERIAL] += c1 - c0
        gstats[G_WALL_A] += c2 - c1
        gstats[G_WALL_B] += c3 - c2

    gstats[G_SEARCH] = rdtsc() - c_search
    return g[dst]


# --------------------------------------------------------------------------- #
# Batch A* con OPEN global (fiel al PRAM; fases 1 y 4 seriales)
# --------------------------------------------------------------------------- #
@njit(parallel=True, cache=True)
def batch_global_kernel(indptr, indices, weights, xs, ys, htype, src, dst, P, m, owner,
                        g, parent, closed, fval, pos, mark, heap, hsize,
                        sel, selg, nsel, ob_v, ob_g, ob_u, ob_n, lbuf, lcnt,
                        tstats, gstats):
    V = indptr.shape[0] - 1
    c_init = rdtsc()
    _init_state(V, P, g, parent, closed, pos, mark, hsize, ob_n, tstats, gstats)
    tx = xs[dst]
    ty = ys[dst]
    g[src] = 0.0
    fval[src] = heuristic(src, htype, xs, ys, tx, ty)
    heap_push_or_decrease(heap, 0, hsize, pos, src, fval, g)
    c_search = rdtsc()
    gstats[G_INIT] = c_search - c_init
    k = m * P

    while True:
        # ---- Fase 1 (serial): parada + ExtraerMinK exacto --------------------
        c0 = rdtsc()
        gt = g[dst]
        fmin = fval[heap[0, 0]] if hsize[0, 0] > 0 else INF
        if gt <= fmin:
            gstats[G_SERIAL] += rdtsc() - c0
            break
        gstats[G_ROUNDS] += 1
        gstats[G_MSUM] += m
        for t in range(P):
            nsel[t, 0] = 0
        cnt = 0
        while cnt < k and hsize[0, 0] > 0:
            if fval[heap[0, 0]] >= gt:
                break
            u = heap_pop(heap, 0, hsize, pos, fval, g)
            closed[u] = 1
            tt = cnt % P  # reparto round-robin del lote entre hilos
            j = nsel[tt, 0]
            sel[tt, j] = u
            selg[tt, j] = g[u]
            nsel[tt, 0] = j + 1
            cnt += 1
        c1 = rdtsc()

        # ---- Región A: Fase 2 (expansión) -----------------------------------
        for t in prange(P):
            a0 = rdtsc()
            c = nsel[t, 0]
            gen = _expand_into_mailboxes(t, c, sel, selg, indptr, indices, weights, xs, ys,
                                         htype, tx, ty, gt, g, owner, ob_v, ob_g, ob_u, ob_n)
            tstats[t, S_EXPANDED] += c
            tstats[t, S_GENERATED] += gen
            tstats[t, S_BUSY_A] += rdtsc() - a0
        c2 = rdtsc()

        # ---- Región B: Fase 3 (reducción por destino) -----------------------
        for t in prange(P):
            b0 = rdtsc()
            nl, imp = _reduce_mailboxes(t, P, g, parent, mark, ob_v, ob_g, ob_u, ob_n, lbuf)
            reop = 0
            for i in range(nl):
                v = lbuf[t, i]
                mark[v] = 0
                if closed[v]:
                    closed[v] = 0
                    reop += 1
                fval[v] = g[v] + heuristic(v, htype, xs, ys, tx, ty)
            lcnt[t, 0] = nl
            tstats[t, S_IMPROVED] += imp
            tstats[t, S_REOPENED] += reop
            tstats[t, S_PUSHED] += nl
            tstats[t, S_BUSY_B] += rdtsc() - b0
        c3 = rdtsc()

        # ---- Fase 4 (serial): ActualizarOPEN sobre el heap global ------------
        for t in range(P):
            for i in range(lcnt[t, 0]):
                heap_push_or_decrease(heap, 0, hsize, pos, lbuf[t, i], fval, g)
        c4 = rdtsc()
        gstats[G_SERIAL] += (c1 - c0) + (c4 - c3)
        gstats[G_SERIAL_UPD] += c4 - c3
        gstats[G_WALL_A] += c2 - c1
        gstats[G_WALL_B] += c3 - c2

    gstats[G_SEARCH] = rdtsc() - c_search
    return g[dst]
