"""Cola de prioridad binaria indexada (con decrease-key), compilada con Numba.

Se guarda como una fila `heap[t, :]` de una matriz para que cada hilo t tenga su
propia partición de OPEN. `pos[v]` es la posición de v dentro del heap de su
dueño (-1 si no está en OPEN): así OPEN mantiene *un solo registro por nodo*,
como especifica el modelo PRAM del informe.

Orden: menor f; en empate, mayor g (desempate estándar en pathfinding sobre
grids, reduce drásticamente las expansiones en zonas con muchos empates).
`hsize[t, 0]` es el tamaño del heap t (la fila está acolchada a 64+ bytes para
evitar false sharing entre hilos).
"""
from numba import njit


@njit(inline="always")
def _less(a, b, fval, g):
    fa = fval[a]
    fb = fval[b]
    if fa < fb:
        return True
    if fa > fb:
        return False
    return g[a] > g[b]


@njit
def heap_push_or_decrease(heap, t, hsize, pos, v, fval, g):
    """Inserta v o, si ya está, lo sube tras disminuir su clave."""
    i = pos[v]
    if i < 0:
        i = hsize[t, 0]
        hsize[t, 0] = i + 1
    while i > 0:
        par = (i - 1) >> 1
        pv = heap[t, par]
        if _less(v, pv, fval, g):
            heap[t, i] = pv
            pos[pv] = i
            i = par
        else:
            break
    heap[t, i] = v
    pos[v] = i


@njit
def heap_pop(heap, t, hsize, pos, fval, g):
    """Extrae el mínimo del heap t (debe ser no vacío)."""
    top = heap[t, 0]
    n = hsize[t, 0] - 1
    hsize[t, 0] = n
    pos[top] = -1
    if n > 0:
        last = heap[t, n]
        i = 0
        while True:
            c = 2 * i + 1
            if c >= n:
                break
            r = c + 1
            if r < n and _less(heap[t, r], heap[t, c], fval, g):
                c = r
            cv = heap[t, c]
            if _less(cv, last, fval, g):
                heap[t, i] = cv
                pos[cv] = i
                i = c
            else:
                break
        heap[t, i] = last
        pos[last] = i
    return top
