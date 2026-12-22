/* Within-group push of the tendrils poster layout (poster_flow_variants.py, within_push), as a cell list in C.
 * Same forces as the numpy version: for every pair i<j of one group closer than r, with need = nest[k] (k = first of
 * the ncol ancestor columns of A where the two differ, else ncol), d = X[j]-X[i], dist = |d| + 1e-9, if dist < need:
 * push = m / dist * d * k_, F[j] += push, F[i] -= push, with m set by `shape` (below; 0 = need - dist). Single-threaded and in a fixed order, so the
 * result is deterministic. Pairs are never stored, so memory is O(n).
 * Build: gcc -O3 -march=native -shared -fPIC poster_push.c -o poster_push.so -lm */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

int within_push(int64_t n, const double *X, const int64_t *gid, const int64_t *A, const double *nest, double r,
                double k_, double *F, int shape, int64_t ncol) {
    if (n <= 0) return 0;
    double xmin = X[0], xmax = X[0], ymin = X[1], ymax = X[1];
    for (int64_t i = 1; i < n; i++) {
        double x = X[2 * i], y = X[2 * i + 1];
        if (x < xmin) xmin = x; if (x > xmax) xmax = x;
        if (y < ymin) ymin = y; if (y > ymax) ymax = y;
    }
    int64_t nx = (int64_t)((xmax - xmin) / r) + 1, ny = (int64_t)((ymax - ymin) / r) + 1;
    if (nx * ny > 64000000LL) return -1;                    /* grid too large: caller falls back */
    int64_t nc = nx * ny;
    int64_t *start = calloc(nc + 1, sizeof(int64_t)), *cell = malloc(n * sizeof(int64_t)),
            *ord = malloc(n * sizeof(int64_t)), *fill = malloc((nc + 1) * sizeof(int64_t));
    if (!start || !cell || !ord || !fill) { free(start); free(cell); free(ord); free(fill); return -2; }
    for (int64_t i = 0; i < n; i++) {
        int64_t cx = (int64_t)((X[2 * i] - xmin) / r), cy = (int64_t)((X[2 * i + 1] - ymin) / r);
        if (cx >= nx) cx = nx - 1; if (cy >= ny) cy = ny - 1;
        cell[i] = cx * ny + cy; start[cell[i] + 1]++;
    }
    for (int64_t c = 0; c < nc; c++) start[c + 1] += start[c];
    for (int64_t c = 0; c <= nc; c++) fill[c] = start[c];
    for (int64_t i = 0; i < n; i++) ord[fill[cell[i]]++] = i;  /* stable: indices ascending within a cell */
    double r2 = r * r;
    for (int64_t cx = 0; cx < nx; cx++)
        for (int64_t cy = 0; cy < ny; cy++) {
            int64_t c = cx * ny + cy;
            for (int64_t a = start[c]; a < start[c + 1]; a++) {
                int64_t p = ord[a];
                double px = X[2 * p], py = X[2 * p + 1];
                int64_t gp = gid[p];
                const int64_t *Ap = A + ncol * p;
                /* own cell (later points only), then the half stencil: (0,+1), (+1,-1), (+1,0), (+1,+1) */
                static const int ox[5] = {0, 0, 1, 1, 1}, oy[5] = {0, 1, -1, 0, 1};
                for (int s = 0; s < 5; s++) {
                    int64_t qx = cx + ox[s], qy = cy + oy[s];
                    if (qx >= nx || qy < 0 || qy >= ny) continue;
                    int64_t q = qx * ny + qy;
                    int64_t b0 = (s == 0) ? a + 1 : start[q];
                    for (int64_t b = b0; b < start[q + 1]; b++) {
                        int64_t o = ord[b];
                        if (gid[o] != gp) continue;
                        double dx = X[2 * o] - px, dy = X[2 * o + 1] - py;
                        double d2 = dx * dx + dy * dy;
                        if (d2 > r2) continue;
                        const int64_t *Ao = A + ncol * o;
                        int64_t kk = ncol;                  /* the first ancestor column where the two part */
                        for (int64_t c = 0; c < ncol; c++) if (Ap[c] != Ao[c]) { kk = c; break; }
                        double need = nest[kk];
                        if (d2 < 1e-16) {                  /* two nodes on one spot: part them in a fixed direction */
                            double t = (double)((p * 2654435761u + o) % 6283) / 1000.0;
                            dx = 1e-6 * cos(t); dy = 1e-6 * sin(t); d2 = 1e-12;
                            if (p > o) { dx = -dx; dy = -dy; }
                        }
                        double dist = sqrt(d2) + 1e-9;
                        if (dist >= need) continue;
                        /* orient as the numpy code does (i = smaller index) so the sign of d matches */
                        /* shape 0: linear, push (need - dist); 1: soft, stronger close in, need * (need/dist - 1) capped
                         * at 2 * need; 2: smooth, (need - dist) * (1 + need/dist) / 2 */
                        double m = need - dist;
                        if (shape == 1) { m = need * (need / dist - 1.0); if (m > 2.0 * need) m = 2.0 * need; }
                        else if (shape == 2) m = (need - dist) * (1.0 + need / dist) / 2.0;
                        double f = m / dist * k_, fx, fy;
                        int64_t i = p < o ? p : o, j = p < o ? o : p;
                        double sx = p < o ? dx : -dx, sy = p < o ? dy : -dy;   /* d from i to j */
                        fx = sx * f; fy = sy * f;
                        F[2 * j] += fx; F[2 * j + 1] += fy; F[2 * i] -= fx; F[2 * i + 1] -= fy;
                    }
                }
            }
        }
    free(start); free(cell); free(ord); free(fill);
    return 0;
}
