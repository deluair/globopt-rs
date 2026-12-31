#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

static uint64_t seed;
static inline double unit(void) {
    uint64_t z = (seed += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return ((z ^ (z >> 31)) >> 11) * 0x1p-53;
}

static double swarm(int n, int d, int iterations, double *g) {
    double *x = malloc(n*d*sizeof(double)), *v = malloc(n*d*sizeof(double));
    double *p = malloc(n*d*sizeof(double)), *scores = malloc(n*sizeof(double));
    double best = INFINITY;
    seed = 42;
    for (int i=0; i<n*d; ++i) x[i] = -3 + unit()*6;
    for (int i=0; i<n*d; ++i) v[i] = (unit()-.5)*6;
    for (int i=0; i<n; ++i) scores[i] = INFINITY;
    for (int t=0; t<=iterations; ++t) {
        for (int i=0; i<n; ++i) {
            double *r = x+i*d, sum = 0;
            for (int j=1; j<d; ++j) {
                double a = r[j]-r[j-1]*r[j-1], c = 1-r[j-1];
                sum += 100*(a*a)+c*c;
            }
            if (sum < scores[i]) {
                scores[i] = sum;
                memcpy(p+i*d,r,d*sizeof(double));
                if (sum < best) {
                    best = sum;
                    memcpy(g,r,d*sizeof(double));
                }
            }
        }
        if (t == iterations) break;
        for (int i=0; i<n; ++i) {
            for (int j=0; j<d; ++j) {
                int k = i*d+j;
                double u = unit(), w = unit();
                double s = .7298*v[k]+1.49618*u*(p[k]-x[k])+1.49618*w*(g[j]-x[k]);
                v[k] = s < -3 ? -3 : s > 3 ? 3 : s;
                x[k] += v[k];
                if (x[k] < -3 || x[k] > 3) {
                    x[k] = x[k] < -3 ? -3 : 3;
                    v[k] = 0;
                }
            }
        }
    }
    free(scores); free(p); free(v); free(x);
    return best;
}

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}

int main(void) {
    for (int run=0; run<10; ++run) {
        double g[8];
        uint64_t start = now();
        double best = swarm(512,8,120,g);
        uint64_t elapsed = now()-start;
        printf("%llu %.17e",(unsigned long long)elapsed,best);
        for (int i=0; i<8; ++i) printf(" %.17e",g[i]);
        puts("");
    }
}
