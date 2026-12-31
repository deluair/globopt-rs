#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t seed;
static inline double unit(void) {
    uint64_t z = (seed += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return ((z ^ (z >> 31)) >> 11) * 0x1p-53;
}

enum { n = 32, d = 4, iterations = 40, lanes = 8, block = 1024 };

static const double *day, *week, *month, *target;
static double tiles[n / lanes][d][lanes];
static double *partials;
static size_t count, blocks;
static atomic_size_t next;
static int workers, pending, stop;
static unsigned generation;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ready = PTHREAD_COND_INITIALIZER, done = PTHREAD_COND_INITIALIZER;

static void process_blocks(void) {
    for (;;) {
        size_t k = atomic_fetch_add_explicit(&next, 1, memory_order_relaxed);
        if (k >= blocks)
            break;
        size_t start = k * block, end = start + block < count ? start + block : count;
        for (int i = 0; i < n; i += lanes) {
            const double (*b)[lanes] = tiles[i / lanes];
            double acc[lanes] = {0};
            for (size_t r = start; r < end; ++r) {
                for (int j = 0; j < lanes; ++j) {
                    double fitted = fma(b[3][j], month[r],
                                        fma(b[2][j], week[r], fma(b[1][j], day[r], b[0][j])));
                    acc[j] += fabs(target[r] - fitted);
                }
            }
            for (int j = 0; j < lanes; ++j)
                partials[k * n + i + j] = acc[j];
        }
    }
}

static void *worker(void *unused) {
    (void)unused;
    unsigned seen = 0;
    pthread_mutex_lock(&mutex);
    for (;;) {
        while (!stop && generation == seen)
            pthread_cond_wait(&ready, &mutex);
        if (stop)
            break;
        seen = generation;
        pthread_mutex_unlock(&mutex);
        process_blocks();
        pthread_mutex_lock(&mutex);
        if (!--pending)
            pthread_cond_signal(&done);
    }
    pthread_mutex_unlock(&mutex);
    return NULL;
}

static void evaluate(const double *x, double *values) {
    for (int j = 0; j < n; ++j)
        for (int h = 0; h < d; ++h)
            tiles[j / lanes][h][j % lanes] = x[j * d + h];
    atomic_store(&next, 0);
    if (workers > 1) {
        pthread_mutex_lock(&mutex);
        pending = workers - 1;
        ++generation;
        pthread_cond_broadcast(&ready);
        pthread_mutex_unlock(&mutex);
    }
    process_blocks();
    if (workers > 1) {
        pthread_mutex_lock(&mutex);
        while (pending)
            pthread_cond_wait(&done, &mutex);
        pthread_mutex_unlock(&mutex);
    }
    memset(values, 0, n * sizeof(double));
    for (size_t k = 0; k < blocks; ++k)
        for (int i = 0; i < n; ++i)
            values[i] += partials[k * n + i];
    for (int i = 0; i < n; ++i)
        values[i] /= count;
}

static double swarm(double *g) {
    double values[n];
    double *x = malloc(n * d * sizeof(double)), *v = malloc(n * d * sizeof(double));
    double *p = malloc(n * d * sizeof(double)), *scores = malloc(n * sizeof(double));
    double best = INFINITY;
    seed = 42;
    for (int i = 0; i < n * d; ++i)
        x[i] = unit();
    for (int i = 0; i < n * d; ++i)
        v[i] = unit() - .5;
    for (int i = 0; i < n; ++i)
        scores[i] = INFINITY;
    for (int t = 0; t <= iterations; ++t) {
        evaluate(x, values);
        for (int i = 0; i < n; ++i) {
            double *r = x + i * d, sum = values[i];
            if (sum < scores[i]) {
                scores[i] = sum;
                memcpy(p + i * d, r, d * sizeof(double));
                if (sum < best) {
                    best = sum;
                    memcpy(g, r, d * sizeof(double));
                }
            }
        }
        if (t == iterations)
            break;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < d; ++j) {
                int k = i * d + j;
                double u = unit(), w = unit();
                double s =
                    .7298 * v[k] + 1.49618 * u * (p[k] - x[k]) + 1.49618 * w * (g[j] - x[k]);
                v[k] = s < -.5 ? -.5 : s > .5 ? .5 : s;
                x[k] += v[k];
                if (x[k] < 0 || x[k] > 1) {
                    x[k] = x[k] < 0 ? 0 : 1;
                    v[k] = 0;
                }
            }
        }
    }
    free(scores);
    free(p);
    free(v);
    free(x);
    return best;
}

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int main(int argc, char **argv) {
    workers = argc == 2 ? atoi(argv[1]) : 1;
    if (workers < 1 || workers > 64)
        return 1;
    pthread_t pool[64];
    if (fread(&count, sizeof(count), 1, stdin) != 1 || !count ||
        count > SIZE_MAX / (4 * sizeof(double)))
        return 1;
    double *data = malloc(4 * count * sizeof(double));
    if (!data || fread(data, sizeof(double), 4 * count, stdin) != 4 * count)
        return 1;
    blocks = (count + block - 1) / block;
    partials = malloc(blocks * n * sizeof(double));
    if (!partials)
        return 1;
    day = data;
    week = day + count;
    month = week + count;
    target = month + count;
    for (int i = 1; i < workers; ++i)
        if (pthread_create(pool + i, NULL, worker, NULL))
            return 1;
    for (int run = 0; run < 10; ++run) {
        double g[d];
        uint64_t start = now();
        double best = swarm(g);
        uint64_t elapsed = now() - start;
        printf("%llu %zu %.17e", (unsigned long long)elapsed, (size_t)count, best);
        for (int i = 0; i < d; ++i)
            printf(" %.17e", g[i]);
        puts("");
    }
    pthread_mutex_lock(&mutex);
    stop = 1;
    pthread_cond_broadcast(&ready);
    pthread_mutex_unlock(&mutex);
    for (int i = 1; i < workers; ++i)
        pthread_join(pool[i], NULL);
    free(partials);
    free(data);
}
