/* Internal helpers shared by the samplers (not part of the public API):
 * per-chain / per-rep seed derivation and n_threads resolution.
 *
 * Seed splitting: each chain (or SBC rep) gets its own BayesRng seeded
 * from hash(cfg.seed, index), so a chain's stream does not depend on
 * how many chains ran before it or on which thread ran it. Results are
 * therefore bitwise identical for any thread count. NOTE: this changes
 * the draws vs the old single shared stream -- the same seed no longer
 * reproduces pre-multithreading draws (see README). */
#ifndef BAYES_INTERNAL_H
#define BAYES_INTERNAL_H
#include "bayes.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* splitmix64 finalizer over seed + golden-ratio stride * (index+1). */
static inline unsigned long long bayes_seed_derive(unsigned long long seed,
                                                   unsigned long long index) {
    unsigned long long z = seed + 0x9E3779B97F4A7C15ULL * (index + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Generic samplers (bayes_nuts_sample / bayes_hmc_sample): parallel is
 * explicit opt-in because the caller's logpost/ctx may not be
 * thread-safe. requested <= 1 (incl. the zero-filled default) or a
 * build without OpenMP -> 1. Otherwise cap at the work-item count. */
static inline int bayes_threads_optin(int requested, int work_items) {
#ifdef _OPENMP
    if (requested <= 1 || work_items <= 1) return 1;
    return requested < work_items ? requested : work_items;
#else
    (void)requested; (void)work_items;
    return 1;
#endif
}

/* Paths that are thread-safe by construction (batch models, SBC mt):
 * requested <= 0 -> all cores (OMP_NUM_THREADS respected via
 * omp_get_max_threads), 1 -> sequential, >1 -> that many, capped at
 * the work-item count. Without OpenMP always 1. */
static inline int bayes_threads_default_parallel(int requested, int work_items) {
#ifdef _OPENMP
    int t = requested > 0 ? requested : omp_get_max_threads();
    if (t < 1) t = 1;
    if (work_items >= 1 && t > work_items) t = work_items;
    return t;
#else
    (void)requested; (void)work_items;
    return 1;
#endif
}

/* NUTS with a per-chain ctx (ctxs[c] for chain c; ctxs == NULL means
 * the single ctx for every chain). Used by bayes_nuts_sample_batch so
 * each chain gets its own model clone. cfg->n_threads must already be
 * resolved to an explicit count (>= 1) by the caller. */
int bayes_nuts_sample_ctxs(BayesLogPost logpost, void *ctx, void *const *ctxs,
                           const BayesNutsConfig *cfg, const double *init,
                           BayesNutsResult *out);

#endif
