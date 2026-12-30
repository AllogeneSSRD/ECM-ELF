/* eds2.c - "EDS-BGS" stage 2 for ECM: elliptic divisibility sequences and
   shifts of evaluation values (an elliptic analogue of the Montgomery-Kruppa
   P+-1 fast stage 2).  Selected by "ecm -eds"; the default stage 2 is
   unchanged.

Copyright 2026 (EDS-BGS additions).
Adapted from gchilders/gmp-ecm, gpu-stage1-dynamic, commit 29c6976926b2.
ECM-ELF supplies the saved point, cancellation, and comparison statistics.

This file is part of the ECM Library.  It is distributed under the same
licence as the rest of the library (GNU LGPL version 3 or later).

MATHEMATICS (README.research is the self-contained account; the CPU
implementation's working log and measurements are in eds_research/.  The
derivation notes and their independent review, with the Python reference
edsr.py, are not part of this repository).

  Q = (x, y) is the stage-1 residue on y^2 = x^3 + a x + b over Z/NZ (the
  Weierstrass point produced by montgomery_to_weierstrass in ecm.c).
  psi_k = psi_k(Q) are the division-polynomial values, normalised by
  psi_0 = 0, psi_1 = 1, psi_2 = 2y, psi_{-k} = -psi_k: an elliptic
  divisibility sequence.  psi_k = 0 (mod p) iff kQ = O on E mod p.

  (I1) x(mQ) - x(jQ) = -psi_{m+j} psi_{m-j} / (psi_m^2 psi_j^2), so the
       stage-2 product over giant steps g and baby steps z is, up to factors
       whose vanishing also reveals p, prod_g Theta_Z[g] with
       Theta_S[v] := prod_{z in S} psi_{v - z}.
       Here D = 2M, M odd squarefree, h = D/2, giant steps g_m = (2m+1) h,
       and Z is a set of representatives of (Z/DZ)^* written as a sumset of
       symmetric arithmetic progressions (Montgomery-Kruppa):
       Z = sum_{p | M} (D/p) R_{p-1}, R_{f r} = r R_f + R_r,
       R_f = {-(f-1), -(f-3), ..., f-1}.  Every unit u is g_m - z for exactly
       one (m, z), so prod_m Theta_Z[g_m] contains psi_u for every unit u in
       [g_{m0} + max Z, g_{m1} - max Z].
  (I2) along an index progression s(j) = psi_{e + jD}:
       s(j+2) s(j-2) psi_D^2 = s(j+1) s(j-1) psi_{2D}^2 - s(j)^2 psi_{3D} psi_D,
       the same coefficients for every e.  We run C chains in lock-step and
       share one batched inversion per step (8 multiplications per term,
       and the inverses 1/s(j) come for free), or a projective form
       (15 per term, one inversion per sequence).
  (I3) shift: for |S| = n, sources v_j = v0 + jD (j < n), c = sum(S) - sum v_j
       (must be non-zero):
       Theta_S[w] = sum_k Theta_S[v_k] prod_{j!=k} psi_{w - v_j}
                    psi_{w - v_k - c} / (prod_{j!=k} psi_{v_k - v_j} psi_{-c}).
       For targets w_i = w0 + iD this is diagonal . Toeplitz . diagonal with
       kernel psi_{delta - c + dD} / psi_{delta + dD} (delta = w0 - v0):
       ONE middle product of length n + M - 1 plus O(n + M) multiplications.
  (I4) Theta_Z is built on a home window of giant-step indices
       k in [k0, k0+n), k0 = -(n/2)+1 (off-centre: the exactly symmetric
       window would give c = 0), using Theta_{S+A}[v] = prod_{t in A}
       Theta_S[v - t] and Theta_S[-v] = (-1)^{|S|} Theta_S[v]; one shift per
       pair +-t of each summand.  Then one final shift (split in blocks of
       one NTT length each) moves Theta_Z onto all giant steps of
       [B2min, B2]; the outputs are multiplied and the gcd with N is taken.
       In the final shift the per-target factor prod_j psi_{w_i - v_j} and
       the constant 1/psi_{-c} are units mod p once their inverses exist, so
       they are dropped.

  Traps handled explicitly (each has a test in test_eds.c): c = 0 (error),
  a target on the source grid (would divide by psi_0: error), a recurrence
  passing through index 0 (error), coverage of both ragged ends (extra giant
  steps), and non-invertible elements (a proper factor is reported through
  the normal step-2 path; gcd = N is reported as the existing stage 2 does).

  WHAT STAGE 2 RECEIVES (ecm.c).  eds_stage2 is called with P = (x, y) and
  A such that (x, y) is an affine point of y^2 = x^3 + A x + b, b being
  implied (b = y^2 - x^3 - A x is recomputed here, so only x, y, A matter):
   * Montgomery curves (-param 0..4 incl. the Montgomery x of the Edwards
     point for -param 4, -A/-x0, -torsion Z2xZ8 and Z4xZ4): stage 1 is x-only
     and returns x = X/Z (an inversion; failure = factor in step 1);
     montgomery_to_weierstrass takes g = x^3 + A x^2 + x (the point (x, 1)
     on g Y^2 = x^3 + A x^2 + x, a quadratic twist with the same x-only
     arithmetic, hence the same order as the x-only stage-1 point) and maps
     it to ((3x+A)/(3g), 1/g) on Y^2 = X^3 + (3-A^2)/(3g^2) X + B; the
     inversion of 3g^2 fails only if g = 0 mod p (Q of order 2) and then
     reports the factor in step 1, so stage 2 is not reached.
   * Weierstrass curves (-param 5, -torsion Z5, Z7, Z9, Z10): stage 1
     (ecm_stage1_W) ends with an inversion of Z (homogeneous law) or keeps
     z = 1 (affine law); A is the user's or the torsion curve's a4.
   * Hessian curves (-param 6, -torsion Z3xZ3, Z3xZ6) and twisted Hessian
     (-param 7): hessian_to_weierstrass (inversion of D u + v + 1; failure
     = factor in step 1) gives a point of Y^2 = X^3 - 27 D (D^3 + 8) X + B,
     then mult_by_3 replaces it by 3 times itself (if that multiplication
     fails, GMP-ECM keeps the point unchanged: still a valid point of the
     same curve, so stage 2 stays sound but may see a 3-part of the order).
   With -gpu -eds, gpu_ecm (cudawrapper.c) converts each GPU stage-1 residue
   with montgomery_to_weierstrass and calls eds_stage2 per curve, as above.
   Nothing else reaches eds_stage2 (a factor found in stage 1 or in a
   conversion ends the curve).

  TORSION AND SMALL ORDERS.  Let o = ord(Q mod p) for a prime p | N
  (rational torsion of the curve only makes the group order divisible by a
  small, B1-smooth number, which stage 1 removes from o; what matters is o).
  Over F_p, psi_k(Q) = 0 iff kQ = O, i.e. iff o | k, for every k != 0
  (psi_k is the k-division polynomial evaluated at Q).  Hence psi_k(Q) or a
  value we invert can be 0 mod p only when o divides some index we use, and
  then gcd(value, N) is a multiple of p: an inversion fails only by
  revealing a factor of N (handled by inv_robust: recorded, stage 2
  continues modulo the cofactor).  The small cases: o = 1 cannot occur for
  an affine point (Q = O would have made the inversion of Z / g fail in
  stage 1); o = 2 means y = 0 mod p, so psi_2 = 2y is not invertible and p
  is revealed at once (eds_curve_setup); o = 3, 4, 6 or any o | jD (D is
  even and divisible by 3) makes psi_{jD} = 0 and p is revealed by the
  inversions of the psi_{jD} table or of the final kernel; any other small o
  divides covered units and p is caught by the final gcd.  A curve that is
  singular mod p (discriminant 0 mod p) only changes the group to the
  multiplicative or additive group; the same argument holds there (and
  psi_2 = 2y = 0 again means 2Q = O).  The constructed tests are in
  eds_research/small_order.py.
*/

#ifndef ECM_EDS_GW_CORE
#include "config.h"
#include "eds.h"
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ecm-impl.h"
#include "sp.h"
typedef mpz_ptr eds_ref;
typedef __mpmod_struct eds_modulus;
#define residue_swap(a,b) mpz_swap (a,b)
#define residue_move(E,a,b) mpz_swap (a,b)
#define residue_zero(E,a) mpz_set_ui (a,0)
#define residue_gcd(E,g,a,n) mpz_gcd (g,a,n)
#else
#define residue_move(E,a,b) mpres_set (a,b,(E)->mod)
#define residue_zero(E,a) mpres_set_ui (a,0,(E)->mod)
#endif
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#include <omp.h>
#define EDS_TID omp_get_thread_num ()
#else
#define EDS_TID 0
#endif


/* cost-model constants (see eds_final_cost) */
#define EDS_CB 150.0     /* build, per phi(D), in mulmods */
#define EDS_CS 13.0      /* final: sequence + kernel + product, per term */
#define EDS_CI 4.0       /* CRT into RNS, per coefficient */
#define EDS_CO 3.0       /* CRT out of RNS, per coefficient */
#define EDS_CN 0.52e-9   /* NTT, seconds per prime, point and level */
#define EDS_TIE 0.03     /* plans within 3% of the cheapest: least memory */
/* the GPU's (see eds_gpu_step), seconds per curve on a T4 at 512 bits, and
   the exponents of bits / 512 */
#define EDS_GA 20.9e-9   /* per giant step */
#define EDS_GAE 1.98
#define EDS_GT 31.6e-9   /* per transform point, per block */
#define EDS_GTE 0.11
#define EDS_GK0 0.88     /* blocked: work per block of l / 2 giant steps, */
#define EDS_GK1 0.18     /* GK0 + GK1 per l / 2 terms of the home window */
#define EDS_GKE 0.47
#define EDS_GB 0.335e-6  /* build and home window, per phi at phi = 1e5, */
#define EDS_GBE 1.69
#define EDS_GBL 0.081    /* ... times (phi / 1e5)^GBL */
#define EDS_GF 0.139e-3  /* per curve, whatever the plan */
#define EDS_GFE 1.91

#define EDS_OK     0
#define EDS_FOUND  1
#define EDS_ERR   -1
#define EDS_STOP  -2
#ifdef ECM_EDS_GW_CORE
#define EDS_RETRY -3
#endif

#define EDS_NCOEF 32
#define EDS_MAXSUM 64
#define EDS_SEED_LEVELS 64

typedef struct
{
  uint64_t index;
  unsigned valid;
  mpres_t v[8];              /* psi_{index-3} .. psi_{index+4} */
} eds_seed_block;

/* Factors found by failed inversions (shared by all workers).  See
   inv_robust for why recording them and continuing modulo the cofactor
   cannot lose any other prime factor. */
typedef struct
{
  mpz_t found;       /* product of the factors found so far by inversions */
  mpz_t R;           /* N / found: the live modulus */
  mpres_t e, ome;    /* e = 1 mod R, 0 mod found; ome = 1 - e */
  int n;             /* number of factors recorded */
} eds_dead_t;

typedef struct eds_s
{
  eds_modulus *mod;
  mpz_srcptr N;
  mpres_t x, y, a, b;
  mpres_t p2, p3, p4, p5, ip2;
  mpres_t one, rawone;      /* value 1, and raw representative 1 (= 1/rho) */
  mpres_t t0, t1, t2, t3;
  mpz_t f;
  int status;
  int (*stop)(void);
  ecm_gw_stage2_progress_fn progress;
  void *progress_context;
  long progress_start, progress_last;
  uint64_t progress_phi;
  const char *where;
  int mode;                 /* 0 = chains, 1 = projective */
  eds_seed_block *seeds;     /* serial, one prefix per binary depth */
  mpres_t *seed_powers;      /* six squares and six neighbour products */
  /* cache of recurrence coefficients for a step */
  int ncoef;
  int64_t cstep[EDS_NCOEF];
  mpres_t cA[EDS_NCOEF], cB[EDS_NCOEF];
  /* IF[k] = 1 / prod_{d=1..k} psi_{dD}, k < nIF */
  int64_t D;
  size_t nIF;
  mpres_t *IF;
#ifdef ECM_EDS_GW_CORE
  bool keep_lag;
  uint32_t deferred_inverses;  // bounded by phi(D) <= 2^28
  mpres_t *saved_lag;
#endif
  /* NTT */
#ifndef ECM_EDS_GW_CORE
  mpzspm_t mpzspm;
#endif
  spv_size_t ntt_max;
  /* statistics */
  unsigned long long nmul, ninv, nconv, convlen, nsingle, nseq, seqterms;
  long t_ntt, t_crt, t_seq;   /* ms (cputime) */
  long tf_in, tf_ntt, tf_out; /* final shift: CRT in, NTT, CRT out */
  long tb_seq;                /* build: time in progressions (ms) */
  double t_mul;               /* seconds per mulmod (cost model) */
  unsigned long long nmul_single, nmul_seqb, source_reuses;
  size_t peak_res;            /* residues live in the largest phase (est.) */
  /* OpenMP workers: shallow copies with their own modulus and temporaries */
  int nthr;
  struct eds_s **wk;
  eds_dead_t *dead;            /* shared */
} eds_t;

/* The caller's thread publishes only completed blocks. Always publish the
   first and last block and throttle intermediate events on short shifts. */
static void
eds_progress (eds_t *E, uint32_t kind, uint64_t batch, uint64_t batches)
{
  if (E->progress)
    {
      long now = realtime ();
      if (kind != ECM_GW_BATCH || batch == 1 || batch == batches ||
          elltime (E->progress_last, now) >= 250)
        {
          ecm_gw_stage2_progress event = {kind, batch, batches, (uint64_t) E->D,
                                         E->progress_phi, elltime (E->progress_start, now) / 1000.0};
          E->progress_last = now;
          E->progress (E->progress_context, &event);
        }
    }
}

#define WK(E) ((E)->nthr > 1 ? (E)->wk[EDS_TID] : (E))
/* parallel loops only above this many iterations */
#define EDS_PAR_MIN 2048
#define PAR(E,n) ((E)->nthr > 1 && (n) >= EDS_PAR_MIN)

#define MUL(E,r,s1,s2) do { mpres_mul (r, s1, s2, (E)->mod); (E)->nmul++; } while (0)
#define SQR(E,r,s1)    do { mpres_sqr (r, s1, (E)->mod); (E)->nmul++; } while (0)
#ifdef ECM_EDS_GW_CORE
#define DIFF_PROD(E,r,a,b,c,d,tmp) do { gw_diff_prod ((E)->mod,r,a,b,c,d); (E)->nmul += 2; } while (0)
#else
#define DIFF_PROD(E,r,a,b,c,d,tmp) do { MUL(E,r,a,b); MUL(E,tmp,c,d); mpres_sub(r,r,tmp,(E)->mod); } while (0)
#endif


/* ------------------------------------------------------------------ */
/* vectors of residues                                                  */

static mpres_t *
vec_init (size_t n, eds_t *E)
{
#ifdef ECM_EDS_GW_CORE
  return gw_vector (E->mod, n);
#else
  size_t i;
  mpres_t *v = (mpres_t *) malloc ((n ? n : 1) * sizeof (mpres_t));
  if (v == NULL)
    {
      outputf (OUTPUT_ERROR, "EDS: out of memory (%lu residues)\n",
               (unsigned long) n);
      exit (EXIT_FAILURE);
    }
  for (i = 0; i < n; i++)
    mpres_init (v[i], E->mod);
  return v;
#endif
}

static void
vec_clear (mpres_t *v, size_t n, eds_t *E)
{
#ifdef ECM_EDS_GW_CORE
  (void) n;
  gwfree_array (E->mod->arithmetic, reinterpret_cast<gwarray> (v));
#else
  size_t i;
  if (v == NULL)
    return;
  for (i = 0; i < n; i++)
    mpres_clear (v[i], E->mod);
  free (v);
#endif
}

#ifndef ECM_EDS_GW_CORE
static void
workers_init (eds_t *E, int nthr)
{
  int i;
  E->nthr = nthr;
  E->wk = NULL;
  if (nthr <= 1)
    return;
  E->wk = (eds_t **) malloc (nthr * sizeof (eds_t *));
  for (i = 0; i < nthr; i++)
    {
      eds_t *W = (eds_t *) malloc (sizeof (eds_t));
      memcpy (W, E, sizeof (eds_t));
      W->mod = (eds_modulus *) malloc (sizeof (eds_modulus));
      mpmod_init_set (W->mod, E->mod);
      W->N = W->mod->orig_modulus;
      mpres_init (W->t0, W->mod);
      mpres_init (W->t1, W->mod);
      mpres_init (W->t2, W->mod);
      mpres_init (W->t3, W->mod);
      mpz_init (W->f);
      W->nmul = W->ninv = 0;
      W->status = EDS_OK;
      W->nthr = 1;
      W->wk = NULL;
      E->wk[i] = W;
    }
}

/* merge counters and status of the workers into E */
static void
workers_merge (eds_t *E)
{
  int i;
  for (i = 0; i < E->nthr && E->wk != NULL; i++)
    {
      eds_t *W = E->wk[i];
      E->nmul += W->nmul;
      E->ninv += W->ninv;
      W->nmul = W->ninv = 0;
      if (W->status != EDS_OK && E->status == EDS_OK)
        {
          E->status = W->status;
          mpz_set (E->f, W->f);
          E->where = W->where;
        }
      W->status = EDS_OK;
    }
}

static void
workers_clear (eds_t *E)
{
  int i;
  for (i = 0; i < E->nthr && E->wk != NULL; i++)
    {
      eds_t *W = E->wk[i];
      mpres_clear (W->t0, W->mod);
      mpres_clear (W->t1, W->mod);
      mpres_clear (W->t2, W->mod);
      mpres_clear (W->t3, W->mod);
      mpz_clear (W->f);
      mpmod_clear (W->mod);
      free (W->mod);
      free (W);
    }
  free (E->wk);
  E->wk = NULL;
  E->nthr = 1;
}

#else
static void workers_init (eds_t *E, int) { E->nthr = 1; }
static void workers_merge (eds_t *) {}
static void workers_clear (eds_t *) {}
#endif

#ifndef ECM_EDS_GW_CORE
static void
norm (mpz_t x, eds_t *E)
{
  if (mpz_sgn (x) < 0 || mpz_cmp (x, E->N) >= 0)
    mpz_mod (x, x, E->N);
}

#else
static void norm (mpres_t, eds_t *) {}
#endif

static void
found (eds_t *E, const mpz_t g, const char *where)
{
  if (E->status == EDS_OK)
    {
      mpz_set (E->f, g);
      E->status = EDS_FOUND;
      E->where = where;
    }
}

static void
error (eds_t *E, const char *msg)
{
  if (E->status == EDS_OK)
    {
      outputf (OUTPUT_ERROR, "EDS stage 2 error: %s\n", msg);
      E->status = EDS_ERR;
      E->where = msg;
    }
}

static int
stop_requested (eds_t *E)
{
  if (E->stop != NULL && E->stop ())
    {
      E->status = EDS_STOP;
      return 1;
    }
  return 0;
}

/* Inversion when the product of the values is not invertible modulo N.

   Invariant kept by the whole stage 2: every residue it computes is the
   correct value modulo R, where R = N / found is the product of the prime
   factors of N not yet found (found = 1 at the start).  Ring operations
   modulo N preserve this (Z/N -> Z/R is a ring homomorphism).  The only
   other operation is inversion; we invert, instead of each x, the adjusted
   x' = x e + (1 - e) with e = 1 mod R, e = 0 mod found (CRT), so that
   x' = x mod R and x' = 1 mod found: 1/x' is the correct inverse of x modulo
   R whenever x is a unit modulo R, and garbage only modulo the primes
   already found.  If the product of the x' is still not invertible, then
   g = gcd(product, N) divides R and is > 1: g is recorded as a factor,
   R <- R / g, e is recomputed, and the inversion is retried from the
   original values; every retry removes at least one prime from R, so this
   terminates.  Hence when stage 2 ends, the accumulated product is, modulo
   R, exactly the product that a stage 2 run modulo R from the start would
   compute (same operations, all inverses correct modulo R; the units that
   the final shift drops are units modulo R because their inverses were
   computed this way).  A prime q | R whose order divides a covered unit u
   has psi_u = 0 mod q in that product, so q divides gcd(product, R): a
   second (third, ...) prime cannot be lost because an inversion revealed
   another one.  The factor reported at the end is found * gcd(product, R),
   the product of every prime revealed by an inversion and every prime
   caught by the final gcd; it contains every prime the standard stage 2
   reports for the same covered range.  If R becomes 1, every prime of N was
   found and N is reported (as stage 2 does when the gcd is N).  Updates of
   the shared state are serialised (OpenMP critical); the fast path (a
   successful inversion) never reads it. */
static int
inv_robust_locked (eds_t *E, eds_ref *dst, eds_ref *src, size_t n,
                   const char *where)
{
  eds_dead_t *X = E->dead;
  mpres_t *orig = vec_init (n, E), *adj = vec_init (n, E), *pre = vec_init (n, E);
#ifdef ECM_EDS_GW_CORE
  Integer gcd_value, inverse;
  mpz_ptr g = gcd_value.v, t = inverse.v;
#else
  mpz_t g, t;
#endif
  size_t i;
  int r = EDS_OK;
#ifndef ECM_EDS_GW_CORE
  mpz_init (g);
  mpz_init (t);
#endif
  for (i = 0; i < n; i++)
    mpres_set (orig[i], src[i], E->mod);
  for (;;)
    {
      for (i = 0; i < n; i++)
        {
          if (X->n > 0)
            {
              MUL (E, adj[i], orig[i], X->e);
              mpres_add (adj[i], adj[i], X->ome, E->mod);
            }
          else
            mpres_set (adj[i], orig[i], E->mod);
          if (i == 0)
            mpres_set (pre[0], adj[0], E->mod);
          else
            MUL (E, pre[i], pre[i - 1], adj[i]);
        }
      E->ninv++;
      if (mpres_invert (E->t0, pre[n - 1], E->mod))
        {
          for (i = n - 1; i > 0; i--)
            {
              MUL (E, E->t1, E->t0, adj[i]);
              MUL (E, dst[i], E->t0, pre[i - 1]);
              residue_swap (E->t0, E->t1);
            }
          mpres_set (dst[0], E->t0, E->mod);
          break;
        }
      mpres_gcd (g, pre[n - 1], E->mod);
      mpz_gcd (g, g, X->R);
      if (mpz_cmp_ui (g, 1) <= 0)
        {
          error (E, "inversion failed modulo the live cofactor without a factor");
          r = E->status;
          break;
        }
      mpz_mul (X->found, X->found, g);
      mpz_divexact (X->R, X->R, g);
      X->n++;
      outputf (OUTPUT_VERBOSE, "EDS: factor %Zd revealed by an inversion (%s); "
               "continuing modulo the cofactor\n", g, where);
      if (mpz_cmp_ui (X->R, 1) == 0)
        {
          found (E, g, where);          /* g can be a proper divisor even if found == N */
          r = E->status;
          break;
        }
      /* If N has a repeated prime, the CRT idempotent need not exist.
         Return the proper divisor already recovered from the original N. */
      if (!mpz_invert (t, X->found, X->R))
        {
          found (E, X->found, where);
          r = E->status;
          break;
        }
      mpz_mul (t, t, X->found);
      mpz_mod (t, t, E->N);
      mpres_set_z (X->e, t, E->mod);
      mpres_sub (X->ome, E->one, X->e, E->mod);
    }
  vec_clear (orig, n, E);
  vec_clear (adj, n, E);
  vec_clear (pre, n, E);
#ifndef ECM_EDS_GW_CORE
  mpz_clear (g);
  mpz_clear (t);
#endif
  return r;
}

static int
inv_robust (eds_t *E, eds_ref *dst, eds_ref *src, size_t n, const char *where)
{
  int r;
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp critical (eds_dead)
#endif
  r = inv_robust_locked (E, dst, src, n, where);
  return r;
}

static int
inv1 (eds_t *E, mpres_t r, const mpres_t s, const char *where)
{
  E->ninv++;
  if (!mpres_invert (r, s, E->mod))
    {
      eds_ref pd = r, ps = (eds_ref) s;
      return inv_robust (E, &pd, &ps, 1, where);
    }
  return EDS_OK;
}

/* dst[i] = 1/src[i] (Montgomery's trick), correct modulo the live cofactor
   (see inv_robust). dst[i] may alias src[i]. pre: scratch of n.
   A NULL where lets the caller retry nonunits in their original order. */
static int
batch_inv_p (eds_t *E, eds_ref *dst, eds_ref *src, size_t n, mpres_t *pre,
             const char *where)
{
  size_t i;
  if (n == 0)
    return EDS_OK;
  mpres_set (pre[0], src[0], E->mod);
  for (i = 1; i < n; i++)
    MUL (E, pre[i], pre[i - 1], src[i]);
  E->ninv++;
  if (!mpres_invert (E->t0, pre[n - 1], E->mod))
    {
#ifdef ECM_EDS_GW_CORE
      if (E->mod->speculative)
        return EDS_RETRY;
#endif
      return where ? inv_robust (E, dst, src, n, where) : EDS_ERR;
    }
  for (i = n - 1; i > 0; i--)
    {
      MUL (E, E->t1, E->t0, src[i]);
      MUL (E, dst[i], E->t0, pre[i - 1]);
      residue_swap (E->t0, E->t1);
    }
  mpres_set (dst[0], E->t0, E->mod);
  return EDS_OK;
}

static int
batch_inv (eds_t *E, mpres_t *dst, mpres_t *src, size_t n, const char *where)
{
  eds_ref *pd, *ps;
  mpres_t *pre;
  size_t i;
  int r;
  if (n == 0)
    return EDS_OK;
  pd = (eds_ref *) malloc (n * sizeof (eds_ref));
  ps = (eds_ref *) malloc (n * sizeof (eds_ref));
  for (i = 0; i < n; i++)
    {
      pd[i] = dst[i];
      ps[i] = src[i];
    }
  pre = vec_init (n, E);
  r = batch_inv_p (E, pd, ps, n, pre, where);
  vec_clear (pre, n, E);
  free (pd);
  free (ps);
  return r;
}

/* ------------------------------------------------------------------ */
/* psi at one index: block double-and-add on [psi_{k-3} .. psi_{k+4}]   */

/* A dense block shares S_i = psi_i^2 and P_i = psi_{i-1} psi_{i+1}.
   Odd outputs use P_{i+1} S_i - P_i S_{i+1}. Even outputs use
   (P_{i+1} S_{i-1} - P_{i-1} S_{i+1}) / psi_2. This absorbs the
   common psi_i into P and saves three products per full block. */
static void
seed_step (eds_t *E, mpres_t *dst, mpres_t *src, int b, int lo, int hi, eds_ref last)
{
  mpres_t *sq = E->seed_powers, *cb = sq + 6;
  unsigned squares = 0, cubes = 0;
  int j;
  if (hi - lo == 8)
    {
      for (j = 0; j < 6; j++)
        {
          SQR (E, sq[j], src[j + 1]);
          MUL (E, cb[j], src[j], src[j + 2]);
        }
      for (j = 0; j < 8; j++)
        {
          int t = b - 3 + j;
          int i = (t - (t & 1)) / 2 + 3;
          int k = i - 2 + (t & 1);
          DIFF_PROD (E, dst[j], cb[i], sq[k], cb[k], sq[i], E->t1);
          if (!(t & 1))
            MUL (E, dst[j], dst[j], E->ip2);
        }
      return;
    }
  /* Narrow requests use only the squares and cubes they consume. */
  for (j = lo; j < hi; j++)
    {
      int t = b - 3 + j;
      int i = (t - (t & 1)) / 2 + 3;
      if (t & 1)
        cubes |= 3u << (i - b - 1);
      else
        squares |= 5u << (i - 2);
    }
  squares |= cubes << b;
  for (j = 0; j < 6; j++)
    if (squares & (1u << j))
      SQR (E, sq[j], src[j + 1]);
  for (j = 0; j < 5; j++)
    if (cubes & (1u << j))
      MUL (E, cb[j], src[j + b + 1], sq[j + b]);
  for (j = lo; j < hi; j++)
    {
      int t = b - 3 + j;
      int i = (t - (t & 1)) / 2 + 3;
      eds_ref r = last ? last : dst[j];
      if (t & 1)
        {
          int k = i - b - 1;
          DIFF_PROD (E, r, src[i + 2], cb[k], src[i - 1], cb[k + 1], E->t1);
        }
      else
        {
          DIFF_PROD (E, E->t0, src[i + 2], sq[i - 2], src[i - 2], sq[i], E->t1);
          MUL (E, E->t0, E->t0, src[i]);
          MUL (E, r, E->t0, E->ip2);
        }
    }
}

/* Walk backwards from the requested output. Only the two endpoints
   determine the required parent interval, including the extra neighbour
   for an even index. Reuse any valid intersection with the old window. */
static unsigned
seed_parent_mask (int bit, int lo, int hi)
{
  int left = bit - 3 + lo, right = bit - 3 + hi - 1;
  int first = (left - (left & 1)) / 2 + 1 + (left & 1);
  int end = (right - (right & 1)) / 2 + 6;
  return (1u << end) - (1u << first);
}

static mpres_t *
seed_window (eds_t *E, int level, uint64_t index, unsigned need)
{
  eds_seed_block *block = E->seeds + level;
  int j, lo = 0, hi = 8;
  unsigned missing;
  if (!block->index)
    {
      for (j = 0; j < 8; j++)
        mpres_init (block->v[j], E->mod);
    }
  else if (index > block->index && index - block->index < 8)
    {
      int offset = (int) (index - block->index);
      for (j = 0; j < 8 - offset; j++)
        residue_swap (block->v[j], block->v[j + offset]);
      block->valid >>= offset;
    }
  else if (index < block->index && block->index - index < 8)
    {
      int offset = (int) (block->index - index);
      for (j = 7; j >= offset; j--)
        residue_swap (block->v[j], block->v[j - offset]);
      block->valid = (block->valid << offset) & 255u;
    }
  else if (index != block->index)
    block->valid = 0;
  block->index = index;
  missing = need & ~block->valid;
  if (missing)
    {
      int bit = (int) (index & 1);
      mpres_t *parent;
      ASSERT_ALWAYS (level > 0);
      while (!(missing & (1u << lo))) lo++;
      while (!(missing & (1u << (hi - 1)))) hi--;
      parent = seed_window (E, level - 1, index >> 1, seed_parent_mask (bit, lo, hi));
      seed_step (E, block->v, parent, bit, lo, hi, NULL);
      block->valid |= (1u << hi) - (1u << lo);
    }
  return block->v;
}

static void
psi_single (eds_t *E, mpres_t r, int64_t n)
{
  uint64_t un = n < 0 ? -(uint64_t) n : (uint64_t) n;
  int depth;
  unsigned long long before = E->nmul;
  E->nsingle++;
  switch (un)
    {
    case 0: residue_zero (E, r); return;
    case 1: mpres_set (r, E->one, E->mod); break;
    case 2: mpres_set (r, E->p2, E->mod); break;
    case 3: mpres_set (r, E->p3, E->mod); break;
    case 4: mpres_set (r, E->p4, E->mod); break;
    case 5: mpres_set (r, E->p5, E->mod); break;
    default:
      if (E->seeds == NULL)
        {
          mpres_t *base;
          int j;
          E->seeds = (eds_seed_block *) calloc (EDS_SEED_LEVELS, sizeof (*E->seeds));
          ASSERT_ALWAYS (E->seeds != NULL);
          E->seed_powers = vec_init (12, E);
          E->seeds[0].index = 1;
          E->seeds[0].valid = 255u;
          base = E->seeds[0].v;
          for (j = 0; j < 8; j++)
            mpres_init (base[j], E->mod);
          mpres_neg (base[0], E->p2, E->mod);
          mpres_neg (base[1], E->one, E->mod);
          residue_zero (E, base[2]);
          mpres_set (base[3], E->one, E->mod);
          mpres_set (base[4], E->p2, E->mod);
          mpres_set (base[5], E->p3, E->mod);
          mpres_set (base[6], E->p4, E->mod);
          mpres_set (base[7], E->p5, E->mod);
        }
      for (depth = 1; (un >> depth) > 1; depth++);
      if (E->seeds[depth].index != 0)
        {
          uint64_t k = E->seeds[depth].index;
          if (un >= k && un - k <= 4 && (E->seeds[depth].valid & (1u << (3 + un - k))))
            {
              mpres_set (r, E->seeds[depth].v[3 + (un - k)], E->mod);
              break;
            }
          if (un < k && k - un <= 3 && (E->seeds[depth].valid & (1u << (3 - (k - un)))))
            {
              mpres_set (r, E->seeds[depth].v[3 - (k - un)], E->mod);
              break;
            }
        }
      {
        int bit = (int) (un & 1);
        mpres_t *parent = seed_window (E, depth - 1, un >> 1, seed_parent_mask (bit, 3, 4));
        seed_step (E, NULL, parent, bit, 3, 4, r);
      }
      break;
    }
  if (n < 0)
    mpres_neg (r, r, E->mod);
  E->nmul_single += E->nmul - before;
}

/* recurrence coefficients for step s: A = psi_2s^2/psi_s^2, B = psi_3s/psi_s */
static int
get_coef (eds_t *E, int64_t s, eds_ref *A, eds_ref *B)
{
  int i;
  for (i = 0; i < E->ncoef; i++)
    if (E->cstep[i] == s)
      {
        *A = E->cA[i];
        *B = E->cB[i];
        return EDS_OK;
      }
  if (E->ncoef == EDS_NCOEF)
    i = (int) (E->nsingle % EDS_NCOEF);   /* overwrite some entry */
  else
    i = E->ncoef++;
  psi_single (E, E->t2, s);
  if (inv1 (E, E->t3, E->t2, "inverse of psi_D") != EDS_OK)
    return E->status;
  psi_single (E, E->cA[i], 2 * s);
  MUL (E, E->cA[i], E->cA[i], E->t3);
  SQR (E, E->cA[i], E->cA[i]);
  psi_single (E, E->cB[i], 3 * s);
  MUL (E, E->cB[i], E->cB[i], E->t3);
  E->cstep[i] = s;
  *A = E->cA[i];
  *B = E->cB[i];
  return EDS_OK;
}

/* ------------------------------------------------------------------ */
/* psi along a progression (I2)                                        */

static int prog (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e,
                 int64_t step, size_t L);

static size_t
chain_len (eds_t *E, size_t L)
{
  /* Stay below the 64-term lock-step cutoff in the four coarse
     progressions at small thread counts. More chains give each worker
     enough terms to amortise its batched inversions. */
  size_t C = 48, Lc;
  if (E->nthr > 1 && C < (size_t) (16 * E->nthr))
    C = 16 * E->nthr;
  Lc = (L + C - 1) / C;
  if (Lc < 16)
    Lc = 16;
  if (Lc > L)
    Lc = L;
  return Lc;
}

/* projective variant: s_i = n_i / d_i, one batched inversion at the end */
static int
prog_proj_recover (eds_t *E, mpres_t *out, size_t L, eds_ref A, eds_ref B)
{
  mpres_t *d;
  size_t i;
  int r;
  d = vec_init (L, E);
  for (i = 0; i < 4; i++)
    mpres_set (d[i], E->one, E->mod);
  for (i = 4; i < L; i++)
    {
      size_t m = i - 2;
      MUL (E, E->t0, out[m + 1], out[m - 1]);   /* X */
      MUL (E, E->t1, d[m + 1], d[m - 1]);       /* Y */
      SQR (E, E->t2, d[m]);                     /* d_m^2 */
      SQR (E, E->t3, out[m]);                   /* n_m^2 */
      MUL (E, E->t0, E->t0, A);
      MUL (E, E->t0, E->t0, E->t2);
      MUL (E, E->t3, E->t3, B);
      MUL (E, E->t3, E->t3, E->t1);
      mpres_sub (E->t0, E->t0, E->t3, E->mod);
      MUL (E, out[i], E->t0, d[m - 2]);
      MUL (E, E->t1, E->t1, E->t2);
      MUL (E, d[i], E->t1, out[m - 2]);
    }
  r = batch_inv (E, d + 4, d + 4, L - 4, "progression (projective)");
  if (r == EDS_OK)
    for (i = 4; i < L; i++)
      MUL (E, out[i], out[i], d[i]);
  vec_clear (d, L, E);
  return r;
}

/* Keep the four live terms over one denominator. If s_j = x_j/q,
   the next numerator is A*x_3*x_1 - B*x_2^2 over q*x_0. Rescale the
   three terms carried forward by x_0. Stored outputs use the denominator
   they had when emitted. On a nonunit use the original denominator tree
   so factor recovery also sees the original multiplicities. */
static int
prog_proj (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e, int64_t step,
           size_t L, size_t inv_count, eds_ref A, eds_ref B, int seeded)
{
  mpres_t *d = vec_init (L - 4, E), *x = vec_init (4, E);
  size_t i;
  int r;
  for (i = 0; i < 4; i++)
    {
      if (!seeded)
        psi_single (E, out[i], e + (int64_t) i * step);
      mpres_set (x[i], out[i], E->mod);
    }
  for (i = 4; i < L; i++)
    {
      size_t k = i & 3;
      MUL (E, E->t0, x[(k + 3) & 3], x[(k + 1) & 3]);
      SQR (E, E->t1, x[(k + 2) & 3]);
      DIFF_PROD (E, out[i], E->t0, A, E->t1, B, E->t1);
      if (i == 4)
        mpres_set (d[0], x[k], E->mod);
      else
        MUL (E, d[i - 4], d[i - 5], x[k]);
      if (i + 1 < L)
        {
          size_t j;
          for (j = 1; j < 4; j++)
            MUL (E, x[(k + j) & 3], x[(k + j) & 3], x[k]);
          mpres_set (x[k], out[i], E->mod);
        }
    }
  r = batch_inv (E, d, d, L - 4, NULL);
  if (r == EDS_OK)
    for (i = 4; i < L; i++)
      MUL (E, out[i], out[i], d[i - 4]);
  vec_clear (x, 4, E);
  vec_clear (d, L - 4, E);
  if (r != EDS_OK
#ifdef ECM_EDS_GW_CORE
      && r != EDS_RETRY
#endif
  )
    r = prog_proj_recover (E, out, L, A, B);
  if (r == EDS_OK && inv_count != 0)
    r = batch_inv (E, inv, out, inv_count, "progression inverses");
  return r;
}

/* lock-step recurrence for the chains c in [c_lo, c_hi) of a progression laid
   out chain-major (term t of chain c at c*Lc + t; all chains have Lc terms
   except the last, chain C-1, which has Llast). The four start terms of each
   chain are in place. The next four divisors are always available together. */
static int
chains_group (eds_t *W, mpres_t *out, mpres_t *inv, size_t inv_count, size_t Lc, size_t C,
              size_t Llast, size_t c_lo, size_t c_hi, eds_ref A, eds_ref B)
{
  size_t G = c_hi - c_lo, c, t;
  mpres_t *pre;
  eds_ref *ps, *pd;
  int r = EDS_OK, batch_steps = 1;
  pre = vec_init (4 * G, W);
  ps = (eds_ref *) malloc (4 * G * sizeof (eds_ref));
  pd = (eds_ref *) malloc (4 * G * sizeof (eds_ref));
  for (t = 4; t < Lc && r == EDS_OK;)
    {
      size_t end = t + (batch_steps ? MIN (4, Lc - t) : 1), j, cnt = 0;
#ifdef ECM_EDS_GW_CORE
      if (stop_requested (W))
        {
          r = EDS_STOP;
          break;
        }
#endif
      for (j = t; j < end; j++)
        {
          size_t act = (j >= Llast && c_hi == C) ? C - 1 : c_hi;
          for (c = c_lo; c < act; c++, cnt++)
            {
              size_t o = c * Lc + j;
              ps[cnt] = out[o - 4];
              /* With no caller-supplied inverse array, the future output
                 holds its divisor's inverse until the recurrence uses it. */
              pd[cnt] = o - 4 < inv_count ? inv[o - 4] : out[o];
            }
        }
      r = batch_inv_p (W, pd, ps, cnt, pre, end == t + 1 ? "progression (chains)" : NULL);
      if (r == EDS_ERR && end != t + 1)
        {
          /* Keep nonunit detection and factor recovery in the original
             order. The failed product inversion wrote no destinations. */
          batch_steps = 0;
          r = EDS_OK;
          continue;
        }
      for (j = t, cnt = 0; j < end && r == EDS_OK; j++)
        {
          size_t act = (j >= Llast && c_hi == C) ? C - 1 : c_hi;
          for (c = c_lo; c < act; c++, cnt++)
            {
              size_t o = c * Lc + j;
              MUL (W, W->t0, out[o - 1], out[o - 3]);
              SQR (W, W->t1, out[o - 2]);
              DIFF_PROD (W, W->t2, W->t0, A, W->t1, B, W->t1);
              MUL (W, out[o], W->t2, pd[cnt]);
            }
        }
      t = end;
    }
  if (r == EDS_OK && inv_count != 0)
    {
      /* inverses of the last (up to) 4 terms of every chain */
      size_t cnt = 0;
      for (c = c_lo; c < c_hi; c++)
        {
          size_t len = (c + 1 < C) ? Lc : Llast;
          for (t = (len > 4) ? len - 4 : 0; t < len && c * Lc + t < inv_count; t++)
            {
              ps[cnt] = out[c * Lc + t];
              pd[cnt] = inv[c * Lc + t];
              cnt++;
            }
        }
      r = batch_inv_p (W, pd, ps, cnt, pre, "progression (chain ends)");
    }
  vec_clear (pre, 4 * G, W);
  free (ps);
  free (pd);
  return r;
}

/* lock-step chains: C chains of Lc terms (the last one may be shorter); the
   divisions of up to four steps share a batched inversion (per thread); chain
   starts come from 4 coarse progressions of step Lc*step.  Inverses of all
   terms are produced as a by-product (into inv if non-NULL). */
static int
prog_chains (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e, int64_t step,
             size_t L, size_t inv_count, eds_ref A0, eds_ref B0)
{
  size_t Lc = chain_len (E, L), C, Llast, c, t;
  mpres_t *st, A, B;
  int r = EDS_OK;

  /* private copies: the coefficient cache may be refilled by the recursion */
  mpres_init (A, E->mod);
  mpres_init (B, E->mod);
  mpres_set (A, A0, E->mod);
  mpres_set (B, B0, E->mod);
  C = (L + Lc - 1) / Lc;
  Llast = L - (C - 1) * Lc;
  st = vec_init (C, E);
  /* For four coarse projective progressions, visit their 4x4 seed
     rectangle by chain. Adjacent indices then share binary prefixes.
     Reuse the output slots before filling the rest of each progression.
     Keep coefficient inversion and nonunit recovery in their usual order. */
  eds_ref coarse_a = NULL, coarse_b = NULL;
  const int seeded = C >= 8 + (Llast < 4) && C < 64;
  if (seeded)
    {
      r = get_coef (E, (int64_t) Lc * step, &coarse_a, &coarse_b);
      if (r == EDS_OK)
        {
#ifdef ECM_EDS_GW_CORE
          if (E->dead->n == 0 && E->mod->context->pm.max_num_threads > 1)
            {
              // Four columns of seeds are independent; adjacent terms within a
              // column share binary prefixes in each helper's local seed cache.
              run_ranges (E, 4, 1, true, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
                Array constants (*W->mod->arithmetic, 6);
                W->one[0] = constants.v[0]; mpres_set (W->one, E->one, W->mod);
                W->p2[0] = constants.v[1];  mpres_set (W->p2, E->p2, W->mod);
                W->p3[0] = constants.v[2];  mpres_set (W->p3, E->p3, W->mod);
                W->p4[0] = constants.v[3];  mpres_set (W->p4, E->p4, W->mod);
                W->p5[0] = constants.v[4];  mpres_set (W->p5, E->p5, W->mod);
                W->ip2[0] = constants.v[5]; mpres_set (W->ip2, E->ip2, W->mod);
                struct SeedCleanup {
                  eds_t *w;
                  ~SeedCleanup () {
                    if (w->seeds) {
                      for (int lv = 0; lv < EDS_SEED_LEVELS; ++lv)
                        if (w->seeds[lv].index)
                          for (int j = 0; j < 8; ++j)
                            mpres_clear (w->seeds[lv].v[j], w->mod);
                      free (w->seeds);
                      vec_clear (w->seed_powers, 12, w);
                      w->seeds = NULL;
                      w->seed_powers = NULL;
                    }
                  }
                } cleanup {W};
                for (size_t col = lo; col < hi; ++col)
                  for (size_t row = 0; row < 4; ++row)
                    psi_single (W, out[col * Lc + row],
                                e + (int64_t) (col * Lc + row) * step);
                return EDS_OK;
              });
            }
          else
#endif
            for (c = 0; c < 4; c++)
              for (t = 0; t < 4; t++)
                psi_single (E, out[c * Lc + t], e + (int64_t) (c * Lc + t) * step);
        }
    }
  /* starts: term t of chain c = psi_{e + (c Lc + t) step} */
#ifdef ECM_EDS_GW_CORE
  if (r == EDS_OK && seeded && Lc >= 4 && E->dead->n == 0 &&
      E->mod->context->pm.max_num_threads > 1)
    {
      // Four coarse projective progressions (t=0..3) write disjoint rows.
      r = run_ranges (E, 4, 1, true, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
        Array constants (*W->mod->arithmetic, 3);
        W->one[0] = constants.v[0]; mpres_set (W->one, E->one, W->mod);
        mpres_t ca, cb;
        ca[0] = constants.v[1]; mpres_set (ca, coarse_a, W->mod);
        cb[0] = constants.v[2]; mpres_set (cb, coarse_b, W->mod);
        mpres_t *local_st = vec_init (C, W);
        struct StCleanup {
          eds_t *w; mpres_t *buf; size_t len;
          ~StCleanup () { vec_clear (buf, len, w); }
        } cleanup {W, local_st, C};
        for (size_t row = lo; row < hi; ++row)
          {
            size_t Ct = (row < Llast) ? C : C - 1;
            if (Ct == 0) continue;
            for (size_t col = 0; col < 4; ++col)
              mpres_set (local_st[col], out[col * Lc + row], W->mod);
            int rc = prog_proj (W, local_st, NULL, 0, 0, Ct, 0, ca, cb, 1);
            if (rc != EDS_OK) return rc;
            for (size_t col = 4; col < Ct; ++col)
              mpres_set (out[col * Lc + row], local_st[col], W->mod);
          }
        return EDS_OK;
      });
      if (r == EDS_OK)
        {
          for (t = 0; t < 4 && t < Lc; t++)
            {
              size_t Ct = (t < Llast) ? C : C - 1;
              if (Ct) { E->nseq++; E->seqterms += Ct; }
            }
        }
      else if (r == EDS_RETRY)
        {
          E->mod->chain_replays++;
          r = EDS_OK;
          for (t = 0; t < 4 && t < Lc && r == EDS_OK; t++)
            {
              size_t Ct = (t < Llast) ? C : C - 1;
              if (Ct == 0) continue;
              E->nseq++;
              E->seqterms += Ct;
              for (c = 0; c < 4; c++)
                residue_move (E, st[c], out[c * Lc + t]);
              r = prog_proj (E, st, NULL, 0, 0, Ct, 0, coarse_a, coarse_b, 1);
              for (c = 0; c < Ct && r == EDS_OK; c++)
                residue_move (E, out[c * Lc + t], st[c]);
            }
        }
    }
  else
#endif
  for (t = 0; t < 4 && t < Lc && r == EDS_OK; t++)
    {
      size_t Ct = (t < Llast) ? C : C - 1;
      if (Ct == 0)
        continue;
      if (seeded)
        {
          E->nseq++;
          E->seqterms += Ct;
          for (c = 0; c < 4; c++)
            residue_move (E, st[c], out[c * Lc + t]);
          r = prog_proj (E, st, NULL, 0, 0, Ct, 0, coarse_a, coarse_b, 1);
        }
      else
        r = prog (E, st, NULL, e + (int64_t) t * step, (int64_t) Lc * step, Ct);
      for (c = 0; c < Ct && r == EDS_OK; c++)
        residue_move (E, out[c * Lc + t], st[c]);
    }
  vec_clear (st, C, E);
  if (r == EDS_OK)
    {
#ifdef ECM_EDS_GW_CORE
      if (L >= 192 && E->dead->n == 0 && E->mod->context->pm.max_num_threads > 1)
        {
          /* A and B are private to each helper because GWNUM may update a
             multiply operand's FFT state. The chain slices are disjoint. */
          r = run_ranges (E, C, 2, true, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
            if (W == E)
              return chains_group (W, out, inv, inv_count, Lc, C, Llast, lo, hi, A, B);
            Array coefficients (*W->mod->arithmetic, 2);
            mpres_set (coefficients.v, A, W->mod);
            mpres_set (coefficients.v + 1, B, W->mod);
            return chains_group (W, out, inv, inv_count, Lc, C, Llast, lo, hi,
                                 coefficients.v, coefficients.v + 1);
          });
          if (r == EDS_RETRY)
            {
              /* No helper touched factor state or overwrote its four seeds.
                 Recover with the same batches and ordering as a serial run. */
              E->mod->chain_replays++;
              r = chains_group (E, out, inv, inv_count, Lc, C, Llast, 0, C, A, B);
            }
        }
      else
        r = chains_group (E, out, inv, inv_count, Lc, C, Llast, 0, C, A, B);
#else
      int ng = E->nthr;
      if (ng > 1 && C >= (size_t) (16 * ng))
        {
          int g;
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for schedule(static, 1) num_threads(ng)
#endif
          for (g = 0; g < ng; g++)
            {
              eds_t *W = E->wk[EDS_TID];
              size_t lo = C * (size_t) g / ng, hi = C * (size_t) (g + 1) / ng;
              chains_group (W, out, inv, inv_count, Lc, C, Llast, lo, hi, A, B);
            }
          workers_merge (E);
          r = E->status;
        }
      else
        r = chains_group (E, out, inv, inv_count, Lc, C, Llast, 0, C, A, B);
#endif
    }
  mpres_clear (A, E->mod);
  mpres_clear (B, E->mod);
  return r;
}

/* out[j] = psi_{e + j step}, j < L; inv[j] = 1/out[j], j < inv_count */
static int
prog_prefix (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e, int64_t step,
             size_t L, size_t inv_count)
{
  eds_ref A = NULL, B = NULL;
  size_t j;
  if (L == 0)
    return EDS_OK;
  E->nseq++;
  E->seqterms += L;
  if (step != 0 && (-e) % step == 0)
    {
      int64_t j0 = -e / step;
      if (j0 >= 0 && (uint64_t) j0 < L)
        {
          error (E, "progression passes through index 0");
          return E->status;
        }
    }
  if (step == 0 && e == 0)
    {
      error (E, "progression passes through index 0");
      return E->status;
    }
  if (L < 8)
    {
      for (j = 0; j < L; j++)
        psi_single (E, out[j], e + (int64_t) j * step);
      if (inv_count != 0)
        return batch_inv (E, inv, out, inv_count, "short progression");
      return EDS_OK;
    }
  if (get_coef (E, step, &A, &B) != EDS_OK)
    return E->status;
  if (E->mode == 1 || L < 64)
    return prog_proj (E, out, inv, e, step, L, inv_count, A, B, 0);
  return prog_chains (E, out, inv, e, step, L, inv_count, A, B);
}

static int
prog (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e, int64_t step, size_t L)
{
  return prog_prefix (E, out, inv, e, step, L, inv != NULL ? L : 0);
}

/* ------------------------------------------------------------------ */
/* middle product                                                      */

static spv_size_t
next_pow2 (size_t L)
{
  spv_size_t l = 1;
  while (l < L)
    l <<= 1;
  return l;
}

static spv_size_t
middle_length (size_t minimum)
{
#ifdef ECM_EDS_GW_CORE
  return (spv_size_t) polymult_fft_size (minimum);
#else
  return next_pow2 (minimum);
#endif
}

/* ---- parallel helpers (OpenMP; sequential when E->nthr == 1) ---- */

#ifndef ECM_EDS_GW_CORE
static void
norm_vec (eds_t *E, mpres_t *v, size_t n)
{
  long i;
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (PAR (E, n)) num_threads (E->nthr) schedule (static)
#endif
  for (i = 0; i < (long) n; i++)
    norm (v[i], E);
}

/* r = prod p[i] (r must not be one of the p[i]) */
#endif

#ifdef ECM_EDS_GW_CORE
// run_ranges gives each logical chunk its own scratch, even when the
// same GWNUM helper processes multiple chunks. t2 holds the local product.
static void
merge_products (eds_t *E, mpres_t r, size_t groups)
{
  auto part = E->mod->helper_scratch + 2;
  mpres_set (r, part, E->mod);
  for (size_t i = 1; i < groups; ++i)
    MUL (E, r, r, part + i * helper_scratch_size);
}

// GWNUM's contiguous rows and the indirect home tables support the same
// indexing. Reduce the former directly instead of rebuilding a pointer list.
template<class Rows>
static void
prod_p (eds_t *E, mpres_t r, Rows p, size_t n)
#else
static void
prod_p (eds_t *E, mpres_t r, eds_ref *p, size_t n)
#endif
{
  size_t i;
  if (n == 0)
    {
      mpres_set (r, E->one, E->mod);
      return;
    }
#ifdef ECM_EDS_GW_CORE
  const size_t chunk = 256;
  const size_t groups = MIN ((size_t) E->mod->context->pm.max_num_threads, n / chunk);
  if (groups >= 2)
    {
      run_ranges (E, n, chunk, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
        mpres_set (W->t2, p[lo], W->mod);
        for (size_t j = lo + 1; j < hi; j++)
          MUL (W, W->t2, W->t2, p[j]);
        return EDS_OK;
      });
      merge_products (E, r, groups);
      return;
    }
#endif
  if (!PAR (E, n))
    {
      mpres_set (r, p[0], E->mod);
      for (i = 1; i < n; i++)
        MUL (E, r, r, p[i]);
      return;
    }
  {
    int nt = E->nthr, g;
    mpres_t *part = vec_init (nt, E);
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for num_threads (nt) schedule (static, 1)
#endif
    for (g = 0; g < nt; g++)
      {
        eds_t *W = WK (E);
        size_t lo = n * (size_t) g / nt, hi = n * (size_t) (g + 1) / nt, j;
        mpres_set (part[g], W->one, W->mod);
        for (j = lo; j < hi; j++)
          MUL (W, part[g], part[g], p[j]);
      }
    workers_merge (E);
    mpres_set (r, part[0], E->mod);
    for (g = 1; g < nt; g++)
      MUL (E, r, r, part[g]);
    vec_clear (part, nt, E);
  }
}

static void
prod_vec (eds_t *E, mpres_t r, mpres_t *v, size_t n)
{
#ifdef ECM_EDS_GW_CORE
  prod_p (E, r, v, n);
#else
  eds_ref *p = (eds_ref *) malloc ((n ? n : 1) * sizeof (eds_ref));
  size_t i;
  for (i = 0; i < n; i++)
    p[i] = v[i];
  prod_p (E, r, p, n);
  free (p);
#endif
}

/* in place: v[i] <- v[0] * ... * v[i] */
static void
prefix_prod (eds_t *E, mpres_t *v, size_t n)
{
  size_t i;
#ifdef ECM_EDS_GW_CORE
  const size_t chunk = 256;
  const size_t groups = MIN ((size_t) E->mod->context->pm.max_num_threads, n / chunk);
  if (groups >= 2)
    {
      mpres_t *off = vec_init (groups, E);
      run_ranges (E, n, chunk, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
        for (size_t j = lo + 1; j < hi; j++)
          MUL (W, v[j], v[j], v[j - 1]);
        return EDS_OK;
      });
      mpres_set (off[1], v[n / groups - 1], E->mod);
      for (i = 2; i < groups; i++)
        MUL (E, off[i], off[i - 1], v[n * i / groups - 1]);
      run_ranges (E, n, chunk, false, [&] (eds_t *W, size_t lo, size_t hi, size_t g) {
        if (g != 0)
          for (size_t j = lo; j < hi; j++)
            MUL (W, v[j], v[j], off[g]);
        return EDS_OK;
      });
      vec_clear (off, groups, E);
      return;
    }
#endif
  if (!PAR (E, n))
    {
      for (i = 1; i < n; i++)
        MUL (E, v[i], v[i], v[i - 1]);
      return;
    }
  {
    int nt = E->nthr, g;
    mpres_t *off = vec_init (nt, E);
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for num_threads (nt) schedule (static, 1)
#endif
    for (g = 0; g < nt; g++)
      {
        eds_t *W = WK (E);
        size_t lo = n * (size_t) g / nt, hi = n * (size_t) (g + 1) / nt, j;
        for (j = lo + 1; j < hi; j++)
          MUL (W, v[j], v[j], v[j - 1]);
      }
    mpres_set (off[0], E->one, E->mod);
    for (g = 1; g < nt; g++)
      MUL (E, off[g], off[g - 1], v[n * (size_t) g / nt - 1]);
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for num_threads (nt) schedule (static, 1)
#endif
    for (g = 1; g < nt; g++)
      {
        eds_t *W = WK (E);
        size_t lo = n * (size_t) g / nt, hi = n * (size_t) (g + 1) / nt, j;
        for (j = lo; j < hi; j++)
          MUL (W, v[j], v[j], off[g]);
      }
    workers_merge (E);
    vec_clear (off, nt, E);
  }
}

#ifndef ECM_EDS_GW_CORE
/* NTT steps of mpzspv_mul_ntt, parallel over the small primes */
static void
ntt_steps (eds_t *E, mpzspv_t r, mpzspv_t x, spv_size_t lenx, mpzspv_t y,
           spv_size_t leny, spv_size_t l, int steps)
{
  int i, sp_num = (int) E->mpzspm->sp_num;
  spv_size_t log2_l = ceil_log2 (l);
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (E->nthr > 1 && l >= 4096) num_threads (E->nthr) schedule (dynamic, 1)
#endif
  for (i = 0; i < sp_num; i++)
    {
      spv_size_t j;
      spm_t spm = E->mpzspm->spm[i];
      spv_t spvr = r[i], spvx = x[i], spvy = y[i];
      if (steps & NTT_MUL_STEP_FFT1)
        {
          for (j = l; j < lenx; j += l)
            spv_add (spvx, spvx, spvx + j, l, spm->sp);
          if (l > lenx)
            spv_set_zero (spvx + lenx, l - lenx);
          spv_ntt_gfp_dif (spvx, log2_l, spm);
        }
      if (steps & NTT_MUL_STEP_FFT2)
        {
          for (j = l; j < leny; j += l)
            spv_add (spvy, spvy, spvy + j, l, spm->sp);
          if (l > leny)
            spv_set_zero (spvy + leny, l - leny);
          spv_ntt_gfp_dif (spvy, log2_l, spm);
        }
      if (steps & NTT_MUL_STEP_MUL)
        spv_pwmul (spvr, spvx, spvy, l, spm->sp, spm->mul_c);
      if (steps & NTT_MUL_STEP_IFFT)
        {
          spv_ntt_gfp_dit (spvr, log2_l, spm);
          spv_mul_sp (spvr, spvr, spm->sp - (spm->sp - 1) / l, l, spm->sp,
                      spm->mul_c);
        }
    }
}

/* y[i] = (x[off + i] converted from RNS) mod N, i < len */
static void
to_mpzv_mod (eds_t *E, mpzspv_t x, spv_size_t off, mpres_t *y, size_t len)
{
  const size_t CH = 1024;
  long ch, nch = (long) ((len + CH - 1) / CH);
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (PAR (E, len)) num_threads (E->nthr) schedule (dynamic, 4)
#endif
  for (ch = 0; ch < nch; ch++)
    {
      size_t lo = (size_t) ch * CH, hi = MIN (len, lo + CH), i;
      mpzspv_to_mpzv (x, off + lo, y + lo, hi - lo, E->mpzspm);
      for (i = lo; i < hi; i++)
        mpz_mod (y[i], y[i], E->N);
    }
}

typedef struct
{
  mpres_t *coeff;
  mpzspv_t spectrum;
  spv_size_t length;
} middle_source;

/* y[i] = sum_{k<n} u[k] ker[i - k + n - 1], i < M (raw representatives;
   the caller accounts for the Montgomery factor). u is already normalised.
   Keep its spectrum for subsequent shifts from the same home window. */
static void
middle_product (eds_t *E, mpres_t *y, middle_source *source, size_t n, mpres_t *ker,
                size_t M)
{
  mpres_t *u = source->coeff;
  size_t L = n + M - 1, i, k;
  long st;
  E->nconv++;
  norm_vec (E, ker, L);
  if (L < 48 || E->mpzspm == NULL)
    {
      for (i = 0; i < M; i++)
        {
          mpz_set_ui (y[i], 0);
          for (k = 0; k < n; k++)
            mpz_addmul (y[i], u[k], ker[i - k + n - 1]);
          mpz_mod (y[i], y[i], E->N);
        }
      return;
    }
  {
    /* blocked: the targets are split in nb blocks of Mb = lb - n + 1 that
       share the transform of u; lb minimises (1 + 2 nb) transforms of
       length lb plus the extra (nb - 1) n conversions of the overlapping
       kernel slices (cost model of eds_final_cost) */
    spv_size_t l, lb = 0;
    double best = 0., sp = (double) E->mpzspm->sp_num;
    mpzspv_t K;
    size_t i0, Mb, nb;
    for (l = next_pow2 (n + 1); l <= next_pow2 (L); l <<= 1)
      {
        double c;
        Mb = l - n + 1;
        nb = (M + Mb - 1) / Mb;
        c = (1.0 + 2.0 * nb) * sp * (double) l * log2 ((double) l) * EDS_CN
            + (double) (nb - 1) * n * EDS_CI * E->t_mul;
        if (lb == 0 || c < best)
          {
            lb = l;
            best = c;
          }
      }
    Mb = lb - n + 1;
    ASSERT_ALWAYS (lb <= E->ntt_max);
    if (source->length != lb)
      {
        if (source->spectrum != NULL)
          mpzspv_clear (source->spectrum, E->mpzspm);
        st = cputime ();
        source->spectrum = mpzspv_init (lb, E->mpzspm);
        ASSERT_ALWAYS (source->spectrum != NULL);
        source->length = lb;
        mpzspv_from_mpzv (source->spectrum, 0, u, n, E->mpzspm);
        E->t_crt += elltime (st, cputime ());
        st = cputime ();
        ntt_steps (E, source->spectrum, source->spectrum, n, source->spectrum,
                   n, lb, NTT_MUL_STEP_FFT1);
        E->t_ntt += elltime (st, cputime ());
      }
    else
      E->source_reuses++;
    K = mpzspv_init (lb, E->mpzspm);
    ASSERT_ALWAYS (K != NULL);
    for (i0 = 0; i0 < M; i0 += Mb)
      {
        size_t Mj = MIN (Mb, M - i0), Lj = n + Mj - 1;
        E->convlen += lb;
        st = cputime ();
        mpzspv_from_mpzv (K, 0, ker + i0, Lj, E->mpzspm);
        E->t_crt += elltime (st, cputime ());
        st = cputime ();
        ntt_steps (E, K, source->spectrum, n, K, Lj, lb, NTT_MUL_STEP_FFT2 | NTT_MUL_STEP_MUL
                   | NTT_MUL_STEP_IFFT);
        E->t_ntt += elltime (st, cputime ());
        st = cputime ();
        to_mpzv_mod (E, K, n - 1, y + i0, Mj);
        E->t_crt += elltime (st, cputime ());
      }
    mpzspv_clear (K, E->mpzspm);
  }
}

static void
middle_clear (eds_t *E, middle_source *source)
{
  if (source->spectrum != NULL)
    mpzspv_clear (source->spectrum, E->mpzspm);
}
#else
typedef struct
{
  mpres_t *coeff;
  gwarray spectrum;
  spv_size_t length;
  int cache;
  bool reuse_home;
  bool fixed_spectrum;
  bool first_prepared;
} middle_source;

static void
middle_clear (eds_t *E, middle_source *source)
{
  gwfree_array (&E->mod->context->gw, source->spectrum);
  source->spectrum = NULL;
  source->length = 0;
}

static void
middle_chunk (eds_t *E, mpres_t *out, middle_source *source, size_t n,
              mpres_t *kernel, size_t count, size_t length, bool defer_unfft = false)
{
  const bool reused = gw_middle (E->mod, reinterpret_cast<gwarray> (out),
      reinterpret_cast<gwarray> (source->coeff), &source->spectrum,
      &source->length, n, reinterpret_cast<gwarray> (kernel), count, length, source->cache, source->fixed_spectrum, defer_unfft);
  E->source_reuses += reused && !source->first_prepared;
  source->first_prepared = false;
  E->nconv++;
  E->convlen += length;
}

static void
middle_product (eds_t *E, mpres_t *out, middle_source *source, size_t n,
                mpres_t *kernel, size_t count)
{
  const size_t length = middle_length (n + count - 1);
  middle_chunk (E, out, source, n, kernel, count, length);
}
#endif

/* ------------------------------------------------------------------ */
/* R_k table: IF[k] = 1/prod_{d=1..k} psi_{dD}                          */

#ifdef ECM_EDS_GW_CORE
static void
transform_IF (eds_t *E, size_t first, size_t count)
{
  if (E->mod->context->pm.max_num_threads > 1 && count >= 512)
    run_ranges (E, count, 256, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
      for (size_t i = first + lo; i < first + hi; i++)
        gwfft (W->mod->arithmetic, *E->IF[i], *E->IF[i]);
      return EDS_OK;
    });
}
#endif

static int
make_IF (eds_t *E, size_t nmax)
{
  mpres_t *seq;
  size_t k, slots = nmax - 1;
  E->IF = vec_init (nmax, E);
  E->nIF = nmax;
  {
    int i;
    for (i = 0; i < E->nthr && E->wk != NULL; i++)
      {
        E->wk[i]->IF = E->IF;
        E->wk[i]->nIF = nmax;
      }
  }
  mpres_set (E->IF[0], E->one, E->mod);
  if (nmax <= 1)
    return EDS_OK;
#ifdef ECM_EDS_GW_CORE
  if (E->keep_lag)
    slots = nmax;
#endif
  seq = vec_init (slots, E);
  /* IF[1..] temporarily holds 1/psi_{dD} */
  if (prog (E, seq, E->IF + 1, E->D, E->D, nmax - 1) != EDS_OK)
    {
      vec_clear (seq, slots, E);
      return E->status;
    }
#ifdef ECM_EDS_GW_CORE
  if (E->keep_lag && !E->dead->n)
    {
      // The final four rows stay in their original form. Save the
      // preceding inverses before the prefix products overwrite them.
      const size_t skip = nmax - 1 - 4 * E->mod->final_lanes;
      run_ranges (E, skip, 256, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k)
          mpres_set (seq[k], E->IF[k + 1], W->mod);
        return EDS_OK;
      });
      E->saved_lag = seq;
    }
  else
#endif
    vec_clear (seq, slots, E);
#ifdef ECM_EDS_GW_CORE
  // Every home shift has at most phi/2 source terms. Leave the
  // remaining inverses intact until the delay ring can be allocated.
  if (E->deferred_inverses)
    nmax /= 2;
#endif
  prefix_prod (E, E->IF, nmax);
#ifdef ECM_EDS_GW_CORE
  transform_IF (E, 0, nmax);
#endif
  (void) k;
  return EDS_OK;
}

#ifndef ECM_EDS_GW_CORE
/* 1/R_k, R_k = prod_{j!=k, j<n} psi_{(k-j)D} = F_k F_{n-1-k} (-1)^{n-1-k} */
static void
inv_R (eds_t *E, mpres_t r, size_t k, size_t n)
{
  MUL (E, r, E->IF[k], E->IF[n - 1 - k]);
  if ((n - 1 - k) & 1)
    mpres_neg (r, r, E->mod);
}

#else
static void
gw_shift_source (eds_t *E, mpres_t *out, mpres_t *values, size_t n, eds_ref scale)
{
  // Reflected coefficients have the same inverse product, up to sign.
  run_ranges (E, (n + 1) / 2, 128, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
    for (size_t k = lo; k < hi; ++k)
      {
        size_t first = k, second = n - 1 - k;
        if (n % 2 == 0 && (second & 1))
          std::swap (first, second);
        MUL (W, W->t0, E->IF[first], E->IF[second]);
        if (scale)
          {
            mpres_mul_read (W->t0, W->t0, scale, W->mod);
            W->nmul++;
          }
        if (second & 1)
          mpres_neg (W->t0, W->t0, W->mod);
        MUL (W, out[first], W->t0, values[first]);
        if (second != first)
          {
            if (n % 2 == 0)
              mpres_neg (W->t0, W->t0, W->mod);
            MUL (W, out[second], W->t0, values[second]);
          }
      }
    return EDS_OK;
  });
}
#endif

/* ------------------------------------------------------------------ */
/* the shift (I3)                                                      */

/* out[i] = Theta_S[w0 + iD], i < M, from T[j] = Theta_S[v0 + jD], j < n,
   S symmetric (sum 0), |S| = n.  If scaled != 0, out[i] is only correct up
   to a factor that is a unit modulo every prime for which all inversions
   succeeded (used by the final shift, whose outputs are only multiplied). */
static int
shift (eds_t *E, mpres_t *out, mpres_t *T, size_t n, int64_t v0, int64_t w0,
       size_t M, middle_source *source)
{
  double t1, t2;
  int64_t c, delta, D = E->D;
  size_t L = n + M - 1, Ls, inverse_count, i, k;
  mpres_t *seq, *sinv, *bseq = NULL, *ker;
#ifdef ECM_EDS_GW_CORE
  mpres_t *kernel_tail = NULL;
#endif
  eds_ref *a, *b;
  int r;

  if (E->status != EDS_OK)
    return E->status;
  if (n > E->nIF)
    {
      error (E, "shift: R table too small");
      return E->status;
    }
  /* c = -(n v0 + D n (n - 1) / 2): both terms checked in double precision
     (far from the bound in practice), then summed exactly in 64 bits */
  t1 = (double) n * (double) v0;
  t2 = (double) D * ((double) n * (double) (n - 1) / 2.0);
  if (fabs (t1) > 0x1p60 || fabs (t2) > 0x1p60
      || fabs (t1 + t2) > (double) (INT64_MAX / 4))
    {
      error (E, "shift: c out of range");
      return E->status;
    }
  c = -((int64_t) n * v0 + D * (int64_t) (n * (n - 1) / 2));
  if (c == 0)
    {
      error (E, "shift: c = 0 (exactly symmetric source window)");
      return E->status;
    }
  delta = w0 - v0;
  /* a(d) = psi_{delta + dD}, d = -(n-1) .. M-1: a target on the source grid
     makes some a(d) = psi_0 */
  if (delta % D == 0)
    {
      int64_t d0 = -delta / D;
      if (d0 >= -(int64_t) (n - 1) && d0 <= (int64_t) M - 1)
        {
          error (E, "shift: a target lies on the source grid (psi_0)");
          return E->status;
        }
    }
  a = (eds_ref *) malloc (L * sizeof (eds_ref));
  b = (eds_ref *) malloc (L * sizeof (eds_ref));
  if (c % D == 0 && -c / D >= 0)
    {
      /* b(d) = a(d - c/D): one sequence of length L + off */
      int64_t off = -c / D;
      Ls = L + (size_t) off;
      seq = vec_init (Ls, E);
#ifdef ECM_EDS_GW_CORE
      inverse_count = L;
      // For the even home window, b[i] = a[i+n]. The first M-1
      // kernel entries are also the successive output product ratios.
      // Put their inverses straight in out[1..M), then replace them
      // with the ratios. Only the n trailing kernel entries need storage.
      if (off == (int64_t) n)
        {
          kernel_tail = vec_init (n, E);
          // Reserve the GWNUM array header for the library's spectrum
          // check. The view owns only pointers, never the residues.
          auto *header = (gwarray_header *) calloc (1, sizeof (gwarray_header) + L * sizeof (mpres_t));
          sinv = reinterpret_cast<mpres_t *> (header + 1);
          for (i = 0; i < M - 1; ++i)
            *sinv[i] = *out[i + 1];
          for (i = 0; i < n; ++i)
            *sinv[M - 1 + i] = *kernel_tail[i];
        }
      else
        sinv = vec_init (inverse_count, E);
#else
      inverse_count = Ls;
      sinv = vec_init (inverse_count, E);
#endif
      long st = cputime ();
      E->nmul_seqb -= E->nmul;
      r = prog_prefix (E, seq, sinv, delta - (int64_t) (n - 1) * D, D, Ls, inverse_count);
      E->nmul_seqb += E->nmul;
      E->tb_seq += elltime (st, cputime ());
      for (i = 0; i < L; i++)
        {
          a[i] = seq[i];
          b[i] = seq[i + off];
        }
    }
  else
    {
      Ls = inverse_count = L;
      seq = vec_init (Ls, E);
      sinv = vec_init (Ls, E);
      bseq = vec_init (L, E);
      long st = cputime ();
      E->nmul_seqb -= E->nmul;
      r = prog (E, seq, sinv, delta - (int64_t) (n - 1) * D, D, L);
      if (r == EDS_OK)
        r = prog (E, bseq, NULL, delta - c - (int64_t) (n - 1) * D, D, L);
      E->nmul_seqb += E->nmul;
      E->tb_seq += elltime (st, cputime ());
      for (i = 0; i < L; i++)
        {
          a[i] = seq[i];
          b[i] = bseq[i];
        }
    }
  if (r != EDS_OK)
    goto done;
  if (source->coeff == NULL)
    {
      /* This scale depends on the source window only. An inverse already
         valid modulo the live cofactor stays valid if that cofactor shrinks. */
      psi_single (E, E->t2, -c);
      if (inv1 (E, E->t3, E->t2, "inverse of psi_{-c}") != EDS_OK)
        {
          r = E->status;
          goto done;
        }
      MUL (E, E->t3, E->t3, E->rawone);
#ifdef ECM_EDS_GW_CORE
      source->coeff = source->reuse_home ? T : vec_init (n, E);
      gwfft (E->mod->arithmetic, *E->t3, *E->t3);
      gw_shift_source (E, source->coeff, T, n, E->t3);
#else
      source->coeff = vec_init (n, E);
      long kk;
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (PAR (E, n)) num_threads (E->nthr) schedule (static)
#endif
      for (kk = 0; kk < (long) n; kk++)
        {
          eds_t *W = WK (E);
          eds_ref u = source->coeff[kk];
          inv_R (W, u, (size_t) kk, n);
          MUL (W, u, u, E->t3);
          MUL (W, u, u, T[kk]);
          norm (u, W);
        }
      workers_merge (E);
#endif
    }
#ifdef ECM_EDS_GW_CORE
  prod_p (E, out[0], a, n);
  if (!kernel_tail)
    run_ranges (E, M - 1, 256, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
      for (size_t i = lo + 1; i <= hi; i++)
        MUL (W, out[i], a[i + n - 1], sinv[i - 1]);
      return EDS_OK;
    });
  run_ranges (E, L, 256, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
    for (size_t i = lo; i < hi; i++)
      MUL (W, sinv[i], b[i], sinv[i]);
    return EDS_OK;
  });
  E->peak_res = MAX (E->peak_res, Ls + (kernel_tail ? n : inverse_count) + (bseq ? L : 0) + n + M);
  vec_clear (bseq, L, E);
  bseq = NULL;
  middle_product (E, seq, source, n, sinv, M);
  prefix_prod (E, out, M);
  run_ranges (E, M, 256, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
    for (size_t i = lo; i < hi; i++)
      MUL (W, out[i], out[i], seq[i]);
    return EDS_OK;
  });
#else
  ker = vec_init (L, E);
  {
    long ii;
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (PAR (E, L)) num_threads (E->nthr) schedule (static)
#endif
    for (ii = 0; ii < (long) L; ii++)
      {
        eds_t *W = WK (E);
        MUL (W, ker[ii], b[ii], sinv[ii]);
      }
    workers_merge (E);
    E->peak_res = MAX (E->peak_res, 2 * Ls + L + (bseq ? L : 0) + n + M);
    middle_product (E, out, source, n, ker, M);
    /* out_i *= P_i = prod_{j<n} a(i - j)  (a index i - j + n - 1):
       ker[0] = P_0, ker[i] = a(i+n-1)/a(i-1), then prefix products */
    prod_p (E, ker[0], a, n);
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (PAR (E, M)) num_threads (E->nthr) schedule (static)
#endif
    for (ii = 1; ii < (long) M; ii++)
      {
        eds_t *W = WK (E);
        MUL (W, ker[ii], a[ii + n - 1], sinv[ii - 1]);
      }
    prefix_prod (E, ker, M);
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (PAR (E, M)) num_threads (E->nthr) schedule (static)
#endif
    for (ii = 0; ii < (long) M; ii++)
      {
        eds_t *W = WK (E);
        MUL (W, out[ii], out[ii], ker[ii]);
      }
    workers_merge (E);
  }
  vec_clear (ker, L, E);
#endif
  (void) i;
  (void) k;
done:
  vec_clear (seq, Ls, E);
#ifdef ECM_EDS_GW_CORE
  if (kernel_tail)
    {
      free (reinterpret_cast<gwarray_header *> (sinv) - 1);
      vec_clear (kernel_tail, n, E);
    }
  else
#endif
    vec_clear (sinv, inverse_count, E);
  if (bseq != NULL)
    vec_clear (bseq, L, E);
  free (a);
  free (b);
  return r == EDS_OK ? E->status : r;
}

/* ------------------------------------------------------------------ */
/* sumset decomposition and the build (I4)                             */

typedef struct
{
  int64_t s;
  int f;
} summand_t;

static int
odd_primes (int64_t D, int64_t *ps)
{
  int64_t d = D / 2, q;
  int np = 0;
  for (q = 3; q <= d / q; q += 2)
    if (d % q == 0)
      {
        ps[np++] = q;
        d /= q;
        if (d % q == 0)
          return -1;            /* not squarefree */
      }
  if (d > 1)
    ps[np++] = d;
  return np;
}

/* returns the number of summands, or -1 if D is unsuitable */
static int
summands (int64_t D, summand_t *sm)
{
  int64_t ps[32];
  int np, i, ns = 0;
  if (D < 6 || D % 4 != 2)
    return -1;
  np = odd_primes (D, ps);
  if (np <= 0)
    return -1;
  for (i = 0; i < np; i++)
    {
      int64_t p = ps[i], s = D / p, m = p - 1, q;
      for (q = 2; q <= m / q; q++)
        while (m % q == 0)
          {
            m /= q;
            sm[ns].s = s * m;
            sm[ns].f = (int) q;
            ns++;
          }
      if (m > 1)
        {
          sm[ns].s = s;
          sm[ns].f = (int) m;
          ns++;
        }
    }
  /* odd f first (largest first), f = 2 last */
  for (i = 1; i < ns; i++)
    {
      summand_t x = sm[i];
      int j = i - 1;
      while (j >= 0 && ((sm[j].f == 2 && x.f != 2) ||
                        ((sm[j].f == 2) == (x.f == 2) && sm[j].f < x.f)))
        {
          sm[j + 1] = sm[j];
          j--;
        }
      sm[j + 1] = x;
    }
  return ns;
}

static int64_t
eulerphi_D (int64_t D)
{
  int64_t ps[32], ph = 1;
  int np = odd_primes (D, ps), i;
  for (i = 0; i < np; i++)
    ph *= ps[i] - 1;
  return ph;
}

static int64_t
zmax_D (int64_t D)
{
  summand_t sm[EDS_MAXSUM];
  int ns = summands (D, sm), i;
  int64_t z = 0;
  for (i = 0; i < ns; i++)
    z += sm[i].s * (sm[i].f - 1);
  return z;
}

static int64_t
window (size_t n)
{
  return (n % 2 == 0) ? -(int64_t) (n / 2) + 1 : -(int64_t) ((n - 1) / 2);
}

typedef struct
{
  int64_t k0;
  size_t n;
  mpres_t *T;        /* T[i] = Theta_S[(2(k0+i)+1) h], |S| = n */
} home_t;

#ifdef ECM_EDS_GW_CORE
static constexpr size_t eds_wide_bits = 196608;

static bool
split_home_shift (size_t phi)
{
  return phi >= 4096 && phi % 4 == 0;
}
#endif

/* out[i] = Theta_S[(2(kstart+i)+1)h], i < cnt, from the home window H */
static int
get_home (eds_t *E, mpres_t *out, home_t *H, int64_t kstart, size_t cnt,
          middle_source *source)
{
  int64_t h = E->D / 2, k, r, rmax = INT64_MIN, rbeg = H->k0 + (int64_t) H->n;
  int sign = (H->n % 2) ? -1 : 1;
  mpres_t *ext = NULL;
  size_t i, Mext = 0;
  for (i = 0; i < cnt; i++)
    {
      k = kstart + (int64_t) i;
      r = (k >= H->k0) ? k : -1 - k;
      ASSERT_ALWAYS (r >= H->k0);
      if (r >= rbeg && r > rmax)
        rmax = r;
    }
  if (rmax >= rbeg)
    {
      Mext = (size_t) (rmax - rbeg + 1);
      ext = vec_init (Mext, E);
      if (shift (E, ext, H->T, H->n, (2 * H->k0 + 1) * h, (2 * rbeg + 1) * h,
                 Mext, source) != EDS_OK)
        {
          vec_clear (ext, Mext, E);
          return E->status;
        }
    }
  for (i = 0; i < cnt; i++)
    {
      int sg = 1;
      k = kstart + (int64_t) i;
      if (k >= H->k0)
        r = k;
      else
        {
          r = -1 - k;
          sg = sign;
        }
      if (r < rbeg)
        mpres_set (out[i], H->T[r - H->k0], E->mod);
      else
        mpres_set (out[i], ext[r - rbeg], E->mod);
      if (sg < 0)
        mpres_neg (out[i], out[i], E->mod);
    }
  if (ext != NULL)
    vec_clear (ext, Mext, E);
  return EDS_OK;
}

/* Theta_Z on the home window; Z = Z(D) */
static int
build_home (eds_t *E, home_t *H)
{
  summand_t sm[EDS_MAXSUM];
  int ns = summands (E->D, sm), si, ai;
  int64_t h = E->D / 2;
  size_t n = 1;
  H->T = NULL;
  H->n = 1;
  H->k0 = 0;
  for (si = 0; si < ns && E->status == EDS_OK && !stop_requested (E); si++)
    {
      int64_t s = sm[si].s;
      int f = sm[si].f;
      size_t n2 = n * (size_t) f;
      int64_t k0n = window (n2);
      int sign = (n % 2) ? -1 : 1;
      int first = 1;
      middle_source source = {0};
#ifdef ECM_EDS_GW_CORE
      source.cache = f >= 5;
      source.reuse_home = f == 2;
      /* The first shifted row can use the workspace before allocating
         the destination home window. */
      mpres_t *newT = NULL;
#else
      mpres_t *newT = vec_init (n2, E);
#endif
      for (ai = 1; ai <= f && E->status == EDS_OK && !stop_requested (E); ai++)
        {
          int64_t a = s * (2 * ai - f - 1);
          if (a < 0)
            continue;
          if (a == 0)
            {
              mpres_t *vals = vec_init (n2, E);
              if (H->T == NULL)
                prog (E, vals, NULL, (2 * k0n + 1) * h, E->D, n2);
              else
                get_home (E, vals, H, k0n, n2, &source);
              if (E->status == EDS_OK)
                {
#ifdef ECM_EDS_GW_CORE
                  if (first && !newT)
                    {
                      newT = vals;
                      vals = NULL;
                    }
                  else
                    {
                      if (!newT)
                        newT = vec_init (n2, E);
                      run_ranges (E, n2, 256, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
                        for (size_t ii = lo; ii < hi; ++ii)
                          {
                            if (first)
                              residue_move (W, newT[ii], vals[ii]);
                            else
                              MUL (W, newT[ii], newT[ii], vals[ii]);
                          }
                        return EDS_OK;
                      });
                    }
#else
                  long ii;
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (PAR (E, n2)) num_threads (E->nthr) schedule (static)
#endif
                  for (ii = 0; ii < (long) n2; ii++)
                    {
                      eds_t *W = WK (E);
                      if (first)
                        residue_move (W, newT[ii], vals[ii]);
                      else
                        MUL (W, newT[ii], newT[ii], vals[ii]);
                    }
                  workers_merge (E);
#endif
                }
              first = 0;
              if (vals)
                vec_clear (vals, n2, E);
            }
          else
            {
              int64_t jlo = MIN (k0n, -1 - (k0n + (int64_t) n2 - 1));
              int64_t jhi = MAX (k0n + (int64_t) n2 - 1, -1 - k0n);
              size_t M = (size_t) (jhi - jlo + 1);
              int64_t w0 = (2 * jlo + 1) * h - a;
              mpres_t *vals = vec_init (M, E);
              if (H->T == NULL)
                prog (E, vals, NULL, w0, E->D, M);
#ifdef ECM_EDS_GW_CORE
              else if (si + 1 == ns && E->mod->tile_last_home)
                {
                  // Keep the reflected output row, but build its sequence
                  // and inverse workspaces for one half at a time.
                  ASSERT_ALWAYS (f == 2 && first);
                  size_t half = M / 2;
                  outputf (OUTPUT_VERBOSE, "EDS GWNUM: last home shift in two tiles of %zu terms\n", half);
                  shift (E, vals, H->T, H->n, (2 * H->k0 + 1) * h, w0, half, &source);
                  if (E->status == EDS_OK && !stop_requested (E))
                    shift (E, vals + half, H->T, H->n, (2 * H->k0 + 1) * h,
                           w0 + (int64_t) half * E->D, M - half, &source);
                }
#endif
              else
                shift (E, vals, H->T, H->n, (2 * H->k0 + 1) * h, w0, M, &source);
              if (E->status == EDS_OK)
                {
#ifdef ECM_EDS_GW_CORE
                  if (!newT)
                    newT = vec_init (n2, E);
                  // Each reflected pair has the same multiplier. Assign both
                  // outputs to one helper, since GWNUM can transform vals in place.
                  size_t positive = (size_t) -k0n;
                  run_ranges (E, n2 - positive, 256, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
                    for (size_t ii = positive + lo; ii < positive + hi; ++ii)
                      {
                        int64_t k = k0n + (int64_t) ii;
                        int64_t reflected = -1 - k;
                        MUL (W, W->t0, vals[k - jlo], vals[reflected - jlo]);
                        if (sign < 0)
                          mpres_neg (W->t0, W->t0, W->mod);
                        auto apply = [&] (size_t pos) {
                          if (first)
                            mpres_set (newT[pos], W->t0, W->mod);
                          else
                            MUL (W, newT[pos], newT[pos], W->t0);
                        };
                        apply (ii);
                        if (reflected >= k0n)
                          apply ((size_t) (reflected - k0n));
                      }
                    return EDS_OK;
                  });
#else
                  long ii;
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, n2)) num_threads (E->nthr) schedule (static)
#endif
                  for (ii = 0; ii < (long) n2; ii++)
                    {
                      eds_t *W = WK (E);
                      int64_t k = k0n + (int64_t) ii;
                      eds_ref lo = vals[k - jlo], hi = vals[-1 - k - jlo];
                      MUL (W, W->t0, lo, hi);
                      if (sign < 0)
                        mpres_neg (W->t0, W->t0, W->mod);
                      if (first)
                        mpres_set (newT[ii], W->t0, W->mod);
                      else
                        MUL (W, newT[ii], newT[ii], W->t0);
                    }
                  workers_merge (E);
#endif
                }
              first = 0;
              vec_clear (vals, M, E);
            }
        }
#ifdef ECM_EDS_GW_CORE
      if (source.coeff != H->T)
#endif
        vec_clear (source.coeff, n, E);
      middle_clear (E, &source);
#ifdef ECM_EDS_GW_CORE
      if (!newT)
        break;
#endif
      if (H->T != NULL)
        vec_clear (H->T, H->n, E);
      H->T = newT;
      H->n = n2;
      H->k0 = k0n;
      n = n2;
      if (E->status == EDS_OK)
        eds_progress (E, ECM_GW_BATCH, (uint64_t) si + 1, (uint64_t) ns);
    }
  return E->status;
}

/* ------------------------------------------------------------------ */
/* the final shift: Theta_Z (home window) onto giant steps [ms, me)    */

#ifdef ECM_EDS_GW_CORE
static size_t
preferred_final_lanes (size_t bits, int64_t phi, int64_t shifts, unsigned threads)
{
  // Cold-start ordering only. Explicit plans bypass these preferences.
  if (shifts < 1024)
    return 0;
  if (threads == 1)
    return 64;
  // Ensure every thread has at least group_min (16) lanes so high-core hosts
  // (e.g. 24T/48T EPYC) keep all helpers saturated in streamed batch inversion.
  if (threads >= 32 && shifts >= 262144)
    return 2048;
  if (threads >= 16 && shifts >= 131072)
    return 1024;
  if (threads >= 8 && shifts >= 65536)
    return 512;
  if (threads >= 4 && bits >= 98304 && bits < eds_wide_bits && shifts >= 131072)
    return 512;
  if (bits >= 16384 && shifts >= 8192 && (bits < eds_wide_bits || shifts >= 16 * phi))
    return 256;
  return 128;
}

// Only the final shift discards every output after multiplying it into
// the accumulator. Normalize one non-monic coefficient at a time into
// hot scratch. The GMP edge checks may already have normalized two.
static void
reduce_middle (eds_t *E, mpres_t *y, size_t count)
{
  constexpr size_t chunk = 256;
  const size_t groups = MIN ((size_t) E->mod->context->pm.max_num_threads, count / chunk);
  run_ranges (E, count, chunk, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
    auto gw = W->mod->arithmetic;
    gwunfft2 (gw, *y[lo], *W->t2, GWMUL_STARTNEXTFFT);
    for (size_t i = lo + 1; i < hi; ++i)
      {
        gwunfft2 (gw, *y[i], *W->t0, GWMUL_STARTNEXTFFT);
        gwmul3 (gw, *W->t2, *W->t0, *W->t2, GWMUL_STARTNEXTFFT);
        ++W->nmul;
      }
    return EDS_OK;
  });
  // A single range runs on E itself.
  if (groups > 1)
    merge_products (E, E->t2, groups);
  auto gw = E->mod->arithmetic;
  if (gw_test_for_error (gw) || gw_get_maxerr (gw) > 0.40)
    throw std::runtime_error ("GWNUM EDS product arithmetic failed roundoff checking");
}

/* Four rows of interleaved recurrences share their inversions. Keep the
   next four rows across convolution boundaries, so each block consumes
   the same progression without restarting its scalar ladders. */
struct final_progression
{
  static constexpr size_t group_min = 16, max_lanes = eds_max_lanes;
  size_t lanes, total, emitted = 0, used = 0, ready = 0;
  size_t shared_batches = 0, streamed_batches = 0;
  mpres_t *coefficients = NULL;
  size_t stream_groups = 0;
  double shared_inverse_seconds = 0;
  mpres_t *rows = NULL, *next = NULL, *inverse = NULL;
  mpres_t *segment = NULL, *segment_prefix = NULL;
  eds_ref A = NULL, B = NULL;

  // Prefix products are consumed before compute_rows overwrites next.
  static constexpr size_t workspace_rows = 12;

  void consume (size_t count)
  {
    used += count;
    emitted += count;
    if (used == ready)
      std::swap (rows, next);
  }

  // IF[k] / IF[k-1] is the inverse term needed by the delay ring.
  // Reverse the ratio for the four seed rows, which need psi itself.
  bool recover_table (eds_t *E, mpres_t *lag, size_t n)
  {
    const size_t width = 4 * lanes;
    const size_t skip = n - 1 - width;
    static constexpr size_t batch = eds_table_batch;
    // A deferred prefix leaves the middle of the ring populated.
    // Recover the lower ratios and the four seed rows in one dispatch.
    const size_t gap = E->deferred_inverses, lower = skip - gap;
    int code = run_ranges (E, lower + width, batch, true, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
      std::array<eds_ref, batch> src, dst;
      for (size_t pos = lo; pos < hi;)
        {
          const size_t base = pos < lower ? pos : pos + gap;
          const size_t end = gap && pos < lower ? MIN (hi, lower) : hi;
          const size_t len = MIN (batch, end - pos);
          pos += len;
          for (size_t j = 0; j < len; ++j)
            {
              const size_t k = base + j;
              src[j] = E->IF[k + (k >= skip)];
              dst[j] = lag[k];
            }
          // Back substitution consumes each prefix before overwriting it.
          int r = batch_inv_p (W, dst.data (), src.data (), len, lag + base, NULL);
          if (r != EDS_OK)
            return r;
          for (size_t k = base; k < base + len; ++k)
            MUL (W, lag[k], lag[k], E->IF[k + (k < skip)]);
        }
      return int (EDS_OK);
    });
    return code == EDS_OK;
  }

  void seed (eds_t *E, mpres_t *lag, size_t n)
  {
    const size_t width = 4 * lanes, skip = n - 1 - width;
    rows = vec_init (width, E);
    for (size_t j = 0; j < width; ++j)
      residue_swap (rows[j], lag[skip + j]);
    emitted = skip;
  }

  int start (eds_t *E, int64_t e, int64_t D)
  {
    size_t width = 4 * lanes;
    if (!rows)
      rows = vec_init (width, E);
    next = vec_init (width, E);
    inverse = vec_init (width, E);
    const size_t bits = mpz_sizeinbase (E->N, 2);
    const unsigned nthr = E->mod->context->pm.max_num_threads;
    if ((bits >= eds_wide_bits || (lanes == 512 && nthr <= 8)) && nthr > 1)
      {
        segment = vec_init (lanes / group_min, E);
        segment_prefix = vec_init (lanes / group_min, E);
      }
    int r = emitted ? EDS_OK : prog (E, rows, NULL, e, D, width);
    if (r == EDS_OK)
      r = get_coef (E, (int64_t) lanes * D, &A, &B);
    // Pre-allocate per-group recurrence coefficient pairs so single-pass
    // streamed inversion + recurrence + kernel multiply avoids second dispatch
    // and per-batch allocation across all multi-threaded widths and lane counts.
    const auto &ctx = *E->mod->context;
    if (r == EDS_OK && !segment && ctx.pm.max_num_threads > 1 &&
        lanes >= group_min * 2)
      {
        stream_groups = MIN ((size_t) ctx.pm.max_num_threads, lanes / group_min);
        // Each chunk owns its pair even if a different helper runs it.
        coefficients = vec_init (2 * stream_groups, E);
        for (size_t j = 0; j < stream_groups; ++j)
          {
            mpres_set (coefficients[2 * j], A, E->mod);
            mpres_set (coefficients[2 * j + 1], B, E->mod);
          }
      }
    return r;
  }

  int prepare (eds_t *E, mpres_t *out, size_t capacity, mpres_t *lag,
               size_t delay, size_t &produced)
  {
    size_t width = 4 * lanes, count = MIN (width, total - emitted);
    size_t following = MIN (width, total - emitted - count);
    const size_t warmup = emitted < delay ? MIN (count, delay - emitted) : 0;
    produced = 0;
    // Every index in the block then owns a different slot of the inverse ring.
    const bool fuse_kernel = count <= delay && count - warmup <= capacity;
    const size_t lag_start = emitted % delay;
    auto compute_rows = [&] (eds_t *W, size_t lo, size_t hi, size_t group) {
      if (following == 0)
        return;
      std::optional<Array> local_coeff;
      eds_ref c0 = NULL, c1 = NULL;
      if (coefficients && group < stream_groups)
        {
          c0 = coefficients[2 * group];
          c1 = coefficients[2 * group + 1];
        }
      else
        {
          local_coeff.emplace (*W->mod->arithmetic, 2);
          mpres_set (local_coeff->v, A, W->mod);
          mpres_set (local_coeff->v + 1, B, W->mod);
          c0 = local_coeff->v;
          c1 = local_coeff->v + 1;
        }
      for (size_t lane = lo; lane < hi; ++lane)
        {
          eds_ref a = rows[lane + lanes], b = rows[lane + 2 * lanes];
          eds_ref c = rows[lane + 3 * lanes];
          for (size_t i = lane; i < following; i += lanes)
            {
              MUL (W, W->t0, c, a);
              SQR (W, W->t1, b);
              DIFF_PROD (W, W->t2, W->t0, c0, W->t1, c1, W->t1);
              MUL (W, next[i], W->t2, inverse[i]);
              a = b;
              b = c;
              c = next[i];
            }
        }
    };
    auto gather = [&] (size_t lo, size_t hi, size_t *indices) {
      size_t size = 0;
      for (size_t row = 0; row < count; row += lanes)
        for (size_t lane = lo; lane < hi && row + lane < count; ++lane)
          indices[size++] = row + lane;
      return size;
    };
    auto advance = [&] (eds_t *W, size_t lo, size_t hi, size_t group) {
      std::array<size_t, 4 * max_lanes> index;
      std::array<eds_ref, 4 * max_lanes> src, dst;
      std::array<mpres_t, 4 * max_lanes> pre;
      size_t size = gather (lo, hi, index.data ());
      for (size_t i = 0; i < size; ++i)
        {
          src[i] = rows[index[i]];
          dst[i] = inverse[index[i]];
          pre[i][0] = next[index[i]][0];
        }
      // Each lane's prefix products are dead before its new rows are written.
      int r = batch_inv_p (W, dst.data (), src.data (), size, pre.data (),
                           "final interleaved progression");
      if (r == EDS_OK)
        compute_rows (W, lo, hi, group);
      return r;
    };
    int r = EDS_RETRY;
    bool consumed = false;
    if (E->dead->n == 0 && segment != NULL)
      {
        size_t groups = MIN ((size_t) E->mod->context->pm.max_num_threads, lanes / group_min);
        std::array<eds_ref, max_lanes / group_min> totals, inv_totals;
        run_ranges (E, lanes, group_min, false, [&] (eds_t *W, size_t lo, size_t hi, size_t group) {
          std::array<size_t, 4 * max_lanes> index;
          size_t size = gather (lo, hi, index.data ());
          eds_ref product = size ? rows[index[0]] : E->one;
          for (size_t i = 1; i < size; ++i)
            {
              eds_ref dest = next[index[i]];
              MUL (W, dest, product, rows[index[i]]);
              product = dest;
            }
          totals[group] = product;
          inv_totals[group] = segment[group];
          return EDS_OK;
        });
        /* A single inverse of the segment products supplies all helpers.
           On a nonunit, replay smaller batches for factor recovery. */
        const auto inverse_start = Clock::now ();
        const int result = batch_inv_p (E, inv_totals.data (), totals.data (), groups, segment_prefix, NULL);
        shared_inverse_seconds += seconds (inverse_start);
        ++shared_batches;
        if (result == EDS_OK)
          r = run_ranges (E, lanes, group_min, false, [&] (eds_t *W, size_t lo, size_t hi, size_t group) {
            std::array<size_t, 4 * max_lanes> index;
            size_t size = gather (lo, hi, index.data ());
            if (size)
              {
                mpres_set (W->t0, segment[group], W->mod);
                for (size_t i = size - 1; i > 0; --i)
                  {
                    MUL (W, W->t1, W->t0, rows[index[i]]);
                    eds_ref product = i == 1 ? rows[index[0]] : next[index[i - 1]];
                    MUL (W, inverse[index[i]], W->t0, product);
                    residue_swap (W->t0, W->t1);
                  }
                mpres_set (inverse[index[0]], W->t0, W->mod);
              }
            compute_rows (W, lo, hi, group);
            if (fuse_kernel)
              for (size_t j = 0; j < size; ++j)
                {
                  const size_t i = index[j];
                  size_t pos = lag_start + i;
                  if (pos >= delay)
                    pos -= delay;
                  if (i >= warmup)
                    MUL (W, out[i - warmup], rows[i], lag[pos]);
                  residue_swap (lag[pos], inverse[i]);
                }
            return EDS_OK;
          });
        consumed = r == EDS_OK && fuse_kernel;
      }
    else if (E->dead->n == 0 && coefficients && fuse_kernel &&
             count == width && following == width)
      {
        auto slot = [&] (size_t i) {
          const size_t pos = lag_start + i;
          return pos < delay ? pos : pos - delay;
        };
        r = run_ranges (E, lanes, group_min, true, [&] (eds_t *W, size_t lo, size_t hi, size_t group) {
          // Reverse the prefix traversal. The batch inverse then visits
          // each lane in recurrence order. next[i] is dead as a prefix
          // before that row is computed, even if another group retries.
          eds_ref product = NULL;
          for (size_t lane = hi; lane-- > lo;)
            for (size_t row = 4; row-- > 0;)
              {
                const size_t i = lane + row * lanes;
                if (product)
                  MUL (W, next[i], product, rows[i]);
                else
                  mpres_set (next[i], rows[i], W->mod);
                product = next[i];
              }
          W->ninv++;
          if (!mpres_invert (W->t0, product, W->mod))
            return int (EDS_RETRY);
          auto pair = coefficients + 2 * group;
          for (size_t lane = lo; lane < hi; ++lane)
            {
              eds_ref a = rows[lane + lanes], b = rows[lane + 2 * lanes];
              eds_ref c = rows[lane + 3 * lanes];
              for (size_t i = lane; i < width; i += lanes)
                {
                  const size_t j = i + lanes < width ? i + lanes : lane + 1;
                  if (i + lanes < width || j < hi)
                    {
                      MUL (W, W->t1, W->t0, rows[i]);
                      MUL (W, inverse[i], W->t0, next[j]);
                      residue_swap (W->t0, W->t1);
                    }
                  else
                    mpres_set (inverse[i], W->t0, W->mod);
                  MUL (W, next[i], c, a);
                  SQR (W, W->t1, b);
                  DIFF_PROD (W, W->t2, next[i], pair[0], W->t1, pair[1], W->t1);
                  MUL (W, next[i], W->t2, inverse[i]);
                  if (i >= warmup)
                    MUL (W, out[i - warmup], rows[i], lag[slot (i)]);
                  a = b;
                  b = c;
                  c = next[i];
                }
            }
          return int (EDS_OK);
        });
        // On a nonunit replay, advance still needs the original rows
        // and lag. Only publish new inverses once every chunk succeeded.
        if (r == EDS_OK)
          {
            for (size_t i = 0; i < count; ++i)
              residue_swap (lag[slot (i)], inverse[i]);
            consumed = true;
            ++streamed_batches;
          }
      }
    else if (E->dead->n == 0)
      r = run_ranges (E, lanes, group_min, true, advance);
    if (r == EDS_RETRY)
      {
        E->mod->chain_replays++;
        r = EDS_OK;
        for (size_t lo = 0; lo < lanes && r == EDS_OK; lo += group_min)
          r = advance (E, lo, MIN (lo + group_min, lanes), 0);
      }
    if (r == EDS_OK)
      {
        ready = count;
        used = 0;
        E->seqterms += following;
        if (consumed)
          {
            consume (count);
            produced = count - warmup;
          }
      }
    return r;
  }

  int take_kernel (eds_t *E, mpres_t *out, size_t count, mpres_t *lag, size_t delay)
  {
    for (size_t i = 0; i < count || emitted < delay;)
      {
        if (used == ready)
          {
            if (stop_requested (E))
              return EDS_STOP;
            size_t produced;
            int r = prepare (E, out + i, count - i, lag, delay, produced);
            if (r != EDS_OK)
              return r;
            i += produced;
            if (used == ready)
              continue;
          }
        size_t pos = emitted % delay;
        size_t length = MIN (delay, ready - used);
        if (emitted < delay)
          {
            length = MIN (length, delay - pos);
            for (size_t j = 0; j < length; ++j)
              residue_swap (lag[pos + j], inverse[used + j]);
          }
        else
          {
            length = MIN (length, count - i);
            run_ranges (E, length, 32, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
              for (size_t j = lo; j < hi; ++j)
                {
                  size_t slot = pos + j;
                  if (slot >= delay)
                    slot -= delay;
                  MUL (W, out[i + j], rows[used + j], lag[slot]);
                  residue_swap (lag[slot], inverse[used + j]);
                }
              return EDS_OK;
            });
            i += length;
          }
        consume (length);
      }
    return EDS_OK;
  }

  void clear (eds_t *E)
  {
    vec_clear (rows, 4 * lanes, E);
    vec_clear (next, 4 * lanes, E);
    vec_clear (inverse, 4 * lanes, E);
    vec_clear (segment, lanes / group_min, E);
    vec_clear (segment_prefix, lanes / group_min, E);
    vec_clear (coefficients, 2 * stream_groups, E);
  }
};
#endif

/* acc *= prod_{m in [ms, me)} Theta_Z[(2m+1)h] (up to units), ms >= k0+n.
   Blocks of Mb = l - n + 1 giant steps share the transform of u. */
static int
final_shift (eds_t *E, home_t *H, int64_t ms, int64_t me, spv_size_t l,
             mpres_t acc, long *t_seq, long *t_conv, mpres_t *yout)
{
  size_t n = H->n, Mmax, Mb, L, i, k, W;
  int64_t D = E->D, s0, jbase;
  mpres_t *u, *A, *IA, *ker, *y;
#ifdef ECM_EDS_GW_CORE
  middle_source source = {};
  int64_t start_s0 = ms;
  int64_t saved_s0 = ms;
  long last_ckpt_wall = realtime ();
  if (!yout && !E->mod->checkpoint_path.empty ())
    {
      int64_t resumed_s0 = 0;
      int saved_dead_n = 0;
      Integer saved_acc, saved_df, saved_dr;
      if (eds_checkpoint_read (E->mod, D, (int64_t) n, ms, me, resumed_s0,
                               saved_acc.v, saved_dead_n, saved_df.v, saved_dr.v))
        {
          start_s0 = resumed_s0;
          saved_s0 = resumed_s0;
          mpres_set_z (acc, saved_acc.v, E->mod);
          if (saved_dead_n > 0)
            {
              E->dead->n = saved_dead_n;
              mpz_set (E->dead->found, saved_df.v);
              mpz_set (E->dead->R, saved_dr.v);
              Integer inv_t;
              if (mpz_cmp_ui (E->dead->R, 1) > 0 && mpz_invert (inv_t.v, E->dead->found, E->dead->R))
                {
                  mpz_mul (inv_t.v, inv_t.v, E->dead->found);
                  mpz_mod (inv_t.v, inv_t.v, E->N);
                  mpres_set_z (E->dead->e, inv_t.v, E->mod);
                  mpres_sub (E->dead->ome, E->one, E->dead->e, E->mod);
                }
            }
          E->mod->resumed_from_checkpoint = true;
          outputf (OUTPUT_NORMAL,
                   "EDS GWNUM checkpoint: resumed at giant step s0=%" PRId64 " / [%" PRId64 "..%" PRId64 ") (%.1f%%)\n",
                   start_s0, ms, me, 100.0 * (double) (start_s0 - ms) / (double) (me - ms));
        }
    }
  size_t shifts = (size_t) (me - start_s0);
  long block_start = 0;
  double full_ms = 0, first_ms = 0, tail_ms = 0;
  size_t full_count = 0;
  long prepare_ms = 0, product_ms = 0, seed_ms = 0;
  size_t fused_terms = 0;
  final_progression stream{E->mod->final_lanes, shifts + 2 * n - 1};
  mpres_t *lag = NULL;
  long st;
#else
  mpzspv_t Uh = NULL, Kv = NULL;
  long st, st2;
#endif
  int r = EDS_OK, firstblock = 1;
  size_t have = 0;    /* number of valid entries at the start of A/IA */

  if (me <= ms)
    return EDS_OK;
  ASSERT_ALWAYS (ms >= H->k0 + (int64_t) n);
  ASSERT_ALWAYS (l >= n + 1 && l <= E->ntt_max);
  Mmax = l - n + 1;
  if ((size_t) (me - ms) < Mmax)
    Mmax = (size_t) (me - ms);
  W = Mmax + 2 * n - 1;          /* sequence window per block */
#ifdef ECM_EDS_GW_CORE
  // All home giants are already accumulated. As in the last home shift,
  // each reflected pair belongs to one helper and can be scaled in place.
  u = H->T;
  if (E->deferred_inverses)
    {
      const auto started = cputime ();
      const size_t half = n / 2;
      lag = vec_init (n, E);
      run_ranges (E, E->deferred_inverses, 256, false, [&] (eds_t *W, size_t lo, size_t hi, size_t) {
        for (size_t j = half + lo; j < half + hi; ++j)
          mpres_set (lag[j - 1], E->IF[j], W->mod);
        return EDS_OK;
      });
      // Include the final lower prefix as carry, without changing it.
      prefix_prod (E, E->IF + half - 1, n - half + 1);
      transform_IF (E, half, n - half);
      seed_ms = elltime (started, cputime ());
    }
#else
  u = vec_init (n, E);
  A = vec_init (W, E);
  IA = vec_init (W, E);
  ker = vec_init (Mmax + n - 1, E);
  y = vec_init (Mmax, E);
  E->peak_res = MAX (E->peak_res, n + 2 * W + (Mmax + n - 1) + Mmax);
#endif
  /* u_k = T_k / R_k  (constants dropped) */
  {
#ifdef ECM_EDS_GW_CORE
    gw_shift_source (E, u, H->T, n, NULL);
#else
    long kk;
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (PAR (E, n)) num_threads (E->nthr) schedule (static)
#endif
    for (kk = 0; kk < (long) n; kk++)
      {
        eds_t *W = WK (E);
        inv_R (W, u[kk], (size_t) kk, n);
        MUL (W, u[kk], u[kk], H->T[kk]);
        norm (u[kk], W);
      }
    workers_merge (E);
#endif
  }
  (void) k;
#ifdef ECM_EDS_GW_CORE
  H->T = NULL;  // ownership transferred to u
  if (stream.lanes)
    {
      outputf (OUTPUT_VERBOSE, "EDS GWNUM: final progression with %u interleaved lanes\n",
               (unsigned int) stream.lanes);
      A = IA = NULL;
      const bool saved = E->saved_lag != NULL;
      if (saved)
        {
          if (start_s0 > ms)
            {
              vec_clear (E->saved_lag, n, E);
              E->saved_lag = NULL;
            }
          else
            {
              lag = E->saved_lag;
              E->saved_lag = NULL;
            }
          vec_clear (E->IF, E->nIF, E);
          E->IF = NULL;
          E->nIF = 0;
        }
      if (E->mod->final_cache && reuse_source_rows (n, shifts, l, (unsigned) stream.lanes))
        {
          auto &ctx = *E->mod->context;
          const auto started = cputime ();
          polymult_set_num_threads (&ctx.pm, ctx.pm.max_num_threads);
          source.spectrum = polymult_preprocess (&ctx.pm, reinterpret_cast<gwarray> (u), n, l, l,
                                                 POLYMULT_CIRCULAR | POLYMULT_PRE_FFT);
          if (!source.spectrum)
            throw std::bad_alloc ();
          source.length = l;
          source.fixed_spectrum = source.first_prepared = true;
          prepare_ms = elltime (started, cputime ());
          *t_conv += prepare_ms;
          // GMP edge checks still need the original coefficients.
          if (!ctx.o.check)
            {
              if (lag)
                vec_clear (u, n, E);
              else
                lag = u;
              u = NULL;
            }
        }
      if (!lag)
        lag = vec_init (n, E);
      const auto seed_start = cputime ();
      if (!E->dead->n && start_s0 == ms &&
          eds_table_skip (n, stream.lanes, ms == H->k0 + (int64_t) n) &&
          (saved || stream.recover_table (E, lag, n)))
        {
          stream.seed (E, lag, n);
          outputf (OUTPUT_VERBOSE, "EDS GWNUM table seed: skipped=%zu rows=%zu saved=%d copied=%zu\n",
                   stream.emitted, 4 * stream.lanes, (int) saved,
                   (size_t) E->deferred_inverses);
        }
      seed_ms += elltime (seed_start, cputime ());
      *t_seq += seed_ms;
    }
  vec_clear (E->IF, E->nIF, E);
  E->IF = NULL;
  E->nIF = 0;
  if (stream.lanes)
    {
      ker = vec_init (Mmax + n - 1, E);
      size_t workspace = final_progression::workspace_rows * stream.lanes;
      E->peak_res = MAX (E->peak_res, (u ? 3 : 2) * n + Mmax - 1 + workspace);
    }
  else
    {
      A = vec_init (W, E);
      IA = vec_init (W, E);
      ker = IA;
      E->peak_res = MAX (E->peak_res, n + 2 * W);
    }
  // polymult2 allows input gwnums in the output. Only ker[Mb..]
  // survives to the next block (the inverse window has the same cutoff).
  // The first Mb coefficients are dead after this middle product.
  y = ker;
  source.coeff = u;
  source.cache = E->mod->final_cache;
#else
  if (E->mpzspm != NULL)
    {
      st = cputime ();
      Uh = mpzspv_init (l, E->mpzspm);
      Kv = mpzspv_init (l, E->mpzspm);
      ASSERT_ALWAYS (Uh != NULL && Kv != NULL);
      mpzspv_from_mpzv (Uh, 0, u, n, E->mpzspm);
      ntt_steps (E, Uh, Uh, n, Uh, n, l, NTT_MUL_STEP_FFT1);
      *t_conv += elltime (st, cputime ());
    }

#endif

  /* index j of A[p]: psi_{jD}, j = jbase + p; block at s0 needs
     j in [s0 - k0 - n + 1, s0 - k0 + Mb + n - 1] */
#ifdef ECM_EDS_GW_CORE
  for (s0 = start_s0; s0 < me && r == EDS_OK; s0 += (int64_t) Mb)
#else
  for (s0 = ms; s0 < me && r == EDS_OK; s0 += (int64_t) Mb)
#endif
    {
      size_t kernel_start = 0;
      if (stop_requested (E))
        break;
#ifdef ECM_EDS_GW_CORE
      block_start = cputime ();
#endif
      Mb = MIN (Mmax, (size_t) (me - s0));
      L = n + Mb - 1;
      jbase = s0 - H->k0 - (int64_t) n + 1;
      st = cputime ();
#ifdef ECM_EDS_GW_CORE
      if (stream.lanes)
        {
          if (firstblock)
            r = stream.start (E, jbase * D, D);
          else
            {
              kernel_start = n - 1;
              for (i = 0; i < kernel_start; ++i)
                residue_swap (ker[i], ker[i + Mmax]);
            }
          if (r == EDS_OK)
            r = stream.take_kernel (E, ker + kernel_start, L - kernel_start, lag, n);
        }
      else
#endif
        {
          if (!firstblock)
            {
              /* keep the last 2n-1 entries of the previous block */
              size_t keep = 2 * n - 1, off = have - keep;
              for (i = 0; i < keep; i++)
                {
                  residue_swap (A[i], A[i + off]);
                  residue_swap (IA[i], IA[i + off]);
                }
#ifdef ECM_EDS_GW_CORE
              /* The inverse window holds the shared kernel tail. */
              kernel_start = n - 1;
#endif
              have = keep;
            }
          /* need entries [0, Mb + 2n - 1) */
          if (have < Mb + 2 * n - 1)
            {
              size_t need = Mb + 2 * n - 1 - have;
              r = prog (E, A + have, IA + have, (jbase + (int64_t) have) * D, D,
                        need);
              have += need;
            }
          if (r != EDS_OK)
            break;
#ifdef ECM_EDS_GW_CORE
          run_ranges (E, L - kernel_start, 256, false,
                      [&] (eds_t *W, size_t lo, size_t hi, size_t) {
            for (size_t ii = lo + kernel_start; ii < hi + kernel_start; ii++)
              MUL (W, ker[ii], A[ii + n], IA[ii]);
            return EDS_OK;
          });
#else
          long ii;
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
#pragma omp parallel for if (PAR (E, L)) num_threads (E->nthr) schedule (static)
#endif
          for (ii = (long) kernel_start; ii < (long) L; ii++)
            {
              eds_t *W = WK (E);
              MUL (W, ker[ii], A[ii + n], IA[ii]);
              norm (ker[ii], W);
            }
          workers_merge (E);
#endif
        }
      firstblock = 0;
      if (r != EDS_OK)
        break;
      *t_seq += elltime (st, cputime ());
      st = cputime ();
#ifdef ECM_EDS_GW_CORE
      // Only the last block is short. Preserve the original circular
      // shape for the prepared operand, without rewriting any residue
      // data. The suffix is read-only and its slots are never used again.
      if (L < l)
        {
          if (source.fixed_spectrum)
            for (size_t j = L; j < l; ++j)
              ker[j][0] = E->mod->zero;
          else
            source.cache = 0;
        }
      // Fuse final middle-product output unfft + accumulation across all native
      // Mersenne AVX-512/FMA3 plans and thread counts to avoid writing unfft'd
      // outputs to RAM and re-reading them during reduction.
      const auto &ctx = *E->mod->context;
      const bool fuse_output = !yout && Mb >= 1024 && E->mod->final_cache &&
                               ctx.o.exponent && !ctx.gw.ZERO_PADDED_FFT && !ctx.gw.GENERAL_MOD &&
                               !ctx.gw.GENERAL_MMGW_MOD &&
                               (ctx.pm.cpu_flags & (CPU_AVX512F | CPU_FMA3));
      middle_chunk (E, y, &source, n, ker, Mb, source.fixed_spectrum ? l : middle_length (L), fuse_output);
#else
      if (Kv == NULL)
        {
          middle_source source = {u, NULL, 0};
          middle_product (E, y, &source, n, ker, Mb);
        }
      else
        {
          mpzspv_from_mpzv (Kv, 0, ker, L, E->mpzspm);
          E->tf_in += elltime (st, cputime ());
          st2 = cputime ();
          ntt_steps (E, Kv, Uh, n, Kv, L, l,
                     NTT_MUL_STEP_FFT2 | NTT_MUL_STEP_MUL | NTT_MUL_STEP_IFFT);
          E->tf_ntt += elltime (st2, cputime ());
          st2 = cputime ();
          to_mpzv_mod (E, Kv, n - 1, y, Mb);
          E->tf_out += elltime (st2, cputime ());
          E->nconv++;
          E->convlen += l;
        }
    #endif
      *t_conv += elltime (st, cputime ());
      st = cputime ();
#ifdef ECM_EDS_GW_CORE
      if (fuse_output)
        {
          fused_terms += Mb;
          reduce_middle (E, y, Mb);
        }
      else
#endif
        prod_vec (E, E->t2, y, Mb);
      MUL (E, acc, acc, E->t2);
      if (yout != NULL)       /* tests only */
        for (i = 0; i < Mb; i++)
          mpres_set (yout[s0 - ms + (int64_t) i], y[i], E->mod);
      const long reduction_ms = elltime (st, cputime ());
      *t_seq += reduction_ms;
#ifdef ECM_EDS_GW_CORE
      product_ms += reduction_ms;
      const auto elapsed = elltime (block_start, cputime ()) + (s0 == ms ? seed_ms : 0);
      if (L < l)
        tail_ms += elapsed;
      else if (s0 == ms)
        first_ms = elapsed + prepare_ms;
      else
        {
          full_ms += elapsed;
          ++full_count;
        }
#endif
      eds_progress (E, ECM_GW_BATCH, (uint64_t) (s0 - ms) / Mmax + 1,
                    ((uint64_t) (me - ms) + Mmax - 1) / Mmax);
#ifdef ECM_EDS_GW_CORE
      const int64_t next_s0 = s0 + (int64_t) Mb;
      if (!yout && !E->mod->checkpoint_path.empty () && next_s0 < me)
        {
          const long now_wall = realtime ();
          const long elapsed_sec = elltime (last_ckpt_wall, now_wall) / 1000;
          const bool stopping = stop_requested (E) != 0;
          if (stopping || E->mod->checkpoint_seconds == 0 ||
              elapsed_sec >= (long) E->mod->checkpoint_seconds)
            {
              if (eds_checkpoint_write (E->mod, D, (int64_t) n, ms, me, next_s0,
                                        acc, E->dead->n, E->dead->found, E->dead->R))
                {
                  saved_s0 = next_s0;
                  last_ckpt_wall = now_wall;
                  outputf (OUTPUT_VERBOSE,
                           "EDS GWNUM checkpoint: saved at giant step s0=%" PRId64 " / [%" PRId64 "..%" PRId64 ") (%.1f%%)\n",
                           next_s0, ms, me, 100.0 * (double) (next_s0 - ms) / (double) (me - ms));
                }
              if (stopping)
                {
                  E->status = EDS_STOP;
                  r = EDS_STOP;
                  break;
                }
            }
        }
#endif
    }
#ifdef ECM_EDS_GW_CORE
  if ((r == EDS_STOP || E->status == EDS_STOP || stop_requested (E)) &&
      !yout && !E->mod->checkpoint_path.empty () && s0 > saved_s0 && s0 < me)
    {
      if (eds_checkpoint_write (E->mod, D, (int64_t) n, ms, me, s0,
                                acc, E->dead->n, E->dead->found, E->dead->R))
        {
          saved_s0 = s0;
          outputf (OUTPUT_NORMAL,
                   "EDS GWNUM checkpoint: saved on stop at giant step s0=%" PRId64 " / [%" PRId64 "..%" PRId64 ") (%.1f%%)\n",
                   s0, ms, me, 100.0 * (double) (s0 - ms) / (double) (me - ms));
        }
      E->status = EDS_STOP;
      r = EDS_STOP;
    }
#endif
#ifdef ECM_EDS_GW_CORE
  if (r == EDS_OK)
    outputf (OUTPUT_VERBOSE, "EDS GWNUM blocks: first_ms=%.0f steady_count=%zu steady_ms=%.0f tail_ms=%.0f\n",
             first_ms, full_count, full_ms, tail_ms);
  outputf (OUTPUT_VERBOSE, "EDS GWNUM reduction: fused_terms=%zu product_ms=%ld\n", fused_terms, product_ms);
  if (source.fixed_spectrum)
    outputf (OUTPUT_VERBOSE, "EDS GWNUM fixed spectrum: rows_reused=%zu prepare_ms=%ld\n",
             u ? size_t (0) : n, prepare_ms);
  if (stream.shared_batches)
    outputf (OUTPUT_VERBOSE, "EDS GWNUM: %zu shared final inversion batches in %.6fs\n",
             stream.shared_batches, stream.shared_inverse_seconds);
  if (stream.streamed_batches)
    outputf (OUTPUT_VERBOSE, "EDS GWNUM: %zu streamed final inversion batches\n", stream.streamed_batches);
  stream.clear (E);
  vec_clear (lag, n, E);
  if (stream.lanes)
    vec_clear (ker, Mmax + n - 1, E);
  middle_clear (E, &source);
#else
  if (Uh != NULL)
    {
      mpzspv_clear (Uh, E->mpzspm);
      mpzspv_clear (Kv, E->mpzspm);
    }
#endif
  vec_clear (u, n, E);
  vec_clear (A, W, E);
  vec_clear (IA, W, E);
#ifndef ECM_EDS_GW_CORE
  vec_clear (ker, Mmax + n - 1, E);
  vec_clear (y, Mmax, E);
#endif
  return r == EDS_OK ? E->status : r;
}

/* ------------------------------------------------------------------ */
/* context                                                             */

static void
eds_init (eds_t *E, mpmod_t modulus, mpres_t x, mpres_t y, mpres_t a)
{
  int i;
  memset (E, 0, sizeof (eds_t));
  E->mod = modulus;
  E->N = modulus->orig_modulus;
  mpz_init (E->f);
  mpres_init (E->x, modulus);
  mpres_init (E->y, modulus);
  mpres_init (E->a, modulus);
  mpres_init (E->b, modulus);
  mpres_init (E->p2, modulus);
  mpres_init (E->p3, modulus);
  mpres_init (E->p4, modulus);
  mpres_init (E->p5, modulus);
  mpres_init (E->ip2, modulus);
  mpres_init (E->one, modulus);
  mpres_init (E->rawone, modulus);
  mpres_init (E->t0, modulus);
  mpres_init (E->t1, modulus);
  mpres_init (E->t2, modulus);
  mpres_init (E->t3, modulus);
  for (i = 0; i < EDS_NCOEF; i++)
    {
      mpres_init (E->cA[i], modulus);
      mpres_init (E->cB[i], modulus);
    }
  mpres_set (E->x, x, modulus);
  mpres_set (E->y, y, modulus);
  mpres_set (E->a, a, modulus);
  mpres_set_ui (E->one, 1, modulus);
#ifdef ECM_EDS_GW_CORE
  mpres_set_ui (E->rawone, 1, modulus);
#else
  mpz_set_ui (E->rawone, 1);
#endif
  E->status = EDS_OK;
  E->nthr = 1;
  E->wk = NULL;
  E->t_mul = 1e-7;
  E->dead = (eds_dead_t *) malloc (sizeof (eds_dead_t));
  mpz_init_set_ui (E->dead->found, 1);
  mpz_init_set (E->dead->R, E->N);
  mpres_init (E->dead->e, modulus);
  mpres_init (E->dead->ome, modulus);
  E->dead->n = 0;
}

/* sets b and psi_2..psi_5; b = y^2 - x^3 - a x */
static int
eds_curve_setup (eds_t *E)
{
  mpres_t x2, x3, x4, x6, t, u;
  eds_modulus *m = E->mod;
  mpres_init (x2, m);
  mpres_init (x3, m);
  mpres_init (x4, m);
  mpres_init (x6, m);
  mpres_init (t, m);
  mpres_init (u, m);
  SQR (E, x2, E->x);
  MUL (E, x3, x2, E->x);
  SQR (E, x4, x2);
  SQR (E, x6, x3);
  /* b */
  SQR (E, E->b, E->y);
  mpres_sub (E->b, E->b, x3, m);
  MUL (E, t, E->a, E->x);
  mpres_sub (E->b, E->b, t, m);
  /* psi_2 = 2y */
  mpres_add (E->p2, E->y, E->y, m);
  /* psi_3 = 3x^4 + 6ax^2 + 12bx - a^2 */
  mpres_mul_ui (E->p3, x4, 3, m);
  MUL (E, t, E->a, x2);
  mpres_mul_ui (t, t, 6, m);
  mpres_add (E->p3, E->p3, t, m);
  MUL (E, t, E->b, E->x);
  mpres_mul_ui (t, t, 12, m);
  mpres_add (E->p3, E->p3, t, m);
  SQR (E, t, E->a);
  mpres_sub (E->p3, E->p3, t, m);
  /* psi_4 = 4y (x^6 + 5ax^4 + 20bx^3 - 5a^2x^2 - 4abx - 8b^2 - a^3) */
  mpres_set (u, x6, m);
  MUL (E, t, E->a, x4);
  mpres_mul_ui (t, t, 5, m);
  mpres_add (u, u, t, m);
  MUL (E, t, E->b, x3);
  mpres_mul_ui (t, t, 20, m);
  mpres_add (u, u, t, m);
  SQR (E, t, E->a);
  MUL (E, t, t, x2);
  mpres_mul_ui (t, t, 5, m);
  mpres_sub (u, u, t, m);
  MUL (E, t, E->a, E->b);
  MUL (E, t, t, E->x);
  mpres_mul_ui (t, t, 4, m);
  mpres_sub (u, u, t, m);
  SQR (E, t, E->b);
  mpres_mul_ui (t, t, 8, m);
  mpres_sub (u, u, t, m);
  SQR (E, t, E->a);
  MUL (E, t, t, E->a);
  mpres_sub (u, u, t, m);
  MUL (E, u, u, E->y);
  mpres_mul_ui (E->p4, u, 4, m);
  /* psi_5 = psi_4 psi_2^3 - psi_3^3 */
  SQR (E, t, E->p2);
  MUL (E, t, t, E->p2);
  MUL (E, t, t, E->p4);
  SQR (E, u, E->p3);
  MUL (E, u, u, E->p3);
  mpres_sub (E->p5, t, u, m);
  mpres_clear (x2, m);
  mpres_clear (x3, m);
  mpres_clear (x4, m);
  mpres_clear (x6, m);
  mpres_clear (t, m);
  mpres_clear (u, m);
  return inv1 (E, E->ip2, E->p2, "inverse of 2y");
}

static void
eds_clear (eds_t *E)
{
  int i;
  eds_modulus *m = E->mod;
  if (E->seeds != NULL)
    {
      for (i = 0; i < EDS_SEED_LEVELS; i++)
        if (E->seeds[i].index != 0)
          {
            int j;
            for (j = 0; j < 8; j++)
              mpres_clear (E->seeds[i].v[j], m);
          }
      free (E->seeds);
      vec_clear (E->seed_powers, 12, E);
    }
  mpz_clear (E->dead->found);
  mpz_clear (E->dead->R);
  mpres_clear (E->dead->e, m);
  mpres_clear (E->dead->ome, m);
  free (E->dead);
  if (E->IF != NULL)
    vec_clear (E->IF, E->nIF, E);
#ifdef ECM_EDS_GW_CORE
  vec_clear (E->saved_lag, E->nIF, E);
#endif
#ifndef ECM_EDS_GW_CORE
  if (E->mpzspm != NULL)
    mpzspm_clear (E->mpzspm);
#endif
  mpz_clear (E->f);
  mpres_clear (E->x, m);
  mpres_clear (E->y, m);
  mpres_clear (E->a, m);
  mpres_clear (E->b, m);
  mpres_clear (E->p2, m);
  mpres_clear (E->p3, m);
  mpres_clear (E->p4, m);
  mpres_clear (E->p5, m);
  mpres_clear (E->ip2, m);
  mpres_clear (E->one, m);
  mpres_clear (E->rawone, m);
  mpres_clear (E->t0, m);
  mpres_clear (E->t1, m);
  mpres_clear (E->t2, m);
  mpres_clear (E->t3, m);
  for (i = 0; i < EDS_NCOEF; i++)
    {
      mpres_clear (E->cA[i], m);
      mpres_clear (E->cB[i], m);
    }
}

/* ------------------------------------------------------------------ */
/* parameter choice                                                    */

/* The largest convolution length used by the home build for D. */
static spv_size_t
build_max_len (int64_t D)
{
  summand_t sm[EDS_MAXSUM];
  int ns = summands (D, sm), i;
  size_t n = 1, lmax = 1;
  for (i = 0; i < ns; i++)
    {
      size_t n2 = n * (size_t) sm[i].f;
      if (n > 1)
        {
          size_t L = n + n2 + 2;     /* shift n -> about n2 + 2 targets */
          lmax = MAX (lmax, middle_length (L));
        }
      n = n2;
    }
  return lmax;
}

/* Cost model, in seconds, fitted to single-thread measurements on c200 and
   c300 (eds_research/results.md, "cost model"):
     build      ~ EDS_CB * phi(D) * t_mul
     final      ~ t_mul * (EDS_CS * (K + 2 phi) + EDS_CI * (K + nb phi)
                           + EDS_CO * K)
                  + (2 nb + 1) * sp_num * l * log2(l) * EDS_CN
   with t_mul the time of one mpres_mul (measured at run time), K the
   number of giant steps needing the final shift, nb = ceil(K / (l-phi+1))
   blocks of NTT length l, sp_num the number of NTT primes. */

typedef struct
{
  double t_mul;        /* seconds per mulmod */
  double bits;         /* bits of N */
  double resbytes;     /* bytes per residue */
#ifdef ECM_EDS_GW_CORE
  double spectrum_bytes; /* bytes per pretransformed coefficient */
  bool share_source_rows;
  spv_size_t preferred_length;
  int preferred_lanes;
  std::vector<std::pair<double, int64_t>> *ranked_wheels;
  unsigned threads;
#endif
  double maxbytes;     /* memory limit (0: none) */
  double lmax;         /* longest final NTT (0: none; the GPU's otherwise) */
  double phimin;       /* smallest phi(D) (0: none) */
  double phimax;       /* largest phi(D) (0: none) */
  int gpu;             /* the GPU's cost model (eds_gpu_step) */
} eds_model_t;

#ifdef ECM_EDS_GW_CORE
static double
final_gw_rows (eds_model_t *, int64_t phi, int64_t K, spv_size_t l, size_t lanes)
{
  double M = MIN ((double) l - phi + 1.0, (double) K);
  size_t workspace = final_progression::workspace_rows * lanes;
  return lanes ? M + 3.0 * phi + workspace : 2.0 * M + 5.0 * phi;
}

static size_t
final_lanes (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t l)
{
  if (K == 0)
    return 0;
  if (mo->preferred_lanes >= 0)
    return (size_t) mo->preferred_lanes;
  const auto preferred = preferred_final_lanes ((size_t) mo->bits, phi, K, mo->threads);
  const size_t order[] = {preferred,
                          preferred >= 1024 ? 1024u : 512u,
                          preferred >= 256 ? 256u : 64u,
                          128u,
                          preferred >= 256 ? 64u : 256u,
                          512u, 0u};
  for (size_t lanes : order)
    if ((lanes || mo->preferred_lanes == eds_lanes_auto) &&
        (640.0 + final_gw_rows (mo, phi, K, l, lanes)) * mo->resbytes <= mo->maxbytes)
      return lanes;
  // Let the memory check reject this shape if a mandatory mode cannot fit.
  return mo->preferred_lanes == eds_lanes_enabled ? 64 : 0;
}

static double
final_gw_residues (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t l)
{
  return final_gw_rows (mo, phi, K, l, final_lanes (mo, phi, K, l));
}

static double
final_gw_bytes (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t l)
{
  return (640.0 + final_gw_residues (mo, phi, K, l)) * mo->resbytes;
}

static double
home_gw_bytes (eds_model_t *mo, int64_t phi, bool tiled)
{
  // Even last source: IF + source + reflected output + sequence
  // + kernel tail = (1 + 1/2 + 1 + 2 + 1/2) phi. Tiling halves
  // only the target portion of the sequence, saving another phi/2.
  double rows = ((phi % 4 == 0) ? 5.0 : 7.0) * phi + 32.0;
  return (640.0 + rows - (tiled ? 0.5 * phi : 0)) * mo->resbytes;
}

static bool
can_tile_home (eds_model_t *mo, int64_t phi, int64_t K)
{
  return mo->bits >= 4096 && K >= 16 * phi && split_home_shift ((size_t) phi);
}

static double
cached_final_bytes (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t l)
{
  const bool share = mo->share_source_rows && reuse_source_rows (phi, K, l, (unsigned) final_lanes (mo, phi, K, l));
  return final_gw_bytes (mo, phi, K, l) + (double) l * mo->spectrum_bytes -
         (share ? (double) phi * mo->resbytes : 0.0);
}

static bool
reuse_final_spectrum (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t l)
{
  if ((double) K < 2.0 * ((double) l - phi + 1.0))
    return false;
  return cached_final_bytes (mo, phi, K, l) <= mo->maxbytes;
}
#endif

#ifndef ECM_EDS_GW_CORE
static double
sp_num_est (double bits, spv_size_t l)
{
  return ceil ((2.0 * bits + log2 ((double) l) + 4.0 * SP_NUMB_BITS + 2.0)
               / (SP_NUMB_BITS - 1)) - 2.0;
}
#endif

static double
eds_final_cost (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t l)
{
  double Mb = (double) (l - phi + 1), nb;
#ifndef ECM_EDS_GW_CORE
  double sp = sp_num_est (mo->bits, l);
#endif
  if (K <= 0)
    return 0.;
  nb = ceil ((double) K / Mb);
#ifdef ECM_EDS_GW_CORE
  bool expensive_uncached = mo->bits >= eds_wide_bits || K > 65536;
  double transforms = expensive_uncached && nb >= 2.0 &&
                      !reuse_final_spectrum (mo, phi, K, l) ? 1.4 : 1.0;
  // Allocation, first touch and release of the live coefficient rows are
  // paid once. They matter most when narrow coefficient arithmetic is cheap.
  double workspace = 3.0 * MIN (1.0, 32768.0 / mo->bits) * final_gw_residues (mo, phi, K, l);
  const auto lanes = final_lanes (mo, phi, K, l);
  const double terms = (double) K + 2.0 * phi;
  const double inverse_batches = ceil (terms / (lanes ? 4.0 * lanes : 64.0));
  const double inverse_work = inverse_batches * MIN (128.0, 16.0 + mo->bits / 1024.0);
  return mo->t_mul * (workspace + 13.0 * terms + inverse_work
           + nb * (3.0 * phi + 2500.0 + transforms * 0.65 * (double) l * log2 ((double) l) / 4.0));
#else
  return mo->t_mul * (EDS_CS * ((double) K + 2.0 * phi)
                      + EDS_CI * ((double) K + nb * phi) + EDS_CO * (double) K)
         + (2.0 * nb + 1.0) * sp * (double) l * log2 ((double) l) * EDS_CN;
#endif
}

/* The GPU's model (gpu_eds.cu), per curve: GF, the build and
   home window ~ GB phi^(1 + GBL), and per giant step of the final shift
   GA + the transforms of length l (with the kernel's and sequence's numbers per
   block: ~ GT l log2(l) / 18 per block).  Unblocked, a block has l - phi + 1
   giant steps; blocked (phi + 2 > l, or blocks under l / 4: gpu_eds.cu's
   ed_blocked), l / 2 at GK times the work, GK = (GK0 + GK1 nbk) (bits /
   512)^GKE with nbk = ceil (phi / (l / 2)) products per block (the home
   window's phi terms in blocks of l / 2: gpu_eds.cu, ed_blocks).
   GA, GB, GF, GT ~ bits^e; all fitted on a T4 from 512 to 12000 bits and
   B2 1.2e7 to 4.8e13, batches of at least 4 curves: 7% rms
   (gpu_dev/eds_plan.md, "GPU cost model"). */
static int
eds_gpu_blocked (int64_t phi, double l)
{
  return (double) phi + 2.0 > l || 4.0 * (l - (double) phi + 1.0) < l;
}

static double
eds_gpu_step (eds_model_t *mo, int64_t phi, double l)
{
  double r = mo->bits / 512.0;
  double ga = EDS_GA * pow (r, EDS_GAE), gt = EDS_GT * pow (r, EDS_GTE);
  double blk = gt * l * log2 (l) / 18.0;
  if (eds_gpu_blocked (phi, l))
    {
      double nbk = ceil ((double) phi / (l / 2.0));
      return ga + (EDS_GK0 + EDS_GK1 * nbk) * pow (r, EDS_GKE) * blk
                  / (l / 2.0);
    }
  return ga + blk / (l - (double) phi + 1.0);
}

static double
eds_gpu_build (eds_model_t *mo, int64_t phi)
{
  double r = mo->bits / 512.0;
  return EDS_GB * pow (r, EDS_GBE) * (double) phi
         * pow ((double) phi / 1e5, EDS_GBL) + EDS_GF * pow (r, EDS_GFE);
}

/* Small wheels with few targets can use the exact direct middle product.
   This avoids the quadratic small-prime CRT table on short wide runs. */
static int
direct_middle (int64_t phi, int64_t K)
{
  return phi <= 8 && K <= 512;
}

/* The peak includes the fixed CRT context and the larger of build or final
   working sets. The fixed part matters much more at wide moduli. */
static double
eds_mem (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t l, spv_size_t lb, int direct)
{
#ifdef ECM_EDS_GW_CORE
  (void) direct;
  (void) lb;
  /* The last home level has one shift of at most phi+2 terms, with
     n=phi/2. An odd n needs three separate sequences. An even n
     shares the kernel with the shifted row (see home_gw_bytes). */
  double final_bytes = reuse_final_spectrum (mo, phi, K, l) ? cached_final_bytes (mo, phi, K, l) :
                       final_gw_bytes (mo, phi, K, l);
  // Rank plans by the minimum workspace they require. The chosen plan
  // can spend spare memory on an untiled shift without changing D or L.
  double build = home_gw_bytes (mo, phi, can_tile_home (mo, phi, K));
  return MAX (final_bytes, build);
#else
  (void) K;
  double Mmax = (double) l - (double) phi + 1.0;
  double nv = 2.0;
  double fin, bld, primes, dit, dif, fixed;
  double seeds = EDS_SEED_LEVELS * sizeof (eds_seed_block)
                 + (8.0 * EDS_SEED_LEVELS + 16.0) * mo->resbytes;
  spv_size_t longest = MAX (l, lb);
  if (direct)
    return seeds + mo->resbytes * MAX (4.0 * Mmax + 8.0 * phi, 10.0 * phi);
  if (mo->gpu && eds_gpu_blocked (phi, (double) l))
    {
      double nbk = ceil ((double) phi / ((double) l / 2.0));
      Mmax = nbk * (double) l / 2.0;
      nv = 2.0 * nbk + 1.0;
    }
  primes = sp_num_est (mo->bits, longest) + 2.0;
  dit = MIN ((double) longest, ldexp (1.0, (int) NTT_GFP_TWIDDLE_DIT_BREAKOVER));
  dif = MIN ((double) longest, ldexp (1.0, (int) NTT_GFP_TWIDDLE_DIF_BREAKOVER));
  /* mpzspm_init allocates crt4[prime][prime], two residue vectors and
     forward and inverse twiddles. */
  fixed = primes * ((primes + dit + dif) * sizeof (sp_t) + 2.0 * mo->resbytes + 256.0);
  fin = mo->resbytes * (4.0 * Mmax + 8.0 * phi)
        + nv * (double) l * primes * sizeof (sp_t);
  bld = mo->resbytes * 10.0 * phi
        + 2.0 * (double) lb * primes * sizeof (sp_t);
  return seeds + fixed + MAX (fin, bld);
#endif
}

static spv_size_t build_max_len (int64_t D);

/* choose the final NTT length for D: minimise modelled cost under memory */
static spv_size_t
eds_choose_l (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t lb,
              double *cost)
{
  spv_size_t l0 = middle_length ((size_t) (phi + 2)), l, lmax = l0, best = 0;
  spv_size_t ltop = (spv_size_t) 1 << 28;
  double bc = 0;
#ifdef ECM_EDS_GW_CORE
  if (mo->preferred_length)
    {
      l = mo->preferred_length;
      if (direct_middle (phi, K) ? l != 64 :
          l < l0 || middle_length (l) != l || l > ltop ||
          (mo->lmax > 0 && (double) l > mo->lmax))
        return 0;
      if (lb > ltop || (mo->lmax > 0 && (double) lb > mo->lmax))
        return 0;
      *cost = eds_final_cost (mo, phi, K, l);
      return l;
    }
#endif
  if (!mo->gpu && direct_middle (phi, K))
    {
      *cost = mo->t_mul * (double) K * (EDS_CS + (double) phi);
      return 64;                /* sequence block size, no NTT */
    }
  if (mo->lmax > 0 && (double) ltop > mo->lmax)
    ltop = (spv_size_t) mo->lmax;
  if (mo->gpu)
    {
      /* the GPU: l0 .. lmax, or lmax blocked if phi + 2 > lmax */
      if (l0 > ltop)
        l0 = ltop;
      for (l = l0; l <= ltop; l <<= 1)
        {
          double c = (double) K * eds_gpu_step (mo, phi, (double) l);
          if (best == 0 || c < bc * (1.0 - EDS_TIE))
            {
              best = l;
              bc = c;
            }
        }
      *cost = bc;
      return best;
    }
  if (lb > ltop)
    return 0;
  for (l = l0; l <= ltop; l = middle_length (l + 1))
    {
      double c = eds_final_cost (mo, phi, K, l);
#ifdef ECM_EDS_GW_CORE
      /* A larger single convolution may drop the prepared spectrum. */
      if (mo->maxbytes > 0 && eds_mem (mo, phi, K, l, lb, 0) > mo->maxbytes)
        {
          if ((int64_t) (l - phi + 1) >= K)
            break;
          continue;
        }
#else
      if (l != l0 && mo->maxbytes > 0 && eds_mem (mo, phi, K, l, lb, 0) > mo->maxbytes)
        break;
#endif
      lmax = l;
      if (best == 0 || c < bc)
        {
          best = l;
          bc = c;
        }
      if ((int64_t) (l - phi + 1) >= K)
        break;
    }
  /* Within EDS_TIE of the cheapest, prefer the smallest l. */
  for (l = l0; best != 0 && l <= lmax; l = middle_length (l + 1))
    {
#ifdef ECM_EDS_GW_CORE
      if (mo->maxbytes > 0 && eds_mem (mo, phi, K, l, lb, 0) > mo->maxbytes)
        continue;
#endif
      double c = eds_final_cost (mo, phi, K, l);
      if (c <= bc * (1.0 + EDS_TIE))
        {
          best = l;
          bc = c;
          break;
        }
    }
  *cost = bc;
  return best;
}

static void
set_u64 (mpz_ptr value, uint64_t word)
{
  mpz_import (value, 1, 1, sizeof word, 0, 0, &word);
}

/* GMP signed long has only 32 bits on Windows x64. The planner bounds
   indices below 2^62, so exporting a single unsigned word suffices. */
static int64_t
get_i64 (mpz_srcptr value)
{
  uint64_t word = 0;
  mpz_export (&word, NULL, 1, sizeof word, 0, 0, value);
  return mpz_sgn (value) < 0 ? -(int64_t) word : (int64_t) word;
}

/* giant-step range for D and the modelled cost (seconds) */
static double
eds_total_cost (eds_model_t *mo, int64_t D, mpz_t B2min, mpz_t B2,
                spv_size_t *lout, int64_t *m0out, int64_t *m1out)
{
  int64_t phi = eulerphi_D (D), zmax = zmax_D (D), h = D / 2, m0, m1, K, kn;
  double cf = 0.;
  mpz_t t, delta;
  spv_size_t l, lb = build_max_len (D);
  /* giant steps m0..m1: every unit u in [B2min, B2] is g_m - z with
     m in [ (B2min - zmax - h)/D, (B2 + zmax - h)/D ].  m0 may be negative
     (small B2min): those giant steps lie in the home window, and
     Theta_Z[-g] = Theta_Z[g] covers the units below the first giant step. */
  /* exact integer arithmetic (B2 < 2^62 is checked before stage 1) */
  mpz_inits (t, delta, NULL);
  mpz_set (t, B2min);
  set_u64 (delta, (uint64_t) (zmax + h));
  mpz_sub (t, t, delta);
  mpz_fdiv_q_ui (t, t, (unsigned long) D);
  m0 = get_i64 (t);
  if (m0 < window ((size_t) phi))
    m0 = window ((size_t) phi);
  mpz_set (t, B2);
  set_u64 (delta, (uint64_t) zmax);
  mpz_add (t, t, delta);
  mpz_sub_ui (t, t, (unsigned long) h);
  mpz_cdiv_q_ui (t, t, (unsigned long) D);
  m1 = get_i64 (t);
  mpz_clears (t, delta, NULL);
  *m0out = m0;
  *m1out = m1;
  kn = window ((size_t) phi) + phi;     /* first giant step needing the shift */
  K = m1 + 1 - MAX (m0, kn);
  if (K < 0)
    K = 0;
#ifdef ECM_EDS_GW_CORE
  if (!K && mo->preferred_lanes != eds_lanes_auto && mo->preferred_lanes != 0)
    return 1e300;
#endif
  l = eds_choose_l (mo, phi, K > 0 ? K : 1, lb, &cf);
  *lout = l;
  if (!l || (mo->maxbytes > 0 &&
             eds_mem (mo, phi, K, l, lb, !mo->gpu && direct_middle (phi, K)) > mo->maxbytes))
    return 1e300;
  if (mo->gpu)
    return eds_gpu_build (mo, phi) + cf;
#ifdef ECM_EDS_GW_CORE
  // The seed ladders at each home level have a serial portion even when
  // the final convolutions and recurrence use all available helpers.
  double home_weight = 105.0 + 35.0 * MIN (1.0, 16384.0 / mo->bits);
  if (mo->bits >= 16384)
    {
      // The home shifts are seed-heavy and have fewer independent chains
      // than the final progression. Their relative cost is largest on short runs.
      home_weight += 80.0 / (1.0 + (double) K / MIN (16.0 * phi, 32768.0));
      if (mo->bits >= 65536 && mo->bits < 98304)
        home_weight += 80.0 * MAX (0.0, 1.0 - (double) K / 65536.0);
    }
  return home_weight * (double) phi * mo->t_mul + cf;
#else
  return EDS_CB * (double) phi * mo->t_mul + cf;
#endif
}

/* automatic D: all D = 2 * (squarefree product of odd primes <= 47) with
   phi(D) <= 2^28; the cheapest by the model */
static const int eds_oddp[] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47};
#define EDS_NODDP 14

/* pass 0: cheapest modelled cost into *cbest; pass 1 (climit > 0): among
   the D whose cost is <= climit, the one with the least modelled memory
   (*mbest), ties broken by cost.  Deterministic for given N size, B2min,
   B2 and -maxmem. */
static void
eds_best_D (eds_model_t *mo, mpz_t B2min, mpz_t B2, int64_t *Dbest,
            double *cbest, double climit, double *mbest, int idx, int64_t D,
            int64_t phi)
{
  spv_size_t l;
  int64_t a0, a1;
  int i;
  if (D > 2 && (mo->phimin <= 0 || (double) phi >= mo->phimin))
    {
      double c = eds_total_cost (mo, D, B2min, B2, &l, &a0, &a1);
      if (c >= 1e300)
        goto candidates;
      if (climit <= 0.)
        {
#ifdef ECM_EDS_GW_CORE
          if (mo->ranked_wheels)
            mo->ranked_wheels->emplace_back (c, D);
#endif
          if (*Dbest == 0 || c < *cbest)
            {
              *Dbest = D;
              *cbest = c;
            }
        }
      else if (c <= climit)
        {
          int64_t K = MAX (0, a1 + 1 - MAX (a0, window ((size_t) phi) + phi));
          double m = eds_mem (mo, phi, K, l, build_max_len (D), !mo->gpu && direct_middle (phi, K));
          if (*Dbest == 0 || m < *mbest || (m == *mbest && c < *cbest))
            {
              *Dbest = D;
              *cbest = c;
              *mbest = m;
            }
        }
    }
candidates:
  /* phi(D) <= 2^28, and phimax (the GPU's memory: see eds_plan) */
  for (i = idx; i < EDS_NODDP; i++)
    if (D <= INT32_MAX / eds_oddp[i] && phi * (eds_oddp[i] - 1) <= ((int64_t) 1 << 28)
        && (mo->phimax <= 0
            || (double) (phi * (eds_oddp[i] - 1)) <= mo->phimax))
      eds_best_D (mo, B2min, B2, Dbest, cbest, climit, mbest, i + 1,
                  D * eds_oddp[i], phi * (eds_oddp[i] - 1));
}

/* Modelled time of one mulmod, a deterministic function of the number of
   limbs of N (so that D and l depend only on N's size, B2min, B2 and
   -maxmem, not on timing noise): fitted to the measured MODMULN times on
   the reference machine, 85 ns at 11 limbs and 165 ns at 16 limbs
   (t ~ limbs^1.78).  Only ratios to the NTT constant EDS_CN matter. */
static double
model_tmul (mpmod_t modulus)
{
  double n = (double) mpz_size (modulus->orig_modulus);
  if (n < 1.)
    n = 1.;
  return 85e-9 * pow (n / 11.0, 1.78);
}

/* ------------------------------------------------------------------ */
/* entry point                                                         */

typedef struct
{
  int64_t D, phi, zmax, m0, m1, kn;
  spv_size_t l, lb;
  int direct;
#ifdef ECM_EDS_GW_CORE
  size_t lanes;
  bool cache, tile_last_home, keep_lag;
#endif
  double t_mul, cost, mem;
} eds_plan_t;

/* The plan eds_stage2 uses for these parameters (see eds_plan_t);
   exported so that the GPU port covers the same giant steps.  LMAX > 0
   caps the final transform length l (the GPU's longest: gpu_eds_lmax),
   automatic D has PHIMIN <= phi(D) <= PHIMAX (when > 0).  GPU: the GPU's
   cost model (gpu_eds.cu), where phi(D) + 2 > l makes a blocked final
   shift; otherwise the CPU's, with l >= phi(D) + 2.  Returns 0, 1 for a
   bad D or B2 (after an error message), or 2 if no D has PHIMIN <= phi(D)
   <= PHIMAX. */
static int
eds_plan (eds_plan_t *pl, mpmod_t modulus, mpz_t B2min, mpz_t B2, long Dopt,
          double maxmem, unsigned long lmax, unsigned long phimin,
          unsigned long phimax, int gpu)
{
  int64_t D = 0, m0 = 0, m1 = 0;
  spv_size_t l = 0;
  double bestc = -1., climit;
  eds_model_t mo[1];

  if (mpz_sizeinbase (B2, 2) > 61)
    {
      outputf (OUTPUT_ERROR, "EDS stage 2: B2 too large\n");
      return 1;
    }
  mo->t_mul = model_tmul (modulus);
  mo->bits = (double) mpz_sizeinbase (modulus->orig_modulus, 2);
#ifdef ECM_EDS_GW_CORE
  mo->resbytes = modulus->residue_bytes;
  // Rank cold plans conservatively. Fitting another cached length is
  // not enough evidence that its extra blocks improve curve throughput.
  mo->share_source_rows = false;
  mo->spectrum_bytes = modulus->spectrum_bytes > 0 ? modulus->spectrum_bytes : mo->resbytes;
  mo->preferred_length = modulus->preferred_length;
  mo->preferred_lanes = modulus->preferred_lanes;
  mo->ranked_wheels = modulus->ranked_wheels;
  mo->threads = modulus->planned_threads;
#else
  mo->resbytes = (double) ((mpz_size (modulus->orig_modulus) + 1)
                           * sizeof (mp_limb_t) + 32);
#endif
  mo->maxbytes = maxmem;
  mo->lmax = (double) lmax;
  mo->phimin = (double) phimin;
  mo->phimax = (double) phimax;
  mo->gpu = gpu;
  if (Dopt > 1)
    {
      summand_t sm[EDS_MAXSUM];
      D = Dopt;
      if (summands (D, sm) < 0)
        {
          outputf (OUTPUT_ERROR, "EDS stage 2: D = %ld must be 2 * (odd "
                   "squarefree > 1)\n", (long) D);
          return 1;
        }
      if (eulerphi_D (D) >= ((int64_t) 1 << 28) - 1)
        return 2;
      bestc = eds_total_cost (mo, D, B2min, B2, &l, &m0, &m1);
    }
  else
    {
      double mb = 0.;
      eds_best_D (mo, B2min, B2, &D, &bestc, 0., &mb, 0, 2, 1);
      if (D == 0)
        return 2;
      /* within EDS_TIE of the cheapest plan, the one with least memory */
      climit = bestc * (1.0 + EDS_TIE);
      D = 0;
      eds_best_D (mo, B2min, B2, &D, &bestc, climit, &mb, 0, 2, 1);
      bestc = eds_total_cost (mo, D, B2min, B2, &l, &m0, &m1);
    }
  if (bestc >= 1e300)
    return 2;
  pl->D = D;
  pl->phi = eulerphi_D (D);
  pl->zmax = zmax_D (D);
  pl->m0 = m0;
  pl->m1 = m1;
  pl->kn = window ((size_t) pl->phi) + pl->phi;
  pl->t_mul = mo->t_mul;
  pl->cost = bestc;
  pl->lb = build_max_len (D);
  int64_t K = MAX (0, m1 + 1 - MAX (m0, pl->kn));
#ifdef ECM_EDS_GW_CORE
  // Charge the exact live set after choosing a geometry. This also
  // applies when confirming a compact challenger from whole-curve tune.
  mo->share_source_rows = modulus->context && !modulus->context->o.check;
  pl->lanes = final_lanes (mo, pl->phi, K, l);
  pl->cache = reuse_final_spectrum (mo, pl->phi, K, l);
  const double untiled_home = home_gw_bytes (mo, pl->phi, false);
  pl->tile_last_home = can_tile_home (mo, pl->phi, K) && untiled_home > mo->maxbytes;
#endif
  pl->direct = !mo->gpu && direct_middle (pl->phi, K);
  pl->mem = eds_mem (mo, pl->phi, K, l, pl->lb, pl->direct);
#ifdef ECM_EDS_GW_CORE
  if (pl->cache && modulus->context &&
      modulus->context->prefer_uncached (l, pl->phi, K / (l - pl->phi + 1)))
    {
      pl->cache = false;
      pl->mem = MAX (final_gw_bytes (mo, pl->phi, K, l),
                     home_gw_bytes (mo, pl->phi, pl->tile_last_home));
    }
  if (!pl->tile_last_home)
    pl->mem = MAX (pl->mem, untiled_home);
  // Retaining the original sequence costs phi rows during home only.
  // Never enlarge a plan or displace another wheel to enable this path.
  pl->keep_lag = K && eds_table_skip (pl->phi, pl->lanes, m0 <= pl->kn) &&
                 pl->mem >= untiled_home + pl->phi * mo->resbytes;
#endif
  pl->l = l;
  return 0;
}

/* EDS-BGS stage 2.  P holds the Weierstrass point (x, y) and a = P->A on
   y^2 = x^3 + a x + b (b implied).  Covers every unit in [B2min, B2].
   Dopt = 1 for automatic D, else D itself.  Returns ECM_NO_FACTOR_FOUND,
   ECM_FACTOR_FOUND_STEP2 (factor in f) or ECM_ERROR. */
#ifndef ECM_EDS_GW_CORE
static mpz_ptr g_eds_ref_product_out = NULL;
#endif

static int
eds_stage2 (mpz_t f, curve *P, mpmod_t modulus, mpz_t B2min, mpz_t B2,
            long Dopt, double maxmem, unsigned threads, int (*stop)(void),
            ecm_eds_stats *stats, double fixed_bytes, ecm_gw_stage2_progress_fn progress, void *context)
{
  eds_t E[1];
  home_t H[1];
  eds_plan_t pl[1];
  int64_t D, m0, m1, kn, h, zmax, phi;
  spv_size_t l, lb;
  mpres_t acc;
  long st0, st, wt0, t_seq = 0, t_conv = 0, t_build, t_final;
  int youpi = ECM_NO_FACTOR_FOUND;

  st0 = cputime ();
  wt0 = realtime ();
#ifdef ECM_EDS_GW_CORE
  *pl = *static_cast<const eds_plan_t *> (modulus->plan);
  modulus->final_lanes = pl->lanes;
  modulus->final_cache = pl->cache;
  modulus->tile_last_home = pl->tile_last_home;
  (void) Dopt;
  (void) maxmem;
#else
  if (eds_plan (pl, modulus, B2min, B2, Dopt, maxmem, 0, 0, 0, 0) != 0)
    {
      outputf (OUTPUT_ERROR, "EDS stage 2: no valid plan within the memory budget\n");
      return ECM_ERROR;
    }
#endif
  stats->d = (uint64_t) pl->D;
  stats->phi = (uint64_t) pl->phi;
#ifdef ECM_EDS_GW_CORE
  stats->polymult_length = pl->l;
#else
  stats->ntt_length = pl->direct ? 0 : pl->l;
#endif
  stats->giant_first = pl->m0;
  stats->giant_last = pl->m1;
  stats->wheel_max_offset = pl->zmax;
  stats->planned_bytes = pl->mem + fixed_bytes;
  D = pl->D;
  l = (spv_size_t) pl->l;
  m0 = pl->m0;
  m1 = pl->m1;
#ifdef ECM_EDS_GW_CORE
  outputf (OUTPUT_VERBOSE, "EDS GWNUM: planned memory %.2f MiB including fixed workspace\n",
           (pl->mem + fixed_bytes) / 1048576.);
#else
  outputf (OUTPUT_VERBOSE, "EDS: modelled mulmod %.1fns, modelled stage 2 time %.2fs, "
           "memory %.0fMB\n", pl->t_mul * 1e9, pl->cost, pl->mem / 1048576.);
#endif
#ifdef ECM_EDS_GW_CORE
  // The GW context and pointer tables own the other allocations on exceptions.
  struct GmpCleanup {
    eds_t *e;
    ~GmpCleanup () {
      if (!e) return;
      if (e->dead) {
        mpz_clear (e->dead->found);
        mpz_clear (e->dead->R);
      }
      mpz_clear (e->f);
    }
  } unwind {E};
#endif
  eds_init (E, modulus, P->x, P->y, P->A);
  E->D = D;
#ifdef ECM_EDS_GW_CORE
  E->keep_lag = pl->keep_lag;
  if (!pl->keep_lag && m1 >= pl->kn)
    E->deferred_inverses = (uint32_t) eds_table_copies (pl->phi,
        eds_table_skip (pl->phi, pl->lanes, m0 <= pl->kn), pl->cache);
#endif
  E->t_mul = pl->t_mul;
  E->stop = stop;
  E->progress = progress;
  E->progress_context = context;
  E->progress_start = E->progress_last = wt0;
  E->progress_phi = (uint64_t) pl->phi;
  eds_progress (E, ECM_GW_BABY, 0, 0);
  h = D / 2;
  phi = eulerphi_D (D);
  zmax = zmax_D (D);
  kn = window ((size_t) phi) + phi;
  mpres_init (acc, modulus);
  mpres_set (acc, E->one, modulus);

  lb = (spv_size_t) pl->lb;
  E->ntt_max = MAX (l, lb);
  outputf (OUTPUT_VERBOSE, "EDS stage 2: D=%" PRId64 ", phi(D)=%" PRId64
           ", giant steps m=%" PRId64 "..%" PRId64 " (K=%" PRId64
           "), covers units in [%" PRId64 ", %" PRId64 "]\n",
           D, phi, m0, m1, m1 - m0 + 1, (2 * m0 + 1) * h + zmax,
           (2 * m1 + 1) * h - zmax);
  st = cputime ();
#ifdef ECM_EDS_GW_CORE
  outputf (OUTPUT_VERBOSE, "EDS GWNUM: circular polynomial length %lu\n", (unsigned long) l);
#else
  if (!pl->direct)
    {
      E->mpzspm = mpzspm_init (E->ntt_max, modulus->orig_modulus);
      if (E->mpzspm == NULL)
        {
          outputf (OUTPUT_ERROR, "EDS stage 2: mpzspm_init failed\n");
          youpi = ECM_ERROR;
          goto end;
        }
      stats->rns_primes = E->mpzspm->sp_num;
      outputf (OUTPUT_VERBOSE, "EDS: %u small primes, final NTT length 2^%d "
               "(%lu giant steps per block)\n",
               E->mpzspm->sp_num, (int) ceil_log2 (l),
               (unsigned long) (l - phi + 1));
    }
  else
    outputf (OUTPUT_VERBOSE, "EDS: direct middle product for short wheel\n");

#endif
  if (eds_curve_setup (E) != EDS_OK)
    goto check;
  /* The wheel omits primes dividing D. Check them explicitly within the
     requested range, including 2 when the lower bound is 2. */
  {
    int64_t primes[32];
    int count = odd_primes (D, primes);
    int i;
    for (i = -1; i < count; i++)
      {
        int64_t prime = i < 0 ? 2 : primes[i];
        if (mpz_cmp_ui (B2min, (unsigned long) prime) > 0 ||
            mpz_cmp_ui (B2, (unsigned long) prime) < 0)
          continue;
        psi_single (E, acc, prime);
        mpres_gcd (f, acc, modulus);
        if (mpz_cmp_ui (f, 1) > 0)
          {
            found (E, f, "wheel prime");
            goto check;
          }
      }
    mpres_set (acc, E->one, modulus);
  }
  if (stop_requested (E))
    goto check;
#if defined(_OPENMP) && !defined(ECM_EDS_GW_CORE)
  workers_init (E, (int) threads);
#else
  (void) threads;
  workers_init (E, 1);
#endif
  if (make_IF (E, (size_t) phi) != EDS_OK || stop_requested (E))
    goto check;
  if (build_home (E, H) != EDS_OK)
    {
      if (H->T != NULL)
        vec_clear (H->T, H->n, E);
      H->T = NULL;
      goto check;
    }
  t_build = elltime (st, cputime ());
  outputf (OUTPUT_VERBOSE, "EDS: building Theta_Z on the home window took "
           "%ldms (shift progressions %ldms, NTT %ldms, CRT %ldms; mulmods: "
           "%llu total, %llu in shift progressions, %llu in psi singles)\n",
           t_build, E->tb_seq, E->t_ntt, E->t_crt, E->nmul, E->nmul_seqb,
           E->nmul_single);
  ASSERT_ALWAYS (H->n == (size_t) phi);
  ASSERT_ALWAYS (H->k0 + (int64_t) H->n == kn);
  st = cputime ();
  eds_progress (E, ECM_GW_GIANT, 0, 0);
  {
    /* giant steps inside the home window */
#ifdef ECM_EDS_GW_CORE
    // acc is still one. Consume the window before final_shift scales it.
    const int64_t last = MIN (m1, kn - 1);
    if (last >= m0)
      {
        const auto count = (size_t) (last - m0 + 1);
        const auto started = cputime ();
        prod_vec (E, acc, H->T + (m0 - H->k0), count);
        outputf (OUTPUT_VERBOSE, "EDS GWNUM home product: terms=%zu elapsed_ms=%ld\n",
                 count, elltime (started, cputime ()));
      }
#else
    int64_t m;
    for (m = m0; m <= m1 && m < kn; m++)
      MUL (E, acc, acc, H->T[m - H->k0]);
#endif
    if (m1 >= kn)
      E->status = final_shift (E, H, MAX (m0, kn), m1 + 1, l, acc, &t_seq, &t_conv, NULL);
  }
  vec_clear (H->T, H->n, E);
  t_final = elltime (st, cputime ());
#ifdef ECM_EDS_GW_CORE
  outputf (OUTPUT_VERBOSE, "EDS: final shift took %ldms (sequences and products %ldms, polymult %ldms)\n",
           t_final, t_seq, t_conv);
#else
  outputf (OUTPUT_VERBOSE, "EDS: final shift took %ldms (sequences and "
           "products %ldms, NTT and CRT %ldms: CRT in %ldms, NTT %ldms, CRT "
           "out %ldms)\n", t_final, t_seq, t_conv, E->tf_in, E->tf_ntt,
           E->tf_out);
#endif

check:
  if (E->status == EDS_OK)
    {
      eds_progress (E, ECM_GW_GCD, 0, 0);
#ifndef ECM_EDS_GW_CORE
      if (g_eds_ref_product_out != NULL && E->dead->n == 0)
        mpres_get_z (g_eds_ref_product_out, acc, modulus);
#endif
      /* factor = (primes revealed by inversions) * gcd (product, cofactor):
         see inv_robust */
      residue_gcd (E, f, acc, E->dead->R);
#ifdef ECM_EDS_GW_CORE
      if (E->mod->context->o.check)
        outputf (OUTPUT_VERBOSE, "EDS GWNUM accumulator %08lx%08lx\n",
                 mpz_fdiv_ui (E->mod->value.v, 4294967291UL),
                 mpz_fdiv_ui (E->mod->value.v, 4294967279UL));
#endif
      if (mpz_cmp (f, E->dead->R) == 0 && E->dead->n > 0)
        mpz_set (f, E->dead->found);
      else
        mpz_mul (f, f, E->dead->found);
      if (E->dead->n > 0)
        outputf (OUTPUT_VERBOSE, "EDS: %d factor(s) revealed by inversions, "
                 "product %Zd; reported factor %Zd\n", E->dead->n,
                 E->dead->found, f);
      if (mpz_cmp_ui (f, 1) > 0)
        youpi = ECM_FACTOR_FOUND_STEP2;
    }
  else if (E->status == EDS_FOUND)
    {
      mpz_set (f, E->f);
      youpi = ECM_FACTOR_FOUND_STEP2;
      outputf (OUTPUT_VERBOSE, "EDS: factor found during %s\n", E->where);
    }
  else
    youpi = E->status == EDS_STOP ? EDS_STOP : ECM_ERROR;
  outputf (OUTPUT_VERBOSE, "EDS: %llu mulmods (%.1f per phi(D)), %llu "
           "inversions, %llu psi singles, %llu progressions (%llu terms), "
           "%llu convolutions (total length %llu), conv cpu %ldms ntt / %ldms "
           "crt in the build\n", E->nmul, (double) E->nmul / (double) phi,
           E->ninv, E->nsingle, E->nseq, E->seqterms, E->nconv, E->convlen,
           E->t_ntt, E->t_crt);
  stats->seed_mulmods = E->nmul_single;
  stats->mulmods = E->nmul;
  stats->inversions = E->ninv;
  stats->spectrum_reuses = E->source_reuses;
  outputf (OUTPUT_VERBOSE, "EDS: %llu seed mulmods, %llu "
#ifdef ECM_EDS_GW_CORE
           "polynomial "
#else
           "home "
#endif
           "spectrum reuses\n",
           E->nmul_single, E->source_reuses);
end:
  mpres_clear (acc, modulus);
  workers_clear (E);
#ifdef ECM_EDS_GW_CORE
  unwind.e = NULL;
#endif
  eds_clear (E);
  outputf (OUTPUT_NORMAL, "Step 2 took %ldms\n", elltime (st0, cputime ()));
  outputf (OUTPUT_VERBOSE, "EDS: step 2 wall time %ldms\n",
           elltime (wt0, realtime ()));
  return youpi;
}

#ifndef ECM_EDS_GW_CORE
enum ecm_eds_result
ecm_eds_run_progress (mpz_ptr factor, mpz_srcptr n, mpz_srcptr u, mpz_srcptr a24,
             uint64_t lower, uint64_t upper, uint64_t d, uint64_t memory_mib,
             unsigned threads, int (*stop)(void), ecm_eds_stats *stats,
             ecm_gw_stage2_progress_fn progress, void *context)
{
  mpmod_t modulus;
  mpz_t lo, hi, a;
  curve point;
  int result;
  memset (stats, 0, sizeof (*stats));
  mpz_set_ui (factor, 0);
  if (lower < 2 || lower >= upper || upper >= (UINT64_C (1) << 61) ||
      d > INT32_MAX || d == 1 || !memory_mib || !threads || threads > INT_MAX ||
      mpz_cmp_ui (n, 3) <= 0 || mpz_even_p (n) || mpz_sgn (u) < 0 ||
      mpz_cmp (u, n) >= 0 || mpz_sgn (a24) < 0 || mpz_cmp (a24, n) >= 0)
    return ECM_EDS_ERROR;
  if (stop != NULL && stop ())
    return ECM_EDS_STOPPED;
  /* ecm() normally initializes these before invoking private libecm routines. */
  ECM_STDOUT = stdout;
  ECM_STDERR = stderr;
  set_verbose (OUTPUT_VERBOSE);
  if (mpmod_init (modulus, n, ECM_MOD_DEFAULT))
    return ECM_EDS_ERROR;
  mpz_inits (lo, hi, a, NULL);
  set_u64 (lo, lower);
  set_u64 (hi, upper);
  mpz_mul_ui (a, a24, 4);
  mpz_sub_ui (a, a, 2);
  mpz_mod (a, a, n);
  mpres_init (point.x, modulus);
  mpres_init (point.y, modulus);
  mpres_init (point.A, modulus);
  mpres_set_z (point.x, u, modulus);
  mpres_set_ui (point.y, 1, modulus);
  mpres_set_z (point.A, a, modulus);
  result = montgomery_to_weierstrass (factor, point.x, point.y, point.A, modulus);
  if (result == ECM_NO_FACTOR_FOUND)
    result = eds_stage2 (factor, &point, modulus, lo, hi, d ? (long) d : 1,
                         (double) memory_mib * 1048576.0, threads, stop, stats, 0., progress, context);
  mpres_clear (point.x, modulus);
  mpres_clear (point.y, modulus);
  mpres_clear (point.A, modulus);
  mpz_clears (lo, hi, a, NULL);
  mpmod_clear (modulus);
  if (result == EDS_STOP || (stop != NULL && stop ()))
    return ECM_EDS_STOPPED;
  if (result > 0)
    return ECM_EDS_FACTOR;
  return result == ECM_NO_FACTOR_FOUND ? ECM_EDS_COMPLETE : ECM_EDS_ERROR;
}

enum ecm_eds_result
ecm_eds_run (mpz_ptr factor, mpz_srcptr n, mpz_srcptr u, mpz_srcptr a24,
             uint64_t lower, uint64_t upper, uint64_t d, uint64_t memory_mib,
             unsigned threads, int (*stop)(void), ecm_eds_stats *stats)
{
  return ecm_eds_run_progress (factor, n, u, a24, lower, upper, d, memory_mib, threads,
                               stop, stats, NULL, NULL);
}

static int
eds_ref_init_ctx (eds_t *E, mpmod_t modulus, mpz_srcptr n,
                  mpz_srcptr x, mpz_srcptr y, mpz_srcptr a)
{
  mpres_t rx, ry, ra;
  ECM_STDOUT = stdout;
  ECM_STDERR = stderr;
  if (mpmod_init (modulus, n, ECM_MOD_MPZ))
    return -1;
  mpres_init (rx, modulus);
  mpres_init (ry, modulus);
  mpres_init (ra, modulus);
  mpres_set_z (rx, x, modulus);
  mpres_set_z (ry, y, modulus);
  mpres_set_z (ra, a, modulus);
  eds_init (E, modulus, rx, ry, ra);
  mpres_clear (rx, modulus);
  mpres_clear (ry, modulus);
  mpres_clear (ra, modulus);
  workers_init (E, 1);
  return 0;
}

static int
eds_ref_finish_status (eds_t *E, mpz_ptr factor)
{
  if (E->status == EDS_OK && E->dead->n == 0)
    return 0;
  if (factor != NULL)
    {
      if (E->status == EDS_FOUND)
        mpz_set (factor, E->f);
      else if (E->dead->n > 0)
        mpz_set (factor, E->dead->found);
    }
  return (E->status == EDS_FOUND || E->dead->n > 0) ? 1 : -1;
}

int
ecm_eds_ref_mont_to_weierstrass (mpz_ptr factor, mpz_ptr wx, mpz_ptr wy, mpz_ptr wa,
                                 mpz_srcptr n, mpz_srcptr u, mpz_srcptr a24)
{
  mpmod_t modulus;
  mpz_t a;
  mpres_t rx, ry, ra;
  int r;
  if (factor != NULL)
    mpz_set_ui (factor, 0);
  if (mpmod_init (modulus, n, ECM_MOD_MPZ))
    return -1;
  mpz_init (a);
  mpz_mul_ui (a, a24, 4);
  mpz_sub_ui (a, a, 2);
  mpz_mod (a, a, n);
  mpres_init (rx, modulus);
  mpres_init (ry, modulus);
  mpres_init (ra, modulus);
  mpres_set_z (rx, u, modulus);
  mpres_set_ui (ry, 1, modulus);
  mpres_set_z (ra, a, modulus);
  r = montgomery_to_weierstrass (factor, rx, ry, ra, modulus);
  if (r == ECM_NO_FACTOR_FOUND)
    {
      mpres_get_z (wx, rx, modulus);
      mpres_get_z (wy, ry, modulus);
      mpres_get_z (wa, ra, modulus);
    }
  mpres_clear (rx, modulus);
  mpres_clear (ry, modulus);
  mpres_clear (ra, modulus);
  mpz_clear (a);
  mpmod_clear (modulus);
  if (r == ECM_NO_FACTOR_FOUND)
    return 0;
  return r > 0 ? 1 : -1;
}

int
ecm_eds_ref_setup (mpz_ptr factor, mpz_ptr b, mpz_ptr p2, mpz_ptr p3,
                   mpz_ptr p4, mpz_ptr p5, mpz_ptr ip2,
                   mpz_srcptr n, mpz_srcptr x, mpz_srcptr y, mpz_srcptr a)
{
  mpmod_t modulus;
  eds_t E[1];
  int st;
  if (factor != NULL)
    mpz_set_ui (factor, 0);
  if (eds_ref_init_ctx (E, modulus, n, x, y, a) != 0)
    return -1;
  if (eds_curve_setup (E) == EDS_OK && E->dead->n == 0)
    {
      mpres_get_z (b, E->b, modulus);
      mpres_get_z (p2, E->p2, modulus);
      mpres_get_z (p3, E->p3, modulus);
      mpres_get_z (p4, E->p4, modulus);
      mpres_get_z (p5, E->p5, modulus);
      mpres_get_z (ip2, E->ip2, modulus);
    }
  st = eds_ref_finish_status (E, factor);
  workers_clear (E);
  eds_clear (E);
  mpmod_clear (modulus);
  return st;
}

int
ecm_eds_ref_psi (mpz_ptr factor, mpz_t *out, mpz_srcptr n,
                 mpz_srcptr x, mpz_srcptr y, mpz_srcptr a,
                 const int64_t *ks, size_t nk)
{
  mpmod_t modulus;
  eds_t E[1];
  mpres_t r;
  size_t i;
  int st;
  if (factor != NULL)
    mpz_set_ui (factor, 0);
  if (eds_ref_init_ctx (E, modulus, n, x, y, a) != 0)
    return -1;
  if (eds_curve_setup (E) == EDS_OK && E->dead->n == 0)
    {
      mpres_init (r, modulus);
      for (i = 0; i < nk; i++)
        {
          psi_single (E, r, ks[i]);
          mpres_get_z (out[i], r, modulus);
        }
      mpres_clear (r, modulus);
    }
  st = eds_ref_finish_status (E, factor);
  workers_clear (E);
  eds_clear (E);
  mpmod_clear (modulus);
  return st;
}

int
ecm_eds_ref_prog (mpz_ptr factor, mpz_t *out, mpz_t *inv, mpz_srcptr n,
                  mpz_srcptr x, mpz_srcptr y, mpz_srcptr a,
                  int64_t e, int64_t step, size_t len)
{
  mpmod_t modulus;
  eds_t E[1];
  mpres_t *vo = NULL, *vi = NULL;
  size_t i;
  int st;
  if (factor != NULL)
    mpz_set_ui (factor, 0);
  if (eds_ref_init_ctx (E, modulus, n, x, y, a) != 0)
    return -1;
  if (eds_curve_setup (E) == EDS_OK && E->dead->n == 0)
    {
      vo = vec_init (len, E);
      if (inv != NULL)
        vi = vec_init (len, E);
      if (prog (E, vo, vi, e, step, len) == EDS_OK && E->dead->n == 0)
        {
          for (i = 0; i < len; i++)
            {
              mpres_get_z (out[i], vo[i], modulus);
              if (inv != NULL)
                mpres_get_z (inv[i], vi[i], modulus);
            }
        }
      vec_clear (vo, len, E);
      if (vi != NULL)
        vec_clear (vi, len, E);
    }
  st = eds_ref_finish_status (E, factor);
  workers_clear (E);
  eds_clear (E);
  mpmod_clear (modulus);
  return st;
}

int
ecm_eds_ref_IF (mpz_ptr factor, mpz_t *out, mpz_srcptr n,
                mpz_srcptr x, mpz_srcptr y, mpz_srcptr a,
                int64_t D, size_t nmax)
{
  mpmod_t modulus;
  eds_t E[1];
  size_t i;
  int st;
  if (factor != NULL)
    mpz_set_ui (factor, 0);
  if (eds_ref_init_ctx (E, modulus, n, x, y, a) != 0)
    return -1;
  E->D = D;
  if (eds_curve_setup (E) == EDS_OK && E->dead->n == 0)
    {
      if (make_IF (E, nmax) == EDS_OK && E->dead->n == 0)
        for (i = 0; i < nmax; i++)
          mpres_get_z (out[i], E->IF[i], modulus);
    }
  st = eds_ref_finish_status (E, factor);
  workers_clear (E);
  eds_clear (E);
  mpmod_clear (modulus);
  return st;
}

int
ecm_eds_ref_shift (mpz_ptr factor, mpz_t *out, mpz_srcptr n,
                   mpz_srcptr x, mpz_srcptr y, mpz_srcptr a,
                   int64_t D, const mpz_t *T, size_t n1,
                   int64_t v0, int64_t w0, size_t M)
{
  mpmod_t modulus;
  eds_t E[1];
  mpres_t *vT = NULL, *vo = NULL;
  size_t i;
  int st;
  if (factor != NULL)
    mpz_set_ui (factor, 0);
  if (eds_ref_init_ctx (E, modulus, n, x, y, a) != 0)
    return -1;
  E->D = D;
  if (eds_curve_setup (E) == EDS_OK && E->dead->n == 0 && make_IF (E, n1) == EDS_OK && E->dead->n == 0)
    {
      middle_source source = {NULL, NULL, 0};
      vT = vec_init (n1, E);
      vo = vec_init (M, E);
      for (i = 0; i < n1; i++)
        mpres_set_z (vT[i], T[i], modulus);
      if (shift (E, vo, vT, n1, v0, w0, M, &source) == EDS_OK && E->dead->n == 0)
        for (i = 0; i < M; i++)
          mpres_get_z (out[i], vo[i], modulus);
      if (source.coeff != NULL)
        vec_clear (source.coeff, n1, E);
      middle_clear (E, &source);
      vec_clear (vT, n1, E);
      vec_clear (vo, M, E);
    }
  st = eds_ref_finish_status (E, factor);
  workers_clear (E);
  eds_clear (E);
  mpmod_clear (modulus);
  return st;
}

enum ecm_eds_result
ecm_eds_ref_stage2_product (mpz_ptr out_product, mpz_ptr factor,
                            mpz_srcptr n, mpz_srcptr u, mpz_srcptr a24,
                            uint64_t lower, uint64_t upper, uint64_t d,
                            uint64_t memory_mib, ecm_eds_stats *stats)
{
  mpmod_t modulus;
  mpz_t lo, hi, a;
  curve point;
  int result;
  memset (stats, 0, sizeof (*stats));
  mpz_set_ui (factor, 0);
  if (out_product != NULL)
    mpz_set_ui (out_product, 0);
  ECM_STDOUT = stdout;
  ECM_STDERR = stderr;
  set_verbose (OUTPUT_NORMAL);
  if (mpmod_init (modulus, n, ECM_MOD_MPZ))
    return ECM_EDS_ERROR;
  mpz_inits (lo, hi, a, NULL);
  set_u64 (lo, lower);
  set_u64 (hi, upper);
  mpz_mul_ui (a, a24, 4);
  mpz_sub_ui (a, a, 2);
  mpz_mod (a, a, n);
  mpres_init (point.x, modulus);
  mpres_init (point.y, modulus);
  mpres_init (point.A, modulus);
  mpres_set_z (point.x, u, modulus);
  mpres_set_ui (point.y, 1, modulus);
  mpres_set_z (point.A, a, modulus);
  result = montgomery_to_weierstrass (factor, point.x, point.y, point.A, modulus);
  if (result == ECM_NO_FACTOR_FOUND)
    {
      g_eds_ref_product_out = out_product;
      result = eds_stage2 (factor, &point, modulus, lo, hi, d ? (long) d : 1,
                           (double) memory_mib * 1048576.0, 1, NULL, stats, 0., NULL, NULL);
      g_eds_ref_product_out = NULL;
    }
  mpres_clear (point.x, modulus);
  mpres_clear (point.y, modulus);
  mpres_clear (point.A, modulus);
  mpz_clears (lo, hi, a, NULL);
  mpmod_clear (modulus);
  if (result > 0)
    return ECM_EDS_FACTOR;
  return result == ECM_NO_FACTOR_FOUND ? ECM_EDS_COMPLETE : ECM_EDS_ERROR;
}
#endif
