// SPDX-License-Identifier: GPL-3.0-only
// Included by tailmul.cl for the Edwards FFT3161 plan.

#include "tailgfsquare.cl"

#if NTT_GF31
#define ED_GF GF31
#define ED_TRIG TrigGF31
#define ED_DIST DISTGF31
#define ED_TRIG_DIST DISTHTRIGGF31
#define ED_TRIG_MODE TAIL_TRIGS31
#define ED_HEIGHT_TRIGS SMALL_HEIGHT
#define ED_TWIDDLE cmul
#else
#define ED_GF GF61
#define ED_TRIG TrigGF61
#define ED_DIST DISTGF61
#define ED_TRIG_DIST DISTHTRIGGF61
#define ED_TRIG_MODE TAIL_TRIGS61
#define ED_HEIGHT_TRIGS (2 * SMALL_HEIGHT)
#define ED_TWIDDLE cmulTwid
#endif

// With ECM_EDWARDS_QUAD, the outputs are E, F, G and H. Otherwise e, g,
// and h hold XY, YY and XX, to be combined by the next carry.
KERNEL_CAP(G_H * 2) edwardsTail(P(T2) e, P(T2) f, P(T2) g, P(T2) h,
                                CP(T2) x, CP(T2) y, CP(T2) z, u32 base, Trig smallTrig) {
  local ED_GF lds[LDS_BYTES(2) / sizeof(ED_GF)];
  LDSinit(lds, 2);

  ED_GF u[NH], v[NH];
  const u32 line_u = get_line_number(base);
  const u32 lane = get_local_id(0);
  const bool second = lane >= G_H;
  const u32 low = lane % G_H;
  const u32 line = second ? TAIL_PARTNER(line_u) : line_u;
  const u32 memline = transPos(line, MIDDLE, WIDTH);
  const ED_TRIG trigs = (ED_TRIG) (smallTrig + ED_TRIG_DIST);

  dependentLaunchWait();
  readTailFusedLine((CP(ED_GF)) (x + ED_DIST), u, line, low);
  readTailFusedLine((CP(ED_GF)) (y + ED_DIST), v, line, low);
#if ECM_EDWARDS_QUAD
  ED_GF zz[NH];
#if !ECM_EDWARDS_LATE_Z
  readTailFusedLine((CP(ED_GF)) (z + ED_DIST), zz, line, low);
#endif
#endif
  fft_HEIGHT1(lds, u, trigs, 2, low);
  fft_HEIGHT1(lds, v, trigs, 2, low);
#if ECM_EDWARDS_QUAD && !ECM_EDWARDS_LATE_Z
  fft_HEIGHT1(lds, zz, trigs, 2, low);
#endif

#if ED_TRIG_MODE >= 1
  const ED_GF trig = ED_TWIDDLE(TFLOAD(&trigs[ED_HEIGHT_TRIGS + low]),
      TSLOAD(&trigs[ED_HEIGHT_TRIGS + G_H + TAIL_TRIG_LINE(line_u) * 2 + second]));
#else
  const ED_GF trig = TOLOAD(&trigs[ED_HEIGHT_TRIGS + TAIL_TRIG_LINE(line_u) * G_H * 2 + lane]);
#endif
  const bool self = TAIL_SELF_PAIRED(line_u);
  revLineOrSelf(lds, u, self);
  revLineOrSelf(lds, v, self);
  ED_GF xy[NH];
  #pragma unroll
  for (u32 i = 0; i < NH; ++i) xy[i] = u[i];
  pairMul(NH/2, xy, xy + NH/2, v, v + NH/2, trig, self);
#if ECM_EDWARDS_QUAD
  #pragma unroll
  for (u32 i = 0; i < NH; ++i) xy[i] = add(xy[i], xy[i]);
#endif
  revLineOrSelf(lds, xy, self);
  fft_HEIGHT2(lds, xy, trigs, 2, low);
  writeTailFusedLine(xy, (P(ED_GF)) (e + ED_DIST), memline, low);

#if ECM_EDWARDS_QUAD && ECM_EDWARDS_LATE_Z
  // The replay binds E to the former X buffer, so this still reads the
  // original Z even when Z starts in the multiply workspace.
  readTailFusedLine((CP(ED_GF)) (z + ED_DIST), zz, line, low);
  fft_HEIGHT1(lds, zz, trigs, 2, low);
#endif
  pairSq(NH/2, u, u + NH/2, trig, self);
  pairSq(NH/2, v, v + NH/2, trig, self);
#if ECM_EDWARDS_QUAD
  revLineOrSelf(lds, zz, self);
  pairSq(NH/2, zz, zz + NH/2, trig, self);
  #pragma unroll
  for (u32 i = 0; i < NH; ++i) {
    const ED_GF xx_i = u[i], yy_i = v[i];
    const ED_GF sum = add(xx_i, yy_i);
    zz[i] = sub(sum, add(zz[i], zz[i]));
    v[i] = sum;
    u[i] = sub(xx_i, yy_i);
  }
  revLineOrSelf(lds, zz, self);
  fft_HEIGHT2(lds, zz, trigs, 2, low);
  writeTailFusedLine(zz, (P(ED_GF)) (f + ED_DIST), memline, low);
#endif
  revLineOrSelf(lds, v, self);
  fft_HEIGHT2(lds, v, trigs, 2, low);
  writeTailFusedLine(v, (P(ED_GF)) (g + ED_DIST), memline, low);
  revLineOrSelf(lds, u, self);
  fft_HEIGHT2(lds, u, trigs, 2, low);
  writeTailFusedLine(u, (P(ED_GF)) (h + ED_DIST), memline, low);
}

#undef ED_TWIDDLE
#undef ED_HEIGHT_TRIGS
#undef ED_TRIG_MODE
#undef ED_TRIG_DIST
#undef ED_DIST
#undef ED_TRIG
#undef ED_GF
