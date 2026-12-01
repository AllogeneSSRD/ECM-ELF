// Copyright (C) Mihai Preda and George Woltman

#if NTT_GF31

void OVERLOAD onePairSq(GF31* pa, GF31* pb, GF31 t_squared, const u32 t_squared_type) {
  GF31 a = *pa, b = *pb;
  GF31 b2t2, c, d;

  X2conjb(a, b);
  b2t2 = cmul(csq(b), t_squared);     // b2t2 = b^2 * t_squared
  if (t_squared_type == 0)            // mul t_squared by 1
    c = csq_sub(a, b2t2);             // a^2 - (b^2 * t_squared)
  if (t_squared_type == 1)            // mul t_squared by i
    c = csq_subi(a, b2t2);            // a^2 - i*(b^2 * t_squared)
  if (t_squared_type == 2)            // mul t_squared by -1
    c = csq_add(a, b2t2);             // a^2 - -1*(b^2 * t_squared)
  if (t_squared_type == 3)            // mul t_squared by -i
    c = csq_addi(a, b2t2);            // a^2 - -i*(b^2 * t_squared)
  d = mul2(cmul(a, b));
  X2_conjb(c, d);
  *pa = SWAP_XY(c), *pb = SWAP_XY(d);
}

void OVERLOAD pairSq(u32 N, GF31 *u, GF31 *v, GF31 base_squared, bool special) {
  u32 me = get_local_id(0);

  // Always unroll: NH / 4 is a compile-time constant, and a rolled loop indexes u[] and v[] at run time, which puts them in local memory
  // (NVRTC 12.8 left the GF61 version rolled: 128 bytes of local memory in tailSquareGF61).
  #pragma unroll
  for (i32 i = 0; i < NH / 4; ++i, base_squared = mul_t8(base_squared)) {
    if (special && i == 0 && me == 0) {
#if PFA
      // The two self-paired elements of a PFA tail line have t^2 = w^k3 and -w^k3 (w a PFA-th root of unity), not 1 and -1.  Use the general
      // formula with each element as its own partner.
      GF31 self = u[i];
      onePairSq(&u[i], &self, base_squared, 0);
      self = v[i];
      onePairSq(&v[i], &self, base_squared, 2);
#else
      u[i] = SWAP_XY(mul2(foo(u[i])));
      v[i] = SWAP_XY(shl(csq(v[i]), 2));
#endif
    } else {
      onePairSq(&u[i], &v[i], base_squared, 0);
    }

    if (N == NH) {
      onePairSq(&u[i+NH/2], &v[i+NH/2], base_squared, 2);
    }

    onePairSq(&u[i+NH/4], &v[i+NH/4], base_squared, 1);

    if (N == NH) {
      onePairSq(&u[i+3*NH/4], &v[i+3*NH/4], base_squared, 3);
    }
  }
}

#endif

#if NTT_GF61

void OVERLOAD onePairSq(GF61* pa, GF61* pb, GF61 t_squared, const u32 t_squared_type) {
  GF61 a = *pa, b = *pb;
  GF61 a2, b2, b2t2, ab, c, d;

// This code saves one wideMul but could result in higher register usage or less freedom scheduling integer ops.  The real world benefit from this
// version is miniscule.  The old code is still available (for now).
#if !DISABLE_NEW_ONEPAIRSQ
  X2qconjb(&a, &b);                             // X2(a, conjugate(b)).  a.x range is 0..2+, a.y range is -1-..1+, b.x range is -1-..1+, b.y range is 0..2+
  // Compute -2ab as a^2 + b^2 - (a + b)^2.  a + b is twice the original a: the conjugate(b) terms cancel, so ab range is 0..2+ (a negative
  // a.y or b.x wraps harmlessly in u64).  Before the M61 offsets below, so csqnaq needs no modM61 of ab.
  ab = addq(a, b);
  a.y += 2*M61;                                 // a range is  0..2+ / 1-..3+
  b.x += 2*M61;                                 // b range is 1-..3+ / 0..2+

  a2 = csqq(a, 3, 4);                           // a2 = a^2, a2 range is 0..2+
  b2 = csq(b, 4, 3);                            // b2 = b^2, b2 range is 0..1+

  d = csqnaq(ab, a2, 3);                        // a^2 - (a + b)^2, range is 0..2+ (128-bit weakModM61s)
  d = addq(d, b2);                              // d = -2ab = a^2 + b^2 - (a + b)^2, range is 0..3+

  b2t2 = cmul(b2, t_squared);                   // b2t2 = b^2 * t_squared, b2t2 range is 0..1+

  if (t_squared_type == 0) {                    // mul t_squared by 1
    c = subq(a2, b2t2);                         // c range is -1-..2+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c range is -4-..2+, d.x range is -1-..5+, d.y range is -5-..1+
    c = modM61q(c, 5);
    d = modM61q(d, 2, 6);
  }
  if (t_squared_type == 1) {                    // mul t_squared by i
    c = subiq(a2, b2t2);                        // c.x range is 0..3+, c.y range is -1-..2+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c.x range is -3-..3+, c.y range is -4-..2+, d.x range is 0..6+, d.y range is -5-..1+
    c = modM61q(c, 4, 5);
    d = modM61q(d, 0, 6);
  }
  if (t_squared_type == 2) {                    // mul t_squared by -1
    c = addq(a2, b2t2);                         // c range is 0..3+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c range is -3-..3+, d.x range is 0..6+, d.y range is -6-..0
    c = modM61q(c, 4);
    d = modM61q(d, 0, 7);
  }
  if (t_squared_type == 3) {                    // mul t_squared by -i
    c = addiq(a2, b2t2);                        // c.x range is -1-..2+, c.y range is 0..3+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c.x range is -4-..2+, c.y range is -3-..3+, d.x range is -1-..5+, d.y range is -6-..0
    c = modM61q(c, 5, 4);
    d = modM61q(d, 2, 7);
  }
#else
  X2conjb(a, b);                                // X2(a, conjugate(b))
  a2 = csqq(a, 2);                              // a2 = a^2, a2.x range is 0..7+, a2.y range is 0..2+
  a2.x = modM61(a2.x);                          // a2.x range is 0..1+, a2.y range is 0..2+
  b2t2 = cmul(csq(b), t_squared);               // b2t2 = b^2 * t_squared, b2t2 range is 0..1+
  d = cmul(a, b); d = d + d;                    // d = 2ab, d range is 0..2+
  if (t_squared_type == 0) {                    // mul t_squared by 1
    c = subq(a2, b2t2);                         // c.x range is -1..2+, c.y range is -1-..3+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is -1-..4+, c.y range is -1-..5+, d.x range is -3-..2+, d.y range is -3-..3+
    c = modM61q(c, 2);
    d = modM61q(d, 4);
  }
  if (t_squared_type == 1) {                    // mul t_squared by i
    c = subiq(a2, b2t2);                        // c.x range is 0..3+, c.y range is -1-..3+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is 0..5+, c.y range is -1..5+, d.x range is -2-..3+, d.y range is -3-..3+
    c = modM61q(c, 0, 2);
    d = modM61q(d, 4);
  }
  if (t_squared_type == 2) {                    // mul t_squared by -1
    c = addq(a2, b2t2);                         // c.x range is 0..3+, c.y range is 0..4+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is 0..5+, c.y range is 0..6+, d.x range is -2-..3+, d.y range is -4-..2+
    c = modM61q(c, 0);
    d = modM61q(d, 3, 5);
  }
  if (t_squared_type == 3) {                    // mul t_squared by -i
    c = addiq(a2, b2t2);                        // c.x range is -1-..2+, c.y range is 0..4+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is -1-..4+, c.y range is 0..6+, d.x range is -3-..2+, d.y range is -4-..2+
    c = modM61q(c, 2, 0);
    d = modM61q(d, 4, 5);
  }
#endif
  *pa = SWAP_XY(c), *pb = SWAP_XY(d);
}

void OVERLOAD pairSq(u32 N, GF61 *u, GF61 *v, GF61 base_squared, bool special) {
  u32 me = get_local_id(0);

  // Always unroll: NH / 4 is a compile-time constant, and a rolled loop indexes u[] and v[] at run time, which puts them in local memory
  // (NVRTC 12.8 left the GF61 version rolled: 128 bytes of local memory in tailSquareGF61).
  #pragma unroll
  for (i32 i = 0; i < NH / 4; ++i, base_squared = mul_t8(base_squared)) {
    if (special && i == 0 && me == 0) {
#if PFA
      // The two self-paired elements of a PFA tail line have t^2 = w^k3 and -w^k3 (w a PFA-th root of unity), not 1 and -1.  Use the general
      // formula with each element as its own partner.
      GF61 self = u[i];
      onePairSq(&u[i], &self, base_squared, 0);
      self = v[i];
      onePairSq(&v[i], &self, base_squared, 2);
#else
      u[i] = SWAP_XY(mul2(foo(u[i])));
      v[i] = SWAP_XY(shl(csq(v[i]), 2));
#endif
    } else {
      onePairSq(&u[i], &v[i], base_squared, 0);
    }

    if (N == NH) {
      onePairSq(&u[i+NH/2], &v[i+NH/2], base_squared, 2);
    }

    onePairSq(&u[i+NH/4], &v[i+NH/4], base_squared, 1);

    if (N == NH) {
      onePairSq(&u[i+3*NH/4], &v[i+3*NH/4], base_squared, 3);
    }
  }
}

#endif
