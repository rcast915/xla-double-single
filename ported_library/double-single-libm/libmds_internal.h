/* Copyright 2026

   by

   University of Texas at El Paso
   College of Engineering
   Department of Computer Science

   Contributor: Christoph Lauter

   Released under the MIT License; see LICENSE at the root of this
   repository.

*/

#ifndef LIBMDS_INTERNAL_H
#define LIBMDS_INTERNAL_H

#include <stdint.h>
#include "libmds.h"

typedef uint32_t __libmds_uint32_t;
typedef int32_t __libmds_int32_t;
typedef __libmds_uint32_t __libmds_binary32_bits_t;

static inline __libmds_binary32_bits_t __libmds_binary32_to_bits(__libmds_binary32_t x) {
  __libmds_binary32_t xx;
  __libmds_binary32_bits_t bb;

  xx = x;
  __builtin_memcpy(&bb, &xx, sizeof(bb));
  return bb;
}

static inline __libmds_binary32_t __libmds_binary32_from_bits(__libmds_binary32_bits_t b) {
  __libmds_binary32_bits_t bb;
  __libmds_binary32_t xx;

  bb = b;
  __builtin_memcpy(&xx, &bb, sizeof(xx));
  return xx;
}

static inline __libmds_binary32_t __libmds_two_pow_normal(__libmds_int32_t k) {
  __libmds_binary32_bits_t b;

  b = ((__libmds_binary32_bits_t) (((__libmds_int32_t) 127) + k)) << 23;
  return __libmds_binary32_from_bits(b);
}

static inline __libmds_int32_t __libmds_logb_finite_non_zero(__libmds_binary32_t x) {
  __libmds_binary32_bits_t b;
  __libmds_int32_t E, G, G1, G2, F, H;
  __libmds_binary32_t s1, s2;
  __libmds_binary32_t sx1, ssx;
  __libmds_binary32_bits_t c;
  
  b = __libmds_binary32_to_bits(x);
  b >>= 23u;
  b &= (__libmds_binary32_bits_t) 0xff;
  E = ((__libmds_int32_t) b) - ((__libmds_int32_t) 127);
  G = -E;
  G1 = G >> 1u;
  G2 = G - G1;
  s1 = __libmds_two_pow_normal(G1);
  s2 = __libmds_two_pow_normal(G2);
  sx1 = s1 * x;
  ssx = s2 * sx1;
  c = __libmds_binary32_to_bits(ssx);
  c >>= 23u;
  c &= (__libmds_binary32_bits_t) 0xff;
  F = ((__libmds_int32_t) c) - ((__libmds_int32_t) 127);
  H = E + F;
  return H;
}

static inline void __libmds_fast_add_2_11(__libmds_binary32_t * restrict rh,
					  __libmds_binary32_t * restrict rl,
					  __libmds_binary32_t a, 
					  __libmds_binary32_t b) {
  __libmds_binary32_t s;
  __libmds_binary32_t z;
  __libmds_binary32_t t;

  s = a + b;
  z = s - a;
  t = b - z;
  
  *rh = s;
  *rl = t;
}

static inline void __libmds_add_2_11(__libmds_binary32_t * restrict rh,
				     __libmds_binary32_t * restrict rl,
				     __libmds_binary32_t a, 
				     __libmds_binary32_t b) {
  __libmds_binary32_t s;
  __libmds_binary32_t ap;
  __libmds_binary32_t bp;
  __libmds_binary32_t da;
  __libmds_binary32_t db;
  __libmds_binary32_t t;

  s = a + b;
  ap = s - b;
  bp = s - ap;
  da = a - ap;
  db = b - bp;
  t = da + db;

  *rh = s;
  *rl = t;
}

static inline void __libmds_add_2_12(__libmds_binary32_t * restrict rh,
				     __libmds_binary32_t * restrict rl,
				     __libmds_binary32_t a,
				     __libmds_binary32_t bh,
				     __libmds_binary32_t bl) {
  __libmds_binary32_t resh, resl;
  __libmds_binary32_t t1h, t1l;
  __libmds_binary32_t t2;

  __libmds_add_2_11(&t1h, &t1l, a, bh);
  t2 = t1l + bl;
  __libmds_fast_add_2_11(&resh, &resl, t1h, t2);
  
  *rh = resh;
  *rl = resl;
}

static inline void __libmds_add_2_22(__libmds_binary32_t * restrict rh,
				     __libmds_binary32_t * restrict rl,
				     __libmds_binary32_t ah,
				     __libmds_binary32_t al,				     
				     __libmds_binary32_t bh,
				     __libmds_binary32_t bl) {
  __libmds_binary32_t resh, resl;
  __libmds_binary32_t t1h, t1l;
  __libmds_binary32_t t2;
  __libmds_binary32_t t3;

  __libmds_add_2_11(&t1h, &t1l, ah, bh);
  t2 = al + bl;
  t3 = t1l + t2;
  __libmds_fast_add_2_11(&resh, &resl, t1h, t3);
  
  *rh = resh;
  *rl = resl;
}

static inline void __libmds_mul_2_11(__libmds_binary32_t * restrict rh,
				     __libmds_binary32_t * restrict rl,
				     __libmds_binary32_t a, 
				     __libmds_binary32_t b) {
  __libmds_binary32_t h, l;
  __libmds_binary32_t t;

  h = a * b;
  t = -h;
  l = __builtin_fmaf(a, b, t);
  
  *rh = h;
  *rl = l;
}

static inline void __libmds_mul_2_12(__libmds_binary32_t * restrict rh,
				     __libmds_binary32_t * restrict rl,
				     __libmds_binary32_t a,
				     __libmds_binary32_t bh,
				     __libmds_binary32_t bl) {
  __libmds_binary32_t resh, resl;
  __libmds_binary32_t t1h, t1l;
  __libmds_binary32_t t2;
  __libmds_binary32_t t3;

  __libmds_mul_2_11(&t1h, &t1l, a, bh);
  t2 = a * bl;
  t3 = t1l + t2;
  __libmds_fast_add_2_11(&resh, &resl, t1h, t3);
  
  *rh = resh;
  *rl = resl;
}

static inline void __libmds_mul_2_22(__libmds_binary32_t * restrict rh,
				     __libmds_binary32_t * restrict rl,
				     __libmds_binary32_t ah,
				     __libmds_binary32_t al,
				     __libmds_binary32_t bh,
				     __libmds_binary32_t bl) {
  __libmds_binary32_t resh, resl;
  __libmds_binary32_t t1h, t1l;
  __libmds_binary32_t t2;
  __libmds_binary32_t t3;
  __libmds_binary32_t t4;
  __libmds_binary32_t t5;

  __libmds_mul_2_11(&t1h, &t1l, ah, bh);
  t2 = ah * bl;
  t3 = al * bh;
  t4 = t2 + t3;
  t5 = t4 + t1l;
  __libmds_add_2_11(&resh, &resl, t1h, t5);

  *rh = resh;
  *rl = resl;  
}

static inline void __libmds_horner_2_112(__libmds_binary32_t * restrict rh,
					 __libmds_binary32_t * restrict rl,
					 __libmds_binary32_t c,
					 __libmds_binary32_t x,
					 __libmds_binary32_t qh,
					 __libmds_binary32_t ql) {
  __libmds_binary32_t resh, resl;
  __libmds_binary32_t t1h, t1l;

  __libmds_mul_2_12(&t1h, &t1l, x, qh, ql);
  __libmds_add_2_12(&resh, &resl, c, t1h, t1l);
  
  *rh = resh;
  *rl = resl;
}

static inline void __libmds_horner_2_121(__libmds_binary32_t * restrict rh,
					 __libmds_binary32_t * restrict rl,
					 __libmds_binary32_t c,
					 __libmds_binary32_t xh,
					 __libmds_binary32_t xl,
					 __libmds_binary32_t q) {
  __libmds_binary32_t resh, resl;
  __libmds_binary32_t t1h, t1l;

  __libmds_mul_2_12(&t1h, &t1l, q, xh, xl);
  __libmds_add_2_12(&resh, &resl, c, t1h, t1l);
  
  *rh = resh;
  *rl = resl;
}

static inline void __libmds_horner_2_122(__libmds_binary32_t * restrict rh,
					 __libmds_binary32_t * restrict rl,
					 __libmds_binary32_t c,
					 __libmds_binary32_t xh,
					 __libmds_binary32_t xl,
					 __libmds_binary32_t qh,
					 __libmds_binary32_t ql) {
  __libmds_binary32_t resh, resl;
  __libmds_binary32_t t1h, t1l;

  __libmds_mul_2_22(&t1h, &t1l, xh, xl, qh, ql);
  __libmds_add_2_12(&resh, &resl, c, t1h, t1l);
  
  *rh = resh;
  *rl = resl;
}

static inline void __libmds_horner_2_222(__libmds_binary32_t * restrict rh,
					 __libmds_binary32_t * restrict rl,
					 __libmds_binary32_t ch,
					 __libmds_binary32_t cl,
					 __libmds_binary32_t xh,
					 __libmds_binary32_t xl,
					 __libmds_binary32_t qh,
					 __libmds_binary32_t ql) {
  __libmds_binary32_t resh, resl;
  __libmds_binary32_t t1h, t1l;

  __libmds_mul_2_22(&t1h, &t1l, xh, xl, qh, ql);
  __libmds_add_2_22(&resh, &resl, ch, cl, t1h, t1l);
  
  *rh = resh;
  *rl = resl;
}

#endif
