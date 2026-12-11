/* Copyright 2026

   by

   University of Texas at El Paso
   College of Engineering
   Department of Computer Science

   Contributor: Christoph Lauter

   Released under the MIT License; see LICENSE at the root of this
   repository.

*/

#include <stddef.h>
#include "libmds_internal.h"

#define __LIBMDS_EXPDS_OMEGA                       ((__libmds_binary32_t) (0x1.fffffep127f))
#define __LIBMDS_EXPDS_OVERFLOW_BOUND_HI           ((__libmds_binary32_t) (0x1.62e43p6f))
#define __LIBMDS_EXPDS_OVERFLOW_BOUND_LO           ((__libmds_binary32_t) (-0x1.25c612p-22f))
#define __LIBMDS_EXPDS_COMPLETE_UNDERFLOW_BOUND_HI ((__libmds_binary32_t) (-0x1.9fe36ap6f))
#define __LIBMDS_EXPDS_COMPLETE_UNDERFLOW_BOUND_LO ((__libmds_binary32_t) (0x1.d32c42p-18f))
#define __LIBMDS_EXPDS_SCALED_RCPR_LOG_TWO         ((__libmds_binary32_t) (0x1.715476p8f))
#define __LIBMDS_EXPDS_SHIFTER                     ((__libmds_binary32_t) (0x1.8p23f))
#define __LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_0     ((__libmds_binary32_t) (-0x1.62p-9f))
#define __LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_1     ((__libmds_binary32_t) (-0x1.c8p-18f))
#define __LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_2     ((__libmds_binary32_t) (-0x1.8p-28f))
#define __LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_3     ((__libmds_binary32_t) (0x1.06p-37f))
#define __LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_4     ((__libmds_binary32_t) (-0x1.dp-48f))
#define __LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_5     ((__libmds_binary32_t) (0x1.0cp-57f))
#define __LIBMDS_EXPDS_POLY_COEFF_0                ((__libmds_binary32_t) (0x1.0p0f))
#define __LIBMDS_EXPDS_POLY_COEFF_1                ((__libmds_binary32_t) (0x1.0p0f))
#define __LIBMDS_EXPDS_POLY_COEFF_2                ((__libmds_binary32_t) (0x1p-1f))
#define __LIBMDS_EXPDS_POLY_COEFF_3                ((__libmds_binary32_t) (0x1.555558p-3f))
#define __LIBMDS_EXPDS_POLY_COEFF_4                ((__libmds_binary32_t) (0x1.55555cp-5f))

#include "exp_table.h"

void expds(__libmds_binary32_t * restrict yh, __libmds_binary32_t * restrict yl,
	   __libmds_binary32_t xh, __libmds_binary32_t xl) {
  __libmds_binary32_t resh, resl;
  __libmds_binary32_t sxh, ssxh;
  __libmds_binary32_t k;
  __libmds_binary32_bits_t ssxhbits;
  __libmds_uint32_t t1;
  __libmds_int32_t kint;
  __libmds_int32_t n;
  size_t idx;
  __libmds_binary32_t l2k_0;
  __libmds_binary32_t l2k_1;
  __libmds_binary32_t l2k_2;
  __libmds_binary32_t l2k_3;
  __libmds_binary32_t l2k_4;
  __libmds_binary32_t l2k_5;
  __libmds_binary32_t rt1;
  __libmds_binary32_t rt2h, rt2l;
  __libmds_binary32_t rt3h, rt3l;
  __libmds_binary32_t rt4h, rt4l;
  __libmds_binary32_t rt5h, rt5l;
  __libmds_binary32_t rt6h, rt6l;
  __libmds_binary32_t rt7;
  __libmds_binary32_t rh, rl;
  __libmds_binary32_t q;
  __libmds_binary32_t pt1h, pt1l;
  __libmds_binary32_t pt2h, pt2l;
  __libmds_binary32_t ph, pl;
  __libmds_binary32_t th, tl;
  __libmds_binary32_t qh, ql;
  __libmds_binary32_t zh, zl;
  __libmds_binary32_t wh, wl;
  __libmds_int32_t n1, n2;
  __libmds_binary32_t s1, s2;
  __libmds_binary32_t uh, ul;
  
  /* Handle Inf and NaN */
  if ((!(xh == xh)) ||
      (!(xl == xl)) ||
      (!((xh + xl) == (xh + xl))) ||
      ((xh + xl) > (__LIBMDS_EXPDS_OMEGA)) ||
      ((xh + xl) < (-(__LIBMDS_EXPDS_OMEGA)))) {
    /* NaN */
    if ((!(xh == xh)) ||
	(!(xl == xl)) ||
	(!((xh + xl) == (xh + xl)))) {
      /* Return quietized NaN */
      resh = 1.0f + (xh + xl);
      resl = resh;
      *yh = resh;
      *yl = resl;
      return;
    }
    /* +Inf */
    if ((xh + xl) > (__LIBMDS_EXPDS_OMEGA)) {
      /* Return +Inf */
      resh = xh + xl;
      resl = resh;
      *yh = resh;
      *yl = resl;
      return;
    }
    /* -Inf, Return +0.0 */
    resh = 0.0f;
    resh = resh * resh;
    resl = resh;
    *yh = resh;
    *yl = resl;
    return;
  }

  /* Check overflow */
  if ((xh > (__LIBMDS_EXPDS_OVERFLOW_BOUND_HI)) ||
      ((xh == (__LIBMDS_EXPDS_OVERFLOW_BOUND_HI)) &&
       (xl > (__LIBMDS_EXPDS_OVERFLOW_BOUND_LO)))) {
    /* Sure overflow. Return +Inf */
    resh = (__LIBMDS_EXPDS_OMEGA);
    resh = resh * resh;
    resl = resh;
    *yh = resh;
    *yl = resl;
    return;
  }
  
  /* Check complete underflow */
  if ((xh < (__LIBMDS_EXPDS_COMPLETE_UNDERFLOW_BOUND_HI)) ||
      ((xh == (__LIBMDS_EXPDS_COMPLETE_UNDERFLOW_BOUND_HI)) &&
       (xl < (__LIBMDS_EXPDS_COMPLETE_UNDERFLOW_BOUND_LO)))) {
    /* Sure complete underflow. Return +0.0 */
    resh = 0.0f;
    resh = resh * resh;
    resl = resh;
    *yh = resh;
    *yl = resl;
    return;
  }

  /* Input x = xh + xl is such that exp(x) rounds to a finite non-zero
     result

     Compute 

     k = nearestint(round(xh * binary32(2^8 * 1/log(2))))
  
     with the shifter trick.
   
  */
  sxh = xh * (__LIBMDS_EXPDS_SCALED_RCPR_LOG_TWO);
  ssxh = sxh + (__LIBMDS_EXPDS_SHIFTER);
  k = ssxh - (__LIBMDS_EXPDS_SHIFTER);
  ssxhbits = __libmds_binary32_to_bits(ssxh);
  t1 = ((__libmds_uint32_t) ssxhbits) << 14;
  kint = (*((__libmds_int32_t *) &t1)) >> 14;

  /* Here we have

     kint = k = nearestint(round(xh * binary32(2^8 * 1/log(2))))

     We now compute 

     n = floor(kint * 2^-8) = kint >> 8

     and 

     idx = kint - (n * 2^8) = kint - (n << 8)
     
  */
  n = kint >> 8;
  idx = (size_t) (kint - (n << 8));
  
  /* Now we have

     exp(xh + xl) = 2^n * 2^(idx * 2^-8) * 2^-n * 2^(-idx * 2^-8) * e^(xh + xl)
                  = 2^n * 2^(idx * 2^-8) * 2^(-(n + idx * 2^-8)) * e^(xh + xl)
		  = 2^n * 2^(idx * 2^-8) * 2^(-(n + (kint - n * 2^8) * 2^-8)) * e^(xh + xl)
                  = 2^n * 2^(idx * 2^-8) * 2^(-(n + kint * 2^-8 -n)) * e^(xh + xl)
                  = 2^n * 2^(idx * 2^-8) * 2^(-2^-8 * k) * e^(xh + xl)
                  = 2^n * 2^(idx * 2^-8) * e^(-2^-8 * log(2) * k) * e^(xh + xl)
                  = 2^n * 2^(idx * 2^-8) * e^(xh - 2^-8 * log(2) * k + xl)

      where idx is bounded by 0 and 2^8 - 1 and
      
      where k is bounded by -38400 and 32768.

      We now proceed with computing a double-word approximation

      rh + rl ~= xh - 2^-8 * log(2) * k + xl.

      We store 2^-8 * log(2) on 6 binary32 words, with each having 8
      bits of accuracy and 16 trailing zeros. This way we can do
      piece-wise exact FP multiplies with k. That broken-up constant
      will give us 57.07 bits of accuracy.
      
      It can be shown that 

      |rh + rl| <= 2^(-9.44)

      and that

      |e^(rh + rl) / e^(xh - 2^-8 * log(2) * k + xl) - 1| <= 2^-46.0
      
  */
  l2k_0 = k * (__LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_0);
  l2k_1 = k * (__LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_1);
  l2k_2 = k * (__LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_2);
  l2k_3 = k * (__LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_3);
  l2k_4 = k * (__LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_4);
  l2k_5 = k * (__LIBMDS_EXPDS_M_TWO_8_LOG_TWO_CHUNK_5);

  rt1 = xh + l2k_0; /* Sterbenz */
  __libmds_add_2_11(&rt2h, &rt2l, rt1, l2k_1);
  __libmds_add_2_11(&rt3h, &rt3l, rt2h, l2k_2);
  __libmds_add_2_11(&rt4h, &rt4l, rt3h, l2k_3);
  __libmds_add_2_11(&rt5h, &rt5l, rt4h, l2k_4);
  __libmds_add_2_11(&rt6h, &rt6l, rt5h, l2k_5);
  rt7 = ((((rt6l + rt5l) + rt4l) + rt3l) + rt2l) + xl;
  __libmds_add_2_11(&rh, &rl, rt6h, rt7);

  /* Here, we need to compute
     
     exp(xh + xl) ~= 2^n * 2^(idx * 2^-8) * e^rh * e^rl

     where 

     |rh| <= 2^-9.441
     |rl| <= 2^-33.441

     When we replace e^rl by 1.0 + rl, we commit a relative error of
     2^-67.8.

     When we replace e^rh by a polynomial of degree 4 with all
     binary32 coefficients, we commit a relative error of 2^-56.0.

     We start by evaluating the polynomial for e^rh. This yields ph +
     pl.
     
  */
  q = rh * ((__LIBMDS_EXPDS_POLY_COEFF_3) + rh * (__LIBMDS_EXPDS_POLY_COEFF_4));
  __libmds_fast_add_2_11(&pt1h, &pt1l, (__LIBMDS_EXPDS_POLY_COEFF_2), q);
  __libmds_horner_2_112(&pt2h, &pt2l,
			(__LIBMDS_EXPDS_POLY_COEFF_1),
			rh,
			pt1h, pt1l);
  __libmds_horner_2_112(&ph, &pl,
			(__LIBMDS_EXPDS_POLY_COEFF_0),
			rh,
			pt2h, pt2l);

  /* Read in the table. This gives us th + tl */
  th = __expds_table_hi[idx];
  tl = __expds_table_lo[idx];

  /* Now we need to compute

     exp(xh + xl) ~= 2^n * (th + tl) * (ph + pl) * (1.0 + rl)

     We start by evaluating 

     zh + zl = (ph + pl) * (1.0 + rl) = (ph + pl) + (ph + pl) * rl

     and then continue with

     wh + wl = (th + tl) * (zh + zl)

  */
  __libmds_mul_2_12(&qh, &ql, rl, ph, pl);
  __libmds_add_2_22(&zh, &zl, ph, pl, qh, ql);
  __libmds_mul_2_22(&wh, &wl, th, tl, zh, zl);

  /* Here, we need to compute

     exp(xh + xl) ~= 2^n * (wh + wl)

     We start by computing

     n1 = floor(n / 2) = n >> 1
     n2 = n - n1

     and continue with constructing

     s1 = 2^n1 

     and

     s2 = 2^n2

  */
  n1 = n >> 1u;
  n2 = n - n1;

  s1 = __libmds_two_pow_normal(n1);
  s2 = __libmds_two_pow_normal(n2);

  /* We now need to compute 
     
     resh + resl = exp(xh + xl) ~= s1 * (s2 * (wh + wl))

     We perform the multiplications piecewise as s1 and s2 are finite
     normal integer powers of 2. The result may underflow, in which
     case nothing can really be done to get relative error bounds.

  */
  uh = s2 * wh;
  ul = s2 * wl;
  resh = s1 * uh;
  resl = s1 * ul;
  
  /* Write back and return */
  *yh = resh;
  *yl = resl;
  return;
}



