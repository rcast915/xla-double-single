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

#define __LIBMDS_LOGDS_OMEGA                       ((__libmds_binary32_t) (0x1.fffffep127f))
#define __LIBMDS_LOGDS_SQRT_TWO                    ((__libmds_binary32_t) (0x1.6a09e8p0f))
#define __LIBMDS_LOGDS_TWO_8                       ((__libmds_binary32_t) (0x1.0p8f))
#define __LIBMDS_LOGDS_MOD_SHIFTER                 ((__libmds_binary32_t) (0x1.7ffe96p23f))
#define __LIBMDS_LOGDS_CONV_OFFSET                 ((__libmds_int32_t) (0xff))
#define __LIBMDS_LOGDS_CONV_SHIFTER_BITS           ((__libmds_binary32_bits_t) (0x4b400000ull))
#define __LIBMDS_LOGDS_CONV_SHIFTER                ((__libmds_binary32_t) (0x1.8001fep23f))
#define __LIBMDS_LOGDS_LOG_TWO_HI                  ((__libmds_binary32_t) (0x1.62e4p-1f))
#define __LIBMDS_LOGDS_LOG_TWO_MI                  ((__libmds_binary32_t) (0x1.7f7cp-20f))
#define __LIBMDS_LOGDS_LOG_TWO_LO                  ((__libmds_binary32_t) (0x1.1cf8p-36f))
#define __LIBMDS_LOGDS_POLY_COEFF_1_HI             ((__libmds_binary32_t) (0x1p0f))
#define __LIBMDS_LOGDS_POLY_COEFF_1_LO             ((__libmds_binary32_t) (-0x1.8p-47f))
#define __LIBMDS_LOGDS_POLY_COEFF_2_HI             ((__libmds_binary32_t) (-0x1p-1f))
#define __LIBMDS_LOGDS_POLY_COEFF_2_LO             ((__libmds_binary32_t) (0x1.95ep-39f))
#define __LIBMDS_LOGDS_POLY_COEFF_3                ((__libmds_binary32_t) (0x1.555556p-2f))
#define __LIBMDS_LOGDS_POLY_COEFF_4                ((__libmds_binary32_t) (-0x1.000068p-2f))
#define __LIBMDS_LOGDS_POLY_COEFF_5                ((__libmds_binary32_t) (0x1.970e1cp-3f))

#include "log_table.h"

void logds(__libmds_binary32_t * restrict yh, __libmds_binary32_t * restrict yl,
	   __libmds_binary32_t xh, __libmds_binary32_t xl) {
  __libmds_binary32_t resh, resl;
  __libmds_int32_t E, F, F1, F2;
  __libmds_binary32_t s1, s2;
  __libmds_binary32_t uh, ul;
  __libmds_binary32_t zh, zl;
  __libmds_binary32_t h, sh;
  __libmds_binary32_bits_t shb;
  size_t i;
  __libmds_binary32_t w;
  __libmds_binary32_t wzh, wzl;
  __libmds_binary32_t rh, rl;
  __libmds_binary32_t th, tl;
  __libmds_binary32_bits_t seb;
  __libmds_binary32_t se, e;
  __libmds_binary32_t elrh, elrm, elrl; 
  __libmds_binary32_t telh, tell, telt;
  __libmds_binary32_t elh, ell;
  __libmds_binary32_t ph, pl;
  __libmds_binary32_t gh, gl;
  __libmds_binary32_t q4h, q4l;
  __libmds_binary32_t q3h, q3l;
  __libmds_binary32_t q2h, q2l;
  __libmds_binary32_t q1h, q1l;
  
  /* Handle Inf and NaN */
  if ((!(xh == xh)) ||
      (!(xl == xl)) ||
      (!((xh + xl) == (xh + xl))) ||
      ((xh + xl) > (__LIBMDS_LOGDS_OMEGA)) ||
      ((xh + xl) < (-(__LIBMDS_LOGDS_OMEGA)))) {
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
    if ((xh + xl) > (__LIBMDS_LOGDS_OMEGA)) {
      /* Return +Inf */
      resh = xh + xl;
      resl = resh;
      *yh = resh;
      *yl = resl;
      return;
    }
    /* -Inf, Return fresh qNaN, raise invalid */
    resh = 0.0f;
    resh = resh / resh;
    resl = resh;
    *yh = resh;
    *yl = resl;
    return;
  }

  /* Handle negative input */
  if (xh < 0.0f) {
    /* Return fresh qNaN, raise invalid */
    resh = 0.0f;
    resh = resh / resh;
    resl = resh;
    *yh = resh;
    *yl = resl;
    return;
  }
  
  /* Handle zero in input */
  if (xh == 0.0f) {
    /* Return -inf, raise div-by-zero */
    resh = 1.0f;
    resl = 0.0f;
    resl = resl * resl;
    resh = resh / resl;
    *yh = resh;
    *yl = resl;
    return;
  }

  /* Here the input is finite and positive 

     Compute 

     E = floor(log2(xh))

     Caution: xh can be subnormal

  */
  E = __libmds_logb_finite_non_zero(xh);

  /* Now compute 

     F = -E
     F1 = floor(F / 2) = F >> 1
     F2 = F - F1

     as well as

     s1 = 2^F1
     s2 = 2^F2

     Clearly, s1 and s2 are normal integer powers of 2.

  */
  F = -E;
  F1 = F >> 1u;
  F2 = F - F1;
  s1 = __libmds_two_pow_normal(F1);
  s2 = __libmds_two_pow_normal(F2);

  /* Now compute 

     uh = s2 * xh
     ul = s2 * xl

     and 

     zh = s1 * uh
     zl = s1 * ul

     As a result, we will have

     log(xh + xl) = log(2^E * (zh + zl))

     with 1 <= zh < 2.

  */
  uh = s2 * xh;
  ul = s2 * xl;
  zh = s1 * uh;
  zl = s1 * ul;

  /* Now, if zh >= sqrt(2), modify 
     zh, zl and E, so that we eventually get

     log(xh + xl) = log(2^E * (zh + zl))

     with sqrt(2)/2 < zh < sqrt(2).
     
  */
  if (zh >= (__LIBMDS_LOGDS_SQRT_TWO)) {
    zh *= 0.5f;
    zl *= 0.5f;
    E++;
  }

  /* Now compute 

     i = nearestint(2^8 * zh) - nearestint(2^8 * round(sqrt(2)/2,SG,RU))

     For sqrt(2)/2 < zh < sqrt(2), we get 

     0 <= i <= 181.

  */
  h = (__LIBMDS_LOGDS_TWO_8) * zh;
  sh = h + (__LIBMDS_LOGDS_MOD_SHIFTER);
  shb = __libmds_binary32_to_bits(sh);
  i = (size_t) (shb & ((__libmds_binary32_bits_t) 0xff));
  
  /* Now read in a table, index by i,

     w(i) = round(1/(2^-8 * (i + nearestint(2^8 * round(sqrt(2)/2,SG,RU)))),SG,RN)

     This means that 

     w(zh) ~= 1/zh

     Thus

     w * zh ~= 1

     and 

     log(xh + zl) = log(2^E * (zh + zl)) 
                  = E * log(2) + log(zh + zl) 
		  = E * log(2) + log(1/w * (w * (zh + zl)))
		  = E * log(2) + log(1/w) + log(1 + (w * (zh + zl)))
                  = E * log(2) + (-log(w)) + log(rh + rl)

     with 

     rh + rl = w * (zh + zl) - 1.0

     where it can be shown that rh + rl is bounded as

     |rh + rl| <= 2^-8.496.

  */
  w = __logds_table_rcpr_z[i];
  __libmds_mul_2_12(&wzh, &wzl, w, zh, zl);
  __libmds_add_2_12(&rh, &rl, (-1.0f), wzh, wzl);

  /* Here, we need to compute

     log(xh + xl) ~= E * log(2) + (th + tl) + (ph + pl)

     where

     th + tl ~= -log(w),
     read from a table

     and

     ph + pl ~= log(rh + rl),
     approximated with a polynomial

     We start by reading th + tl from a table.

  */
  th = __logds_table_m_log_w_hi[i];
  tl = __logds_table_m_log_w_lo[i];

  /* We now continue by computing 

     E * log(2),

     loading log(2) on three binary32 values with each 9 trailing
     zeros, multiplying in a piecewise manner and then normalizing.

     Before we can start to multiply, we need to convert E from an
     integer to floating-point.

     We have

     -150 <= E <= 128.

     We use a modified shifter trick.

  */
  seb = ((__libmds_binary32_bits_t) (E +
				     ((__libmds_int32_t) (__LIBMDS_LOGDS_CONV_OFFSET))))
    | ((__libmds_binary32_bits_t) (__LIBMDS_LOGDS_CONV_SHIFTER_BITS));
  se = __libmds_binary32_from_bits(seb);
  e = se - (__LIBMDS_LOGDS_CONV_SHIFTER);

  elrh = e * (__LIBMDS_LOGDS_LOG_TWO_HI);
  elrm = e * (__LIBMDS_LOGDS_LOG_TWO_MI);
  elrl = e * (__LIBMDS_LOGDS_LOG_TWO_LO);

  __libmds_fast_add_2_11(&telh, &tell, elrh, elrm);
  telt = tell + elrl;
  __libmds_fast_add_2_11(&elh, &ell, telh, telt);

  /* Here, we have to evaluate

     log(xh + xl) ~= (elh + ell) + (th + tl) + (ph + pl)

     where

     ph + pl ~= p(rh + rl)

     with 

     p(x) approximating log(1 + x)

     still needs evaluating.

     We now proceed with the evaluation of the polynomial p.

     The polynomial has degree 5. Its constant term is zero. The
     polynomial has 2 double-single coefficients for degrees 1 and 2
     and binary32 coefficients for the other degrees 3 through 5. We
     perform all the Horner steps in double-single, with a
     double-single rh + rl.

     The relative approximation error is bounded by 2^-46.375.

  */
  
  __libmds_horner_2_121(&q4h, &q4l,
			(__LIBMDS_LOGDS_POLY_COEFF_4),
			rh, rl,
			(__LIBMDS_LOGDS_POLY_COEFF_5));  
  __libmds_horner_2_122(&q3h, &q3l,
			(__LIBMDS_LOGDS_POLY_COEFF_3),
			rh, rl,
			q4h, q4l);  
  __libmds_horner_2_222(&q2h, &q2l,
			(__LIBMDS_LOGDS_POLY_COEFF_2_HI),
			(__LIBMDS_LOGDS_POLY_COEFF_2_LO),
			rh, rl,
			q3h, q3l);
  __libmds_horner_2_222(&q1h, &q1l,
			(__LIBMDS_LOGDS_POLY_COEFF_1_HI),
			(__LIBMDS_LOGDS_POLY_COEFF_1_LO),
			rh, rl,
			q2h, q2l);
  __libmds_mul_2_22(&ph, &pl, rh, rl, q1h, q1l);
  
  /* Here, we still need to compute

     log(xh + xl) ~= (elh + ell) + (th + tl) + (ph + pl)

     which we perform as

     gh + gl ~= (th + tl) + (ph + pl) 

     and

     resh + resl ~= (elh + ell) + (gh + gl).

     We are sure that no catastrophic cancellations are possible in
     the two addition steps.

  */
  __libmds_add_2_22(&gh, &gl, th, tl, ph, pl);
  __libmds_add_2_22(&resh, &resl, elh, ell, gh, gl);

  /* Write back and return */
  *yh = resh;
  *yl = resl;
  return;
}


