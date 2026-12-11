/* Copyright 2026

   by

   University of Texas at El Paso
   College of Engineering
   Department of Computer Science

   Contributor: Christoph Lauter

   Released under the MIT License; see LICENSE at the root of this
   repository.

*/

#include <gmp.h>
#include <mpfr.h>
#include "libmds.h"

static double expd(double x) {
  __libmds_binary32_t xh, xl;
  double xhd;
  double xld;
  __libmds_binary32_t yh, yl;
  double yhd, yld;
  double y;
  
  xh = (__libmds_binary32_t) x;
  xhd = (double) xh;
  xld = x - xhd; /* Sterbenz */
  xl = (__libmds_binary32_t) xld;
  
  expds(&yh, &yl, xh, xl);

  yhd = (double) yh;
  yld = (double) yl;
  
  y = yhd + yld;
  
  return y;
}

void mpfr_to_double(double *dh, mpfr_t op) {
  *dh = mpfr_get_d(op, GMP_RNDN);
}

void double_to_mpfr(mpfr_t rop, double dh) {
  mpfr_set_d(rop,dh,GMP_RNDN);
}

void f(mpfr_t y, mpfr_t x_mpfr) {
  double x;
  double yd;

  mpfr_to_double(&x, x_mpfr);     
  yd = expd(x);
  double_to_mpfr(y, yd);
}

