/* Copyright 2026

   by

   University of Texas at El Paso
   College of Engineering
   Department of Computer Science

   Contributor: Christoph Lauter

   Released under the MIT License; see LICENSE at the root of this
   repository.

*/

#ifndef LIBMDS_H
#define LIBMDS_H

typedef float __libmds_binary32_t;

void expds(__libmds_binary32_t * restrict, __libmds_binary32_t * restrict,
	   __libmds_binary32_t, __libmds_binary32_t);

void logds(__libmds_binary32_t * restrict, __libmds_binary32_t * restrict,
	   __libmds_binary32_t, __libmds_binary32_t);

#endif
