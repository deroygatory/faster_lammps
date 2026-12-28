// clang-format off
/* -*- c++ -*- -------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

// AVX-512 building blocks for compilers that do not vectorize loops with a
// cutoff test and scattered force updates (GCC, Clang).  No SVML needed.

#ifndef LMP_INTEL_GNU_AVX512_H
#define LMP_INTEL_GNU_AVX512_H

#include "intel_preprocess.h"
#include "lmptype.h"

#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

namespace ip_gnu {

using LAMMPS_NS::bigint;

// true for the precision mode with hand-written kernels

template <class flt_t, class acc_t> constexpr bool have_avx512()
{
#ifdef LMP_INTEL_GNU_AVX512
  return std::is_same<flt_t, float>::value && std::is_same<acc_t, double>::value;
#else
  return false;
#endif
}

// Per-thread arrays with nval doubles per atom: every thread clears its own array only in the
// chunks of atoms its part of the neighbor list touches, and only those chunks are summed.

class ThreadChunks {
  static constexpr int SHIFT = 6;
  int nthreads = 0, nall = 0, nchunk = 0, stride = 0;
  std::vector<unsigned char> used;

 public:
  // to be called outside of the parallel region after each neighbor list build

  void setup(int nthreads_in, int nall_in)
  {
    nthreads = nthreads_in;
    nall = nall_in;
    nchunk = ((nall - 1) >> SHIFT) + 1;
    stride = (nchunk + 63) & ~63;
    used.assign((size_t) stride * nthreads, 0);
  }

  bool valid(int nthreads_in, int nall_in) const
  {
    return (nthreads == nthreads_in) && (nall == nall_in);
  }

  void mark(int tid, int iifrom, int iito, const int *ilist, const int *numneigh,
            const int *const *firstneigh)
  {
    unsigned char *const flag = used.data() + (size_t) tid * stride;
    for (int ii = iifrom; ii < iito; ii++) {
      const int i = ilist[ii];
      const int *const jlist = firstneigh[i];
      flag[i >> SHIFT] = 1;
      for (int jj = 0; jj < numneigh[i]; jj++) flag[(jlist[jj] & NEIGHMASK) >> SHIFT] = 1;
    }
  }

  void clear(int tid, double *a, int nval) const
  {
    const unsigned char *const flag = used.data() + (size_t) tid * stride;
    for (int c = 0; c < nchunk; c++)
      if (flag[c]) memset(a + first(c, nval), 0, (first(c + 1, nval) - first(c, nval)) * sizeof(double));
  }

  // atoms that thread tid sums up

  void range(int tid, int &from, int &to) const
  {
    from = first((bigint) nchunk * tid / nthreads, 1);
    to = first((bigint) nchunk * (tid + 1) / nthreads, 1);
  }

  // sum the arrays of all threads, which are offset doubles apart, to the first one.
  // all threads must be done with their arrays

  void reduce(int tid, double *a, size_t offset, int nval) const
  {
    const int cto = (bigint) nchunk * (tid + 1) / nthreads;
    for (int c = (bigint) nchunk * tid / nthreads; c < cto; c++) {
      const size_t lo = first(c, nval), hi = first(c + 1, nval);
      if (!used[c]) memset(a + lo, 0, (hi - lo) * sizeof(double));
      for (int t = 1; t < nthreads; t++) {
        if (!used[(size_t) t * stride + c]) continue;
        const double *const b = a + t * offset;
        for (size_t n = lo; n < hi; n++) a[n] += b[n];
      }
    }
  }

 private:
  size_t first(int c, int nval) const { return (size_t) MIN(c << SHIFT, nall) * nval; }
};

}    // namespace ip_gnu

#ifdef LMP_INTEL_GNU_AVX512

#include <immintrin.h>

namespace ip_gnu {

// load the {x,y,z,w} records of 16 atoms and transpose them to 4 vectors
static inline void load_xyzw(const float *base, const int *j, __m512 &x, __m512 &y,
                             __m512 &z, __m512 &w)
{
  __m512 r[4];
  for (int k = 0; k < 4; k++) {
    __m512 t = _mm512_castps128_ps512(_mm_loadu_ps(base + 4 * (size_t) j[k]));
    t = _mm512_mask_broadcast_f32x4(t, 0x00F0, _mm_loadu_ps(base + 4 * (size_t) j[k + 4]));
    t = _mm512_mask_broadcast_f32x4(t, 0x0F00, _mm_loadu_ps(base + 4 * (size_t) j[k + 8]));
    r[k] = _mm512_mask_broadcast_f32x4(t, 0xF000, _mm_loadu_ps(base + 4 * (size_t) j[k + 12]));
  }
  const __m512 a = _mm512_unpacklo_ps(r[0], r[1]), b = _mm512_unpackhi_ps(r[0], r[1]);
  const __m512 c = _mm512_unpacklo_ps(r[2], r[3]), d = _mm512_unpackhi_ps(r[2], r[3]);
  x = _mm512_shuffle_ps(a, c, 0x44);
  y = _mm512_shuffle_ps(a, c, 0xEE);
  z = _mm512_shuffle_ps(b, d, 0x44);
  w = _mm512_shuffle_ps(b, d, 0xEE);
}

// subtract {fx,fy,fz,fw} of 8 atoms from their {x,y,z,w} records.
// all 8 indices must be different or have a zero contribution
static inline void sub_force(double *base, const int *j, __m512d fx, __m512d fy,
                             __m512d fz, __m512d fw)
{
  const __m512d a = _mm512_unpacklo_pd(fx, fy), b = _mm512_unpackhi_pd(fx, fy);
  const __m512d c = _mm512_unpacklo_pd(fz, fw), d = _mm512_unpackhi_pd(fz, fw);
  const __m512d e = _mm512_shuffle_f64x2(a, c, 0x44), f = _mm512_shuffle_f64x2(b, d, 0x44);
  const __m512d g = _mm512_shuffle_f64x2(a, c, 0xEE), h = _mm512_shuffle_f64x2(b, d, 0xEE);
  const __m512d r[4] = {_mm512_shuffle_f64x2(e, e, 0xD8), _mm512_shuffle_f64x2(f, f, 0xD8),
                        _mm512_shuffle_f64x2(g, g, 0xD8), _mm512_shuffle_f64x2(h, h, 0xD8)};
  for (int k = 0; k < 8; k++) {
    // atoms 0,2 are in e, 1,3 in f, 4,6 in g, 5,7 in h; low half first
    const __m512d &v = r[(k & 1) + (k >> 2) * 2];
    const __m256d u = (k & 2) ? _mm512_extractf64x4_pd(v, 1) : _mm512_castpd512_pd256(v);
    double *p = base + 4 * (size_t) j[k];
    _mm256_storeu_pd(p, _mm256_sub_pd(_mm256_loadu_pd(p), u));
  }
}

// append the selected entries of v to list; writes a full vector, returns the new length
static inline int append(int *list, int n, __mmask16 m, __m512i v)
{
  _mm512_storeu_si512(list + n, _mm512_maskz_compress_epi32(m, v));
  return n + _mm_popcnt_u32(m);
}

// load a parameter for 16 type indices from rows of nfield floats per type.
// table holds the same row as 16 types per field, or is null if there are more types

static inline __m512 type_lookup(const float *row, int nfield, int field, const float *table,
                                 __m512i type)
{
  if (table) return _mm512_permutexvar_ps(type, _mm512_load_ps(table + 16 * field));
  const __m512i idx = _mm512_mullo_epi32(type, _mm512_set1_epi32(nfield));
  return _mm512_mask_i32gather_ps(_mm512_setzero_ps(), 0xFFFF, idx, row + field, 4);
}

// lanes that are in use when n entries are left

static inline __mmask16 tail_mask(int n)
{
  return (n >= 16) ? 0xFFFF : (__mmask16) ((1u << n) - 1);
}

// add 16 floats to 8 doubles

static inline __m512d add_ps_pd(__m512d sum, __m512 v)
{
  return _mm512_add_pd(sum, _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(v)),
                                          _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1))));
}

// add {x,y,z,0} in single precision to an atom record in double precision

static inline void add_record(double *f, __m128 v)
{
  _mm256_storeu_pd(f, _mm256_add_pd(_mm256_loadu_pd(f), _mm256_cvtps_pd(v)));
}

// The pairs inside the cutoff of several atoms i, packed densely: the force loop then has
// no cutoff test and no remainder per atom, and the scatter to atoms j is a loop of its own.

struct PairBlock {
  static constexpr int NPAIR = 512, NROW = 128, NMAX = NPAIR + 16;
  alignas(64) float x[NMAX], y[NMAX], z[NMAX];    // xj - xi, overwritten with the force on atom j
  alignas(64) float r[NMAX];                      // squared distance
  alignas(64) float par[5][NMAX];                 // per-pair parameters of the pair style
  alignas(64) float rec[4 * NMAX];                // force on atom j as {x,y,z,0}
  alignas(64) double d[2][NMAX];                  // per-pair results in double precision
  alignas(64) int j[NMAX];
  int n, nrow;
  int row[NROW], start[NROW + 1];

  void clear() { n = nrow = 0; }
  bool full(int nmore) const { return (n + nmore > NPAIR) || (nrow == NROW); }

  void begin_row(int i)
  {
    row[nrow] = i;
    start[nrow] = n;
  }

  void end_row() { start[++nrow] = n; }

  // set the force on atoms j of pairs k to k+15

  void set_force(int k, __m512 fx, __m512 fy, __m512 fz)
  {
    _mm512_store_ps(x + k, fx);
    _mm512_store_ps(y + k, fy);
    _mm512_store_ps(z + k, fz);
    const __m512 a = _mm512_unpacklo_ps(fx, fy), b = _mm512_unpackhi_ps(fx, fy);
    float *r = rec + 4 * k;
    _mm512_store_ps(r, _mm512_maskz_shuffle_ps(0x7777, a, fz, _MM_SHUFFLE(3, 0, 1, 0)));
    _mm512_store_ps(r + 16, _mm512_maskz_shuffle_ps(0x7777, a, fz, _MM_SHUFFLE(3, 1, 3, 2)));
    _mm512_store_ps(r + 32, _mm512_maskz_shuffle_ps(0x7777, b, fz, _MM_SHUFFLE(3, 2, 1, 0)));
    _mm512_store_ps(r + 48, _mm512_maskz_shuffle_ps(0x7777, b, fz, _MM_SHUFFLE(3, 3, 3, 2)));
  }

  // add the forces on atoms j

  void add_to_j(double *f, const int *jlist) const
  {
    int k = 0;
    for (; k + 16 <= n; k += 16) {
#pragma GCC unroll 16
      for (int m = 0; m < 16; m++)
        add_record(f + 4 * (size_t) jlist[k + m], _mm_load_ps(rec + 4 * k + 16 * (m & 3) + (m & 12)));
    }
    for (int m = 0; k + m < n; m++)
      add_record(f + 4 * (size_t) jlist[k + m], _mm_load_ps(rec + 4 * k + 16 * (m & 3) + (m & 12)));
  }

  // add the opposite forces to atoms i

  void add_to_i(double *f) const
  {
    for (int m = 0; m < nrow; m++) {
      __m512 sx = _mm512_setzero_ps(), sy = sx, sz = sx;
      for (int k = start[m]; k < start[m + 1]; k += 16) {
        const __mmask16 mask = tail_mask(start[m + 1] - k);
        sx = _mm512_mask_sub_ps(sx, mask, sx, _mm512_loadu_ps(x + k));
        sy = _mm512_mask_sub_ps(sy, mask, sy, _mm512_loadu_ps(y + k));
        sz = _mm512_mask_sub_ps(sz, mask, sz, _mm512_loadu_ps(z + k));
      }
      // transpose and add the 16 partial sums, the last 4 in double precision
      const __m512 zero = _mm512_setzero_ps();
      const __m512 a = _mm512_add_ps(_mm512_unpacklo_ps(sx, sz), _mm512_unpackhi_ps(sx, sz));
      const __m512 b = _mm512_add_ps(_mm512_unpacklo_ps(sy, zero), _mm512_unpackhi_ps(sy, zero));
      const __m512 c = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
      const __m512d d = add_ps_pd(_mm512_setzero_pd(), c);
      const __m256d e = _mm256_add_pd(_mm512_castpd512_pd256(d), _mm512_extractf64x4_pd(d, 1));
      double *fi = f + 4 * (size_t) row[m];
      _mm256_storeu_pd(fi, _mm256_add_pd(_mm256_loadu_pd(fi), e));
    }
  }
};

// load_xyzw() for entries of a neighbor list, which carry flags in the highest bits.
// masking in scalar registers is faster than reloading the indices from a masked vector
static inline void load_xyzw_list(const float *base, const int *jlist, __m512 &x, __m512 &y,
                                  __m512 &z, __m512 &w)
{
  __m512 r[4];
  for (int k = 0; k < 4; k++) {
    const auto atom = [&](int n) {
      return _mm_loadu_ps(base + 4 * (size_t) (jlist[n] & NEIGHMASK));
    };
    __m512 t = _mm512_castps128_ps512(atom(k));
    t = _mm512_mask_broadcast_f32x4(t, 0x00F0, atom(k + 4));
    t = _mm512_mask_broadcast_f32x4(t, 0x0F00, atom(k + 8));
    r[k] = _mm512_mask_broadcast_f32x4(t, 0xF000, atom(k + 12));
  }
  const __m512 a = _mm512_unpacklo_ps(r[0], r[1]), b = _mm512_unpackhi_ps(r[0], r[1]);
  const __m512 c = _mm512_unpacklo_ps(r[2], r[3]), d = _mm512_unpackhi_ps(r[2], r[3]);
  x = _mm512_shuffle_ps(a, c, 0x44);
  y = _mm512_shuffle_ps(a, c, 0xEE);
  z = _mm512_shuffle_ps(b, d, 0x44);
  w = _mm512_shuffle_ps(b, d, 0xEE);
}

// load 16 records {a,b} of two floats
static inline void load_pair(const float *base, __m512i idx, __m512 &a, __m512 &b)
{
  const __m512 lo = _mm512_castpd_ps(_mm512_i32gather_pd(_mm512_castsi512_si256(idx), base, 8));
  const __m512 hi =
      _mm512_castpd_ps(_mm512_i32gather_pd(_mm512_extracti32x8_epi32(idx, 1), base, 8));
  const __m512i even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  a = _mm512_permutex2var_ps(lo, even, hi);
  b = _mm512_permutex2var_ps(lo, _mm512_or_si512(even, _mm512_set1_epi32(1)), hi);
}

// subtract {fx,fy,fz} of 16 neighbor list entries from their double {x,y,z,w} records.
// entries k and k+4 (k = 0-3, 8-11) must be different atoms or both have a zero contribution
static inline void sub_force_list(double *base, const int *jlist, __m512 fx, __m512 fy, __m512 fz)
{
  const __m512 zero = _mm512_setzero_ps();
  const __m512 a = _mm512_unpacklo_ps(fx, fy), b = _mm512_unpackhi_ps(fx, fy);
  const __m512 c = _mm512_unpacklo_ps(fz, zero), d = _mm512_unpackhi_ps(fz, zero);
  const __m512 r[4] = {_mm512_shuffle_ps(a, c, 0x44), _mm512_shuffle_ps(a, c, 0xEE),
                       _mm512_shuffle_ps(b, d, 0x44), _mm512_shuffle_ps(b, d, 0xEE)};
  for (int n = 0; n < 8; n++) {
    const __m512 &s = r[n & 3];
    const __m256 v = (n < 4) ? _mm512_castps512_ps256(s) : _mm512_extractf32x8_ps(s, 1);
    const int *j = jlist + n + (n & 4);
    double *p = base + 4 * (size_t) (j[0] & NEIGHMASK);
    double *q = base + 4 * (size_t) (j[4] & NEIGHMASK);
    const __m512d old =
        _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(p)), _mm256_loadu_pd(q), 1);
    const __m512d f = _mm512_sub_pd(old, _mm512_cvtps_pd(v));
    _mm256_storeu_pd(p, _mm512_castpd512_pd256(f));
    _mm256_storeu_pd(q, _mm512_extractf64x4_pd(f, 1));
  }
}

// sum of all elements, in double precision
static inline double sum(__m512 v)
{
  return _mm512_reduce_add_pd(_mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(v)),
                                            _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1))));
}

// The part of the real-space Ewald sum that is smooth in r^2 as a piecewise polynomial:
//   force/r = qq * (s / r^3 - force(r^2)),  energy = qq * (s / r - energy(r^2))
// with the special bond factor s.  Excluded pairs (s = 0) need no extra code and lose no digits.
class EwaldPoly {
  static constexpr int NBIN = 32, NCOEF = 5;
  float scale, center[NBIN], cforce[NCOEF][NBIN], cenergy[NCOEF][NBIN];

  // erf(z)/z or (erf(z)/z - 2/sqrt(pi)*exp(-z*z))/(z*z) for t = z*z
  static double smooth(double t, bool energy)
  {
    const double c = 1.1283791670955126;
    if (t > 1.0) {
      const double e = std::erf(std::sqrt(t)) / std::sqrt(t);
      return energy ? e : (e - c * std::exp(-t)) / t;
    }
    double s = 0.0, p = energy ? c : 2.0 * c;
    for (int k = 0; k < 20; k++) {
      s += p / (2 * k + (energy ? 1 : 3));
      p *= -t / (k + 1);
    }
    return s;
  }

  static __m512 eval(const float (*c)[NBIN], __m512i bin, __m512 d)
  {
    __m512 s = lookup(c[NCOEF - 1], bin);
    for (int p = NCOEF - 2; p >= 0; p--) s = _mm512_fmadd_ps(s, d, lookup(c[p], bin));
    return s;
  }

  static __m512 lookup(const float *t, __m512i bin)
  {
    return _mm512_permutex2var_ps(_mm512_loadu_ps(t), bin, _mm512_loadu_ps(t + 16));
  }

 public:
  void setup(double g_ewald, double cutsq)
  {
    const double width = cutsq / (NBIN - 1);
    scale = 1.0 / width;
    for (int bin = 0; bin < NBIN; bin++) {
      center[bin] = bin * width;
      for (int energy = 0; energy < 2; energy++) {
        // interpolate at the Chebyshev nodes (Newton form), expand in powers of rsq - center
        double x[NCOEF], y[NCOEF], a[NCOEF] = {0.0};
        for (int m = 0; m < NCOEF; m++) {
          x[m] = 0.5 * width * std::cos((m + 0.5) * 3.14159265358979324 / NCOEF);
          y[m] = smooth(g_ewald * g_ewald * (center[bin] + x[m]), energy) *
              (energy ? g_ewald : g_ewald * g_ewald * g_ewald);
        }
        for (int p = 1; p < NCOEF; p++)
          for (int m = NCOEF - 1; m >= p; m--) y[m] = (y[m] - y[m - 1]) / (x[m] - x[m - p]);
        for (int m = NCOEF - 1; m >= 0; m--) {
          for (int p = NCOEF - 1; p > 0; p--) a[p] = a[p - 1] - x[m] * a[p];
          a[0] = y[m] - x[m] * a[0];
        }
        for (int p = 0; p < NCOEF; p++) (energy ? cenergy : cforce)[p][bin] = a[p];
      }
    }
  }

  template <bool EFLAG> inline void compute(__m512 rsq, __m512 &force, __m512 &energy) const
  {
    // adding 1.5*2^23 rounds to an integer and leaves it in the lowest bits
    const __m512i bin = _mm512_castps_si512(
        _mm512_fmadd_ps(rsq, _mm512_set1_ps(scale), _mm512_set1_ps(12582912.0f)));
    const __m512 d = _mm512_sub_ps(rsq, lookup(center, bin));
    force = eval(cforce, bin, d);
    if (EFLAG) energy = eval(cenergy, bin, d);
  }
};

}    // namespace ip_gnu

#endif
#endif
