// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing authors: W. Michael Brown (Intel)
------------------------------------------------------------------------- */

#include "pair_eam_intel.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "modify.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "suffix.h"

#include <cmath>
#include <cstring>
#include <memory>

using namespace LAMMPS_NS;

#define FC_PACKED1_T typename ForceConst<flt_t>::fc_packed1
#define FC_PACKED2_T typename ForceConst<flt_t>::fc_packed2

/* ---------------------------------------------------------------------- */

PairEAMIntel::PairEAMIntel(LAMMPS *lmp) : PairEAM(lmp)
{
  suffix_flag |= Suffix::INTEL;
  // parameters are copied to packed arrays in init_style(), fix adapt would not update them
  reinitflag = 0;
  fp_float = nullptr;
  xfp = nullptr;
  pair_cache = nullptr;
  maxcache = 0;
}

/* ---------------------------------------------------------------------- */

PairEAMIntel::~PairEAMIntel()
{
  memory->destroy(fp_float);
  memory->sfree(xfp);
  memory->sfree(pair_cache);
}

/* ---------------------------------------------------------------------- */

void PairEAMIntel::compute(int eflag, int vflag)
{
  if (fix->precision() == FixIntel::PREC_MODE_MIXED)
    compute<float,double>(eflag, vflag, fix->get_mixed_buffers(),
                          force_const_single);
  else if (fix->precision() == FixIntel::PREC_MODE_DOUBLE)
    compute<double,double>(eflag, vflag, fix->get_double_buffers(),
                           force_const_double);
  else
    compute<float,float>(eflag, vflag, fix->get_single_buffers(),
                         force_const_single);

  fix->balance_stamp();
  vflag_fdotr = 0;
}

/* ---------------------------------------------------------------------- */

template <class flt_t, class acc_t>
void PairEAMIntel::compute(int eflag, int vflag,
                           IntelBuffers<flt_t,acc_t> *buffers,
                           const ForceConst<flt_t> &fc)
{
  ev_init(eflag, vflag);
  if (vflag_atom)
    error->all(FLERR,"INTEL package does not support per-atom stress");
  if (vflag && !vflag_fdotr && force->newton_pair)
    error->all(FLERR,"INTEL package does not support pair_modify nofdotr "
               "with newton on");

  const int inum = list->inum;
  const int nthreads = comm->nthreads;
  const int ago = neighbor->ago;

  if (ago != 0 && fix->separate_buffers() == 0) {
    fix->start_watch(TIME_PACK);

    int packthreads;
    if (nthreads > INTEL_HTHREADS) packthreads = nthreads;
    else packthreads = 1;
    #if defined(_OPENMP)
    #pragma omp parallel if (packthreads > 1)
    #endif
    {
      int ifrom, ito, tid;
      IP_PRE_omp_range_id_align(ifrom, ito, tid, atom->nlocal + atom->nghost,
                                packthreads, sizeof(ATOM_T));
      buffers->thr_pack(ifrom,ito,ago);
    }
    fix->stop_watch(TIME_PACK);
  }

  int ovflag = 0;
  if (vflag_fdotr) ovflag = 2;
  else if (vflag) ovflag = 1;
  if (_onetype) {
    if (eflag) {
      if (force->newton_pair) {
        eval<1,1,1>(ovflag, buffers, fc, 0, inum);
      } else {
        eval<1,1,0>(ovflag, buffers, fc, 0, inum);
      }
    } else {
      if (force->newton_pair) {
        eval<1,0,1>(ovflag, buffers, fc, 0, inum);
      } else {
        eval<1,0,0>(ovflag, buffers, fc, 0, inum);
      }
    }
  } else {
    if (eflag) {
      if (force->newton_pair) {
        eval<0,1,1>(ovflag, buffers, fc, 0, inum);
      } else {
        eval<0,1,0>(ovflag, buffers, fc, 0, inum);
      }
    } else {
      if (force->newton_pair) {
        eval<0,0,1>(ovflag, buffers, fc, 0, inum);
      } else {
        eval<0,0,0>(ovflag, buffers, fc, 0, inum);
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

#ifdef LMP_INTEL_GNU_AVX512

// pairs inside the cutoff found by the density loop: index of atom j, derivatives of the density
// of j at i and of i at j, and for several atom types the first table row of the pair of types

namespace ip_gnu {
struct PairCache {
  int *j;
  float *drhoj, *drhoi;
  int *off;
};
}    // namespace ip_gnu

// inverse distance, table row, and fraction p inside of that row for 16 pairs

static inline __m512i spline_row(const __m512 rsq, const __mmask16 mask, const __m512 rdr,
                                 const __m512i maxrow, __m512 &rinv, __m512 &p)
{
  const __m512 one = _mm512_set1_ps(1.0f);
  rinv = _mm512_maskz_rsqrt14_ps(mask, rsq);
  rinv = _mm512_mul_ps(rinv, _mm512_fnmadd_ps(_mm512_mul_ps(rsq, rinv),
                                              _mm512_mul_ps(rinv, _mm512_set1_ps(0.5f)),
                                              _mm512_set1_ps(1.5f)));
  p = _mm512_fmadd_ps(_mm512_mul_ps(rsq, rinv), rdr, one);
  const __m512i m = _mm512_min_epi32(_mm512_cvttps_epi32(p), maxrow);
  p = _mm512_min_ps(_mm512_sub_ps(p, _mm512_cvtepi32_ps(m)), one);
  return m;
}

// value and derivative of the cubic a*p^3 + b*p^2 + c*p + d stored in 16 table rows

static inline void spline_eval(const float *table, const __m512i row, const __m512 p,
                               const __m512 rdr, __m512 &value, __m512 &deriv)
{
  alignas(64) int k[16];
  _mm512_store_si512(k, row);
  __m512 a, b, c, d;
  ip_gnu::load_xyzw(table, k, a, b, c, d);
  value = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_fmadd_ps(a, p, b), p, c), p, d);
  deriv = _mm512_fmadd_ps(_mm512_mul_ps(a, _mm512_set1_ps(3.0f)), p, _mm512_add_ps(b, b));
  deriv = _mm512_mul_ps(_mm512_fmadd_ps(deriv, p, c), rdr);
}

/* ----------------------------------------------------------------------
   mixed precision densities of the atoms in ilist[iifrom:iito]
   the pairs inside the cutoff are kept in cache for the force loop
------------------------------------------------------------------------- */

template <int ONETYPE, int NEWTON_PAIR>
static void density_avx512(const int iifrom, const int iito, const int *ilist,
                           const int *numneigh, const int *const *firstneigh, const float *x,
                           const float fcutsq, const float frdr, const int nr,
                           const float *rhor, const int istride, const int jstride,
                           double *rho, const ip_gnu::PairCache &cache, int *numpair)
{
  using namespace ip_gnu;

  const __m512 cutsq = _mm512_set1_ps(fcutsq);
  const __m512 rdr = _mm512_set1_ps(frdr);
  const __m512i maxrow = _mm512_set1_epi32(nr - 1);
  const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  bigint done = 0;

  std::unique_ptr<PairBlock> block(new PairBlock);
  PairBlock &b = *block;
  b.clear();

  const auto density_block = [&]() {
    const int *const jlist = cache.j + done;
    for (int k = 0; k < b.n; k += 16) {
      const __mmask16 mask = tail_mask(b.n - k);
      __m512 rinv, p, rhoj, rhoi, drhoj, drhoi;
      const __m512i m = spline_row(_mm512_maskz_load_ps(mask, b.r + k), mask, rdr, maxrow, rinv, p);
      if (ONETYPE) {
        spline_eval(rhor, m, p, rdr, rhoi, drhoj);
        rhoj = rhoi;
      } else {
        const __m512i joff = _mm512_maskz_loadu_epi32(mask, cache.off + done + k);
        const __m512i ioff = _mm512_maskz_load_epi32(mask, b.par[0] + k);
        spline_eval(rhor, _mm512_add_epi32(joff, m), p, rdr, rhoi, drhoj);
        spline_eval(rhor, _mm512_add_epi32(ioff, m), p, rdr, rhoj, drhoi);
        _mm512_storeu_ps(cache.drhoi + done + k, drhoi);
      }
      _mm512_storeu_ps(cache.drhoj + done + k, drhoj);
      _mm512_store_pd(b.d[0] + k, _mm512_cvtps_pd(_mm512_castps512_ps256(rhoi)));
      _mm512_store_pd(b.d[0] + k + 8, _mm512_cvtps_pd(_mm512_extractf32x8_ps(rhoi, 1)));
      if (NEWTON_PAIR && !ONETYPE) {
        _mm512_store_pd(b.d[1] + k, _mm512_cvtps_pd(_mm512_castps512_ps256(rhoj)));
        _mm512_store_pd(b.d[1] + k + 8, _mm512_cvtps_pd(_mm512_extractf32x8_ps(rhoj, 1)));
      }
    }
    if (NEWTON_PAIR) {
      const double *const d = ONETYPE ? b.d[0] : b.d[1];
      for (int k = 0; k < b.n; k++) rho[jlist[k]] += d[k];
    }
    for (int m = 0; m < b.nrow; m++) {
      __m512d sum = _mm512_setzero_pd();
      for (int k = b.start[m]; k < b.start[m + 1]; k += 8)
        sum = _mm512_mask_add_pd(sum, (__mmask8) tail_mask(b.start[m + 1] - k), sum,
                                 _mm512_loadu_pd(b.d[0] + k));
      rho[b.row[m]] += _mm512_reduce_add_pd(sum);
    }
    done += b.n;
    b.clear();
  };

  for (int ii = iifrom; ii < iito; ii++) {
    const int i = ilist[ii];
    const int *const jlist = firstneigh[i];
    const int jnum = numneigh[i];
    const float *const xi = x + 4 * (size_t) i;
    const __m512 xtmp = _mm512_set1_ps(xi[0]);
    const __m512 ytmp = _mm512_set1_ps(xi[1]);
    const __m512 ztmp = _mm512_set1_ps(xi[2]);
    int itype;
    memcpy(&itype, xi + 3, sizeof(int));
    if (!NEWTON_PAIR) rho[i] = 0.0;
    const bigint first = done + b.n;

    // collect the pairs inside the cutoff, long rows are split

    for (int jj = 0; jj < jnum; ) {
      const int jend = MIN(jnum, jj + PairBlock::NPAIR);
      if (b.full(jend - jj)) density_block();
      b.begin_row(i);
      for (; jj < jend; jj += 16) {
        const __mmask16 tail = tail_mask(jend - jj);
        const __m512i jv = _mm512_and_si512(_mm512_maskz_loadu_epi32(tail, jlist + jj),
                                            _mm512_set1_epi32(NEIGHMASK));
        alignas(64) int j[16];
        _mm512_store_si512(j, jv);
        __m512 delx, dely, delz, type;
        load_xyzw(x, j, delx, dely, delz, type);
        delx = _mm512_sub_ps(delx, xtmp);
        dely = _mm512_sub_ps(dely, ytmp);
        delz = _mm512_sub_ps(delz, ztmp);
        const __m512 rsq = _mm512_fmadd_ps(delz, delz, _mm512_fmadd_ps(dely, dely,
                                                                       _mm512_mul_ps(delx, delx)));
        const __mmask16 mask = _mm512_mask_cmp_ps_mask(tail, rsq, cutsq, _CMP_LT_OQ);
        const __m512i in = _mm512_maskz_compress_epi32(mask, iota);
        _mm512_storeu_ps(b.r + b.n, _mm512_permutexvar_ps(in, rsq));
        _mm512_storeu_si512(cache.j + done + b.n, _mm512_permutexvar_epi32(in, jv));
        if (!ONETYPE) {
          const __m512i jtype = _mm512_permutexvar_epi32(in, _mm512_castps_si512(type));
          const __m512i joff = _mm512_mullo_epi32(jtype, _mm512_set1_epi32(jstride));
          const __m512i ioff = _mm512_mullo_epi32(jtype, _mm512_set1_epi32(istride));
          _mm512_storeu_si512(cache.off + done + b.n,
                              _mm512_add_epi32(joff, _mm512_set1_epi32(itype * istride)));
          _mm512_storeu_si512(b.par[0] + b.n,
                              _mm512_add_epi32(ioff, _mm512_set1_epi32(itype * jstride)));
        }
        b.n += _mm_popcnt_u32(mask);
      }
      b.end_row();
    }
    numpair[ii] = done + b.n - first;
  }
  density_block();
}

/* ----------------------------------------------------------------------
   mixed precision forces of the atoms in ilist[iifrom:iito]
   xfp holds the position and derivative of the embedding energy of each atom
------------------------------------------------------------------------- */

template <int ONETYPE, int EFLAG, int NEWTON_PAIR>
static void force_avx512(const int vflag, const int iifrom, const int iito, const int *ilist,
                         const int *numpair, const float *xfp, const float frdr, const int nr,
                         const float *z2r, const float scale, double *f,
                         const ip_gnu::PairCache &cache, double &evdwl, double *virial)
{
  using namespace ip_gnu;

  const __m512 rdr = _mm512_set1_ps(frdr);
  const __m512 mscale = _mm512_set1_ps(-scale);
  const __m512i maxrow = _mm512_set1_epi32(nr - 1);
  __m512d esum = _mm512_setzero_pd();
  __m512d vsum[6] = {esum, esum, esum, esum, esum, esum};
  bigint done = 0;

  std::unique_ptr<PairBlock> block(new PairBlock);
  PairBlock &b = *block;
  b.clear();

  const auto force_block = [&]() {
    for (int k = 0; k < b.n; k += 16) {
      const __mmask16 mask = tail_mask(b.n - k);
      alignas(64) int j[16];
      _mm512_store_si512(j, _mm512_maskz_loadu_epi32(mask, cache.j + done + k));
      __m512 delx, dely, delz, fpj;
      load_xyzw(xfp, j, delx, dely, delz, fpj);
      delx = _mm512_maskz_sub_ps(mask, delx, _mm512_load_ps(b.par[0] + k));
      dely = _mm512_maskz_sub_ps(mask, dely, _mm512_load_ps(b.par[1] + k));
      delz = _mm512_maskz_sub_ps(mask, delz, _mm512_load_ps(b.par[2] + k));
      const __m512 fpi = _mm512_maskz_load_ps(mask, b.par[3] + k);
      const __m512 rsq = _mm512_fmadd_ps(delz, delz, _mm512_fmadd_ps(dely, dely,
                                                                     _mm512_mul_ps(delx, delx)));
      __m512 rinv, p, z2, z2p;
      __m512i m = spline_row(rsq, mask, rdr, maxrow, rinv, p);
      const __m512 drhoj = _mm512_maskz_loadu_ps(mask, cache.drhoj + done + k);
      __m512 drhoi = drhoj;
      if (!ONETYPE) {
        drhoi = _mm512_maskz_loadu_ps(mask, cache.drhoi + done + k);
        m = _mm512_add_epi32(m, _mm512_maskz_loadu_epi32(mask, cache.off + done + k));
      }

      // the value coefficients are the second half of rows with 8 entries
      spline_eval(z2r + 3, _mm512_add_epi32(m, m), p, rdr, z2, z2p);

      // lanes past the last pair read table rows that are not set for several atom types
      const __m512 phi = _mm512_maskz_mul_ps(mask, z2, rinv);
      const __m512 phip = _mm512_mul_ps(_mm512_sub_ps(z2p, phi), rinv);
      const __m512 psip = _mm512_fmadd_ps(fpi, drhoj, _mm512_fmadd_ps(fpj, drhoi, phip));
      const __m512 fpair = _mm512_maskz_mul_ps(mask, _mm512_mul_ps(mscale, psip), rinv);
      const __m512 fx = _mm512_mul_ps(fpair, delx);
      const __m512 fy = _mm512_mul_ps(fpair, dely);
      const __m512 fz = _mm512_mul_ps(fpair, delz);
      b.set_force(k, fx, fy, fz);

      if (EFLAG) esum = add_ps_pd(esum, phi);
      if (!NEWTON_PAIR && vflag) {
        vsum[0] = add_ps_pd(vsum[0], _mm512_mul_ps(delx, fx));
        vsum[1] = add_ps_pd(vsum[1], _mm512_mul_ps(dely, fy));
        vsum[2] = add_ps_pd(vsum[2], _mm512_mul_ps(delz, fz));
        vsum[3] = add_ps_pd(vsum[3], _mm512_mul_ps(delx, fy));
        vsum[4] = add_ps_pd(vsum[4], _mm512_mul_ps(delx, fz));
        vsum[5] = add_ps_pd(vsum[5], _mm512_mul_ps(dely, fz));
      }
    }
    if (NEWTON_PAIR) b.add_to_j(f, cache.j + done);
    b.add_to_i(f);
    done += b.n;
    b.clear();
  };

  for (int ii = iifrom; ii < iito; ii++) {
    const int i = ilist[ii];
    const float *const xi = xfp + 4 * (size_t) i;
    if (!NEWTON_PAIR) _mm256_storeu_pd(f + 4 * (size_t) i, _mm256_setzero_pd());
    for (int jj = 0; jj < numpair[ii]; ) {
      const int num = MIN(numpair[ii] - jj, PairBlock::NPAIR);
      if (b.full(num)) force_block();
      b.begin_row(i);
      for (int k = 0; k < 4; k++) {
        const __m512 v = _mm512_set1_ps(xi[k]);
        for (int n = 0; n < num; n += 16) _mm512_storeu_ps(b.par[k] + b.n + n, v);
      }
      b.n += num;
      jj += num;
      b.end_row();
    }
  }
  force_block();

  if (EFLAG) evdwl += scale * _mm512_reduce_add_pd(esum);
  if (!NEWTON_PAIR && vflag)
    for (int k = 0; k < 6; k++) virial[k] += _mm512_reduce_add_pd(vsum[k]);
}

#endif

/* ---------------------------------------------------------------------- */

template <int ONETYPE, int EFLAG, int NEWTON_PAIR, class flt_t, class acc_t>
void PairEAMIntel::eval(const int vflag,
                        IntelBuffers<flt_t,acc_t> *buffers,
                        const ForceConst<flt_t> &fc,
                        const int astart, const int aend)
{
  const int inum = aend - astart;
  if (inum == 0) return;

  flt_t *fp_f;
  if (atom->nmax > nmax) {
    memory->destroy(rho);
    memory->destroy(fp);
    nmax = atom->nmax;
    IP_PRE_edge_align(nmax, sizeof(acc_t));
    if (NEWTON_PAIR)
      memory->create(rho,nmax*comm->nthreads,"pair:rho");
    else
      memory->create(rho,nmax,"pair:rho");
    memory->create(fp,nmax,"pair:fp");
    // Use single precision allocation for single/mixed mode
    // Keep double version for single and swap_eam
    if (sizeof(flt_t)==sizeof(float)) {
      memory->destroy(fp_float);
      memory->create(fp_float,nmax,"pair::fp_float");
      memory->sfree(xfp);
      xfp = (float *) memory->smalloc((bigint) nmax * 4 * sizeof(float), "pair:xfp");
    }
  }
  if (sizeof(flt_t)==sizeof(float))
    fp_f = (flt_t *)fp_float;
  else
    fp_f = (flt_t *)fp;


  int nlocal, nall, minlocal;
  fix->get_buffern(nlocal, nall, minlocal);

  ATOM_T * _noalias const x = buffers->get_x();

  const int * _noalias const ilist = list->ilist;
  const int * _noalias const numneigh = list->numneigh;
  const int ** _noalias const firstneigh = (const int **)list->firstneigh;  // NOLINT
  const FC_PACKED1_T * _noalias const rhor_spline_f = fc.rhor_spline_f;
  const FC_PACKED1_T * _noalias const rhor_spline_e = fc.rhor_spline_e;
  const FC_PACKED2_T * _noalias const z2r_spline_t = fc.z2r_spline_t;
  const FC_PACKED1_T * _noalias const frho_spline_f = fc.frho_spline_f;
  const FC_PACKED1_T * _noalias const frho_spline_e = fc.frho_spline_e;
  const flt_t * _noalias const scale_f = fc.scale_f[0];

  const int ntypes = atom->ntypes + 1;
  const int eatom = this->eflag_atom;

  flt_t * _noalias const ccachex = buffers->get_ccachex();
  flt_t * _noalias const ccachey = buffers->get_ccachey();
  flt_t * _noalias const ccachez = buffers->get_ccachez();
  flt_t * _noalias const ccachew = buffers->get_ccachew();
  int * _noalias const ccachei = buffers->get_ccachei();
  int * _noalias const ccachej = buffers->get_ccachej();
  const int ccache_stride = _ccache_stride;

  // Determine how much data to transfer
  int f_stride;
  IP_PRE_get_transfern(NEWTON_PAIR, buffers, f_stride);

  int tc;
  FORCE_T * _noalias f_start;
  acc_t * _noalias ev_global;
  IP_PRE_get_buffers(buffers, fix, tc, f_start, ev_global);
  const int nthreads = tc;

  const bool mixed = ip_gnu::have_avx512<flt_t,acc_t>();
  bool use_avx512 = mixed && !(EFLAG && eatom);
  for (int i = 1; i < ntypes; i++)
    for (int j = 1; j < ntypes; j++)
      if (fc.scale_f[i][j] != fc.scale_f[1][1]) use_avx512 = false;

  const bool local_ranges = mixed && NEWTON_PAIR && (nthreads > 1);
  const bool rho_chunks = use_avx512 && local_ranges;
  // bonded styles add to the forces of each thread, so those must stay complete
  const bool f_chunks = rho_chunks && !atom->molecular;
  const bool new_list = mixed && ((neighbor->ago == 0) || ((int) pair_first.size() != nthreads + 1));
  if (new_list) {
    if (local_ranges) chunks.setup(nthreads, nall);
    grow_cache(inum, ONETYPE ? 2 : 4);
  }

  const flt_t frdr = rdr;
  const flt_t frdrho = rdrho;
  const flt_t frhomax = rhomax;
  const flt_t fcutforcesq = cutforcesq;
  const int istride = fc.rhor_istride();
  const int jstride = fc.rhor_jstride();
  const int fstride = fc.frho_stride();
  {


    acc_t oevdwl, ov0, ov1, ov2, ov3, ov4, ov5;
    if (EFLAG || vflag)
      oevdwl = ov0 = ov1 = ov2 = ov3 = ov4 = ov5 = (acc_t)0;
    if (NEWTON_PAIR == 0 && inum != nlocal)
      memset(f_start, 0, f_stride * sizeof(FORCE_T));

    // loop over neighbors of my atoms
    #if defined(_OPENMP)
    #pragma omp parallel reduction(+:oevdwl,ov0,ov1,ov2,ov3,ov4,ov5)
    #endif
    {
      int iifrom, iito, tid;
      IP_PRE_omp_range_id_vec(iifrom, iito, tid, inum, nthreads,
                              INTEL_VECTOR_WIDTH);
      iifrom += astart;
      iito += astart;

      int foff;
      if (NEWTON_PAIR) foff = tid * f_stride - minlocal;
      else foff = -minlocal;
      FORCE_T * _noalias const f = f_start + foff;
      if (NEWTON_PAIR) foff = tid * nmax;
      else foff = 0;
      double * _noalias const trho = rho + foff;
      if (new_list && local_ranges)
        chunks.mark(tid, iifrom, iito, ilist, numneigh, firstneigh);
      if (f_chunks) chunks.clear(tid, (double *) f, 4);
      else if (NEWTON_PAIR) memset(f + minlocal, 0, f_stride * sizeof(FORCE_T));
      if (rho_chunks) chunks.clear(tid, trho, 1);
      else if (NEWTON_PAIR) memset(trho, 0, nall * sizeof(double));

      const int toffs = tid * ccache_stride;
      flt_t * _noalias const tdelx = ccachex + toffs;
      flt_t * _noalias const tdely = ccachey + toffs;
      flt_t * _noalias const tdelz = ccachez + toffs;
      flt_t * _noalias const trsq = ccachew + toffs;
      int * _noalias const tj = ccachei + toffs;
      int * _noalias const tjtype = ccachej + toffs;

      flt_t oscale;
      int rhor_joff, frho_ioff;
      if (ONETYPE) {
        const int ptr_off=_onetype * ntypes + _onetype;
        oscale = scale_f[ptr_off];
        int rhor_ioff = istride * _onetype;
        rhor_joff = rhor_ioff + _onetype * jstride;
        frho_ioff = fstride * _onetype;
      }

      // atoms before iistart are done by the hand-written kernels
      const int iistart = use_avx512 ? iito : iifrom;

      #ifdef LMP_INTEL_GNU_AVX512
      ip_gnu::PairCache cache;
      const int cache_row = ONETYPE ? rhor_joff : 0;
      if (use_avx512) {
        const bigint stride = pair_first[nthreads];
        cache.j = pair_cache + pair_first[tid];
        cache.drhoj = (float *) (cache.j + stride);
        cache.drhoi = ONETYPE ? nullptr : (float *) (cache.j + 2 * stride);
        cache.off = ONETYPE ? nullptr : cache.j + 3 * stride;
        density_avx512<ONETYPE,NEWTON_PAIR>(iifrom, iito, ilist, numneigh, firstneigh,
                                            (const float *) x, fcutforcesq, frdr, nr,
                                            (const float *) (rhor_spline_e + cache_row),
                                            istride, jstride, trho, cache, numpair.data());
      }
      #endif

      for (int ii = iistart; ii < iito; ++ii) {
        const int i = ilist[ii];
        int itype, rhor_ioff;
        if (!ONETYPE) {
          itype = x[i].w;
          rhor_ioff = istride * itype;
        }
        const int * _noalias const jlist = firstneigh[i];
        int jnum = numneigh[i];
        IP_PRE_neighbor_pad(jnum);

        const flt_t xtmp = x[i].x;
        const flt_t ytmp = x[i].y;
        const flt_t ztmp = x[i].z;

        auto  rhoi = (acc_t)0.0;
        int ej = 0;
        #if defined(LMP_SIMD_COMPILER)
        #pragma vector aligned
        #pragma ivdep
        #endif
        for (int jj = 0; jj < jnum; jj++) {
          const int j = jlist[jj] & NEIGHMASK;
          const flt_t delx = xtmp - x[j].x;
          const flt_t dely = ytmp - x[j].y;
          const flt_t delz = ztmp - x[j].z;
          const flt_t rsq = delx*delx + dely*dely + delz*delz;

          if (rsq < fcutforcesq) {
            trsq[ej]=rsq;
            if (!ONETYPE) tjtype[ej]=x[j].w;
            tj[ej]=jlist[jj];
            ej++;
          }
        }

        #if defined(LMP_SIMD_COMPILER)
#if defined(USE_OMP_SIMD)
        #pragma omp simd reduction(+:rhoi)
#endif
        #pragma vector aligned
        #endif
        for (int jj = 0; jj < ej; jj++) {
          int jtype;
          const int j = tj[jj] & NEIGHMASK;
          if (!ONETYPE) jtype = tjtype[jj];
          const flt_t rsq = trsq[jj];
          flt_t p = std::sqrt(rsq)*frdr + (flt_t)1.0;
          int m = static_cast<int> (p);
          m = MIN(m,nr-1);
          p -= m;
          p = MIN(p,(flt_t)1.0);
          if (!ONETYPE)
            rhor_joff = rhor_ioff + jtype * jstride;
          const int joff = IP_PRE_dword_index(rhor_joff + m);
          flt_t ra;
          ra = ((rhor_spline_e[joff].a*p + rhor_spline_e[joff].b) * p +
                rhor_spline_e[joff].c) * p + rhor_spline_e[joff].d;
          rhoi += ra;
          if (NEWTON_PAIR) {
            if (!ONETYPE) {
              const int ioff = IP_PRE_dword_index(jtype * istride + itype *
                                                  jstride + m);
              ra = ((rhor_spline_e[ioff].a*p + rhor_spline_e[ioff].b)*p +
                    rhor_spline_e[ioff].c) * p + rhor_spline_e[ioff].d;
            }
            trho[j] += ra;
          }
        } // for jj
        if (NEWTON_PAIR)
          trho[i] += rhoi;
        else
          trho[i] = rhoi;
      } // for i

      #if defined(_OPENMP)
      if (rho_chunks) {
        #pragma omp barrier
        chunks.reduce(tid, rho, nmax, 1);
        #pragma omp barrier
      } else if (NEWTON_PAIR && nthreads > 1) {
        #pragma omp barrier
        if (tid == 0) {
          const int rcount = nall;
          if (nthreads == 2) {
            double *trho2 = rho + nmax;
#if defined(USE_OMP_SIMD)
            #pragma omp simd
#endif
            #pragma vector aligned
            for (int n = 0; n < rcount; n++)
              rho[n] += trho2[n];
          } else if (nthreads == 4) {
            double *trho2 = rho + nmax;
            double *trho3 = trho2 + nmax;
            double *trho4 = trho3 + nmax;
#if defined(USE_OMP_SIMD)
            #pragma omp simd
#endif
            #pragma vector aligned
            for (int n = 0; n < rcount; n++)
              rho[n] += trho2[n] + trho3[n] + trho4[n];
          } else {
            double *trhon = rho + nmax;
            for (int t = 1; t < nthreads; t++) {
#if defined(USE_OMP_SIMD)
              #pragma omp simd
#endif
              #pragma vector aligned
              for (int n = 0; n < rcount; n++)
                rho[n] += trhon[n];
              trhon += nmax;
            }
          }
        }
      }
      #endif

      // communicate and sum densities

      if (NEWTON_PAIR) {
        if (tid == 0)
          comm->reverse_comm(this);
      }
      #if defined(_OPENMP)
      #pragma omp barrier
      #endif

      // fp = derivative of embedding energy at each atom
      // phi = embedding energy at each atom
      // if rho > rhomax (e.g. due to close approach of two atoms),
      //   will exceed table, so add linear term to conserve energy

      acc_t tevdwl;
      if (EFLAG) tevdwl = (acc_t)0.0;

      #if defined(LMP_SIMD_COMPILER)
#if defined(USE_OMP_SIMD)
      #pragma omp simd reduction(+:tevdwl)
#endif
      #pragma vector aligned
      #endif
      for (int ii = iifrom; ii < iito; ++ii) {
        const int i = IP_PRE_dword_index(ilist[ii]);
        int itype;
        if (!ONETYPE) itype = x[i].w;
        flt_t p = rho[i]*frdrho + (flt_t)1.0;
        int m = static_cast<int> (p);
        m = MAX(1,MIN(m,nrho-1));
        p -= m;
        p = MIN(p,(flt_t)1.0);
        if (!ONETYPE) frho_ioff = itype * fstride;
        const int ioff = IP_PRE_dword_index(frho_ioff + m);
        fp_f[i] = (frho_spline_f[ioff].a*p + frho_spline_f[ioff].b)*p +
          frho_spline_f[ioff].c;
        if (EFLAG) {
          flt_t phi = ((frho_spline_e[ioff].a*p + frho_spline_e[ioff].b)*p +
                       frho_spline_e[ioff].c)*p + frho_spline_e[ioff].d;
          if (rho[i] > frhomax) phi += fp_f[i] * (rho[i]-frhomax);
          if (!ONETYPE) {
            const int ptr_off=itype*ntypes + itype;
            oscale = scale_f[ptr_off];
          }
          phi *= oscale;
          tevdwl += phi;
          if (eatom) f[i].w += phi;
        }
      }
      if (EFLAG) oevdwl += tevdwl;


      // communicate derivative of embedding function

      #if defined(_OPENMP)
      #pragma omp barrier
      #endif

      if (tid == 0)
        comm->forward_comm(this);

      #if defined(_OPENMP)
      #pragma omp barrier
      #endif

      // compute forces on each atom
      // loop over neighbors of my atoms

      #ifdef LMP_INTEL_GNU_AVX512
      if (use_avx512) {
        int ifrom, ito;
        IP_PRE_omp_range_align(ifrom, ito, tid, nall, nthreads, sizeof(ATOM_T));
        const float *const xf = (const float *) x;
        for (int i = ifrom; i < ito; i++) {
          _mm_store_ps(xfp + 4 * (size_t) i, _mm_insert_ps(_mm_load_ps(xf + 4 * (size_t) i),
                                                           _mm_load_ss(fp_float + i), 0x30));
        }
        #pragma omp barrier

        double evdwl = 0.0, virial[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        force_avx512<ONETYPE,EFLAG,NEWTON_PAIR>(vflag, iifrom, iito, ilist, numpair.data(), xfp,
                                                frdr, nr,
                                                (const float *) (z2r_spline_t + cache_row),
                                                fc.scale_f[1][1], (double *) f, cache,
                                                evdwl, virial);
        if (EFLAG) oevdwl += NEWTON_PAIR ? evdwl : 0.5 * evdwl;
        if (NEWTON_PAIR == 0 && vflag == VIRIAL_PAIR) {
          ov0 += virial[0];
          ov1 += virial[1];
          ov2 += virial[2];
          ov3 += virial[3];
          ov4 += virial[4];
          ov5 += virial[5];
        }
      }
      #endif

      for (int ii = iistart; ii < iito; ++ii) {
        const int i = ilist[ii];
        int itype, rhor_ioff;
        const flt_t * _noalias scale_fi;
        if (!ONETYPE) {
          itype = x[i].w;
          rhor_ioff = istride * itype;
          scale_fi = scale_f + itype*ntypes;
        }
        const int * _noalias const jlist = firstneigh[i];
        int jnum = numneigh[i];
        IP_PRE_neighbor_pad(jnum);

        acc_t fxtmp, fytmp, fztmp, fwtmp;
        acc_t sevdwl, sv0, sv1, sv2, sv3, sv4, sv5;

        const flt_t xtmp = x[i].x;
        const flt_t ytmp = x[i].y;
        const flt_t ztmp = x[i].z;
        fxtmp = fytmp = fztmp = (acc_t)0;
        if (EFLAG) fwtmp = sevdwl = (acc_t)0;
        if (NEWTON_PAIR == 0)
          if (vflag == VIRIAL_PAIR) sv0 = sv1 = sv2 = sv3 = sv4 = sv5 = (acc_t)0;

        int ej = 0;
        #if defined(LMP_SIMD_COMPILER)
        #pragma vector aligned
        #pragma ivdep
        #endif
        for (int jj = 0; jj < jnum; jj++) {
          const int j = jlist[jj] & NEIGHMASK;
          const flt_t delx = xtmp - x[j].x;
          const flt_t dely = ytmp - x[j].y;
          const flt_t delz = ztmp - x[j].z;
          const flt_t rsq = delx*delx + dely*dely + delz*delz;

          if (rsq < fcutforcesq) {
            trsq[ej]=rsq;
            tdelx[ej]=delx;
            tdely[ej]=dely;
            tdelz[ej]=delz;
            if (!ONETYPE) tjtype[ej]=x[j].w;
            tj[ej]=jlist[jj];
            ej++;
          }
        }

        #if defined(LMP_SIMD_COMPILER)
#if defined(USE_OMP_SIMD)
        #pragma omp simd reduction(+:fxtmp, fytmp, fztmp, fwtmp, sevdwl, \
                                   sv0, sv1, sv2, sv3, sv4, sv5)
#endif
        #pragma vector aligned
        #endif
        for (int jj = 0; jj < ej; jj++) {
          int jtype;
          const int j = tj[jj] & NEIGHMASK;
          if (!ONETYPE) jtype = tjtype[jj];
          const flt_t rsq = trsq[jj];
          const flt_t r = std::sqrt(rsq);
          flt_t p = r*frdr + (flt_t)1.0;
          int m = static_cast<int> (p);
          m = MIN(m,nr-1);
          p -= m;
          p = MIN(p,(flt_t)1.0);
          if (!ONETYPE)
            rhor_joff = rhor_ioff + jtype * jstride;
          const int joff = IP_PRE_dword_index(rhor_joff + m);
          const flt_t rhojp = (rhor_spline_f[joff].a*p +
                               rhor_spline_f[joff].b)*p +
            rhor_spline_f[joff].c;
          flt_t rhoip;
          if (!ONETYPE) {
            const int ioff = IP_PRE_dword_index(jtype * istride +
                                                itype * jstride + m);
            rhoip = (rhor_spline_f[ioff].a*p + rhor_spline_f[ioff].b)*p +
              rhor_spline_f[ioff].c;
          } else
            rhoip = rhojp;
          const flt_t z2p = (z2r_spline_t[joff].a*p +
                             z2r_spline_t[joff].b)*p + z2r_spline_t[joff].c;
          const flt_t z2 = ((z2r_spline_t[joff].d*p +
                             z2r_spline_t[joff].e)*p +
                            z2r_spline_t[joff].f)*p + z2r_spline_t[joff].g;

          const flt_t recip = (flt_t)1.0/r;
          const flt_t phi = z2*recip;
          const flt_t phip = z2p*recip - phi*recip;
          const flt_t psip = fp_f[i]*rhojp + fp_f[j]*rhoip + phip;
          if (!ONETYPE)
            oscale = scale_fi[jtype];
          const flt_t fpair = -oscale*psip*recip;

          const flt_t fpx = fpair * tdelx[jj];
          fxtmp += fpx;
          if (NEWTON_PAIR) f[j].x -= fpx;
          const flt_t fpy = fpair * tdely[jj];
          fytmp += fpy;
          if (NEWTON_PAIR) f[j].y -= fpy;
          const flt_t fpz = fpair * tdelz[jj];
          fztmp += fpz;
          if (NEWTON_PAIR) f[j].z -= fpz;

          if (EFLAG) {
            const flt_t evdwl = oscale*phi;
            sevdwl += evdwl;
            if (eatom) {
              fwtmp += (flt_t)0.5 * evdwl;
              if (NEWTON_PAIR)
                f[j].w += (flt_t)0.5 * evdwl;
            }
          }
          if (NEWTON_PAIR == 0)
            IP_PRE_ev_tally_nborv(vflag, tdelx[jj], tdely[jj], tdelz[jj],
                                  fpx, fpy, fpz);
        } // for jj
        if (NEWTON_PAIR) {
          f[i].x += fxtmp;
          f[i].y += fytmp;
          f[i].z += fztmp;
        } else {
          f[i].x = fxtmp;
          f[i].y = fytmp;
          f[i].z = fztmp;
          sevdwl *= (acc_t)0.5;
        }

        IP_PRE_ev_tally_atom(NEWTON_PAIR, EFLAG, vflag, f, fwtmp);
      } // for i

      if (f_chunks) {
        #if defined(_OPENMP)
        #pragma omp barrier
        #endif
        chunks.reduce(tid, (double *) f_start, 4 * (size_t) f_stride, 4);
        if (vflag == VIRIAL_FDOTR) {
          int ifrom, ito;
          chunks.range(tid, ifrom, ito);
          buffers->fdotr_reduce_l5(ifrom * 4, ito * 4, 1, f_stride, ov0, ov1, ov2, ov3, ov4, ov5);
        }
      }
      IP_PRE_fdotr_reduce_omp(NEWTON_PAIR && !f_chunks, nall, minlocal, nthreads, f_start,
                              f_stride, x, vflag, ov0, ov1, ov2, ov3,
                              ov4, ov5);
    } /// omp

    IP_PRE_fdotr_reduce(NEWTON_PAIR && !f_chunks, nall, nthreads, f_stride, vflag,
                        ov0, ov1, ov2, ov3, ov4, ov5);

    if (EFLAG || vflag) {
      if (NEWTON_PAIR == 0) {
        ov0 *= (acc_t)0.5;
        ov1 *= (acc_t)0.5;
        ov2 *= (acc_t)0.5;
        ov3 *= (acc_t)0.5;
        ov4 *= (acc_t)0.5;
        ov5 *= (acc_t)0.5;
      }
      ev_global[0] = oevdwl;
      ev_global[1] = (acc_t)0.0;
      ev_global[2] = ov0;
      ev_global[3] = ov1;
      ev_global[4] = ov2;
      ev_global[5] = ov3;
      ev_global[6] = ov4;
      ev_global[7] = ov5;
    }
  }

  fix->stop_watch(TIME_HOST_PAIR);

  if (EFLAG || vflag)
    fix->add_result_array(f_start, ev_global, eatom, f_chunks ? 2 : vflag);
  else
    fix->add_result_array(f_start, nullptr, 0, f_chunks ? 2 : 0);
}

/* ----------------------------------------------------------------------
   allocate room for all neighbors of each thread with nfield values per pair
------------------------------------------------------------------------- */

void PairEAMIntel::grow_cache(const int inum, const int nfield)
{
  const int nthreads = comm->nthreads;
  pair_first.assign(nthreads + 1, 0);
  for (int tid = 0; tid < nthreads; tid++) {
    int ifrom, ito;
    #if defined(_OPENMP)
    IP_PRE_omp_range_vec(ifrom, ito, tid, inum, nthreads, INTEL_VECTOR_WIDTH);
    #else
    IP_PRE_omp_range(ifrom, ito, tid, inum, nthreads);
    #endif
    bigint n = 0;
    for (int ii = ifrom; ii < ito; ii++) n += list->numneigh[list->ilist[ii]];
    // round up to full vectors plus one, because the kernels write full vectors
    pair_first[tid + 1] = pair_first[tid] + ((n + 31) & ~((bigint) 15));
  }
  numpair.resize(inum);
  if (pair_first[nthreads] * nfield > maxcache) {
    maxcache = pair_first[nthreads] * nfield * 1.1;
    memory->sfree(pair_cache);
    pair_cache = (int *) memory->smalloc(maxcache * sizeof(int), "pair:pair_cache");
  }
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

void PairEAMIntel::init_style()
{
  PairEAM::init_style();
  if (force->newton_pair == 0)
    neighbor->find_request(this)->enable_full();

  fix = static_cast<FixIntel *>(modify->get_fix_by_id("package_intel"));
  if (!fix) error->all(FLERR, "The 'package intel' command is required for /intel styles");

  fix->pair_init_check();

  if (fix->precision() == FixIntel::PREC_MODE_MIXED)
    pack_force_const(force_const_single, fix->get_mixed_buffers());
  else if (fix->precision() == FixIntel::PREC_MODE_DOUBLE)
    pack_force_const(force_const_double, fix->get_double_buffers());
  else
    pack_force_const(force_const_single, fix->get_single_buffers());
}

/* ---------------------------------------------------------------------- */

template <class flt_t, class acc_t>
void PairEAMIntel::pack_force_const(ForceConst<flt_t> &fc,
                                    IntelBuffers<flt_t,acc_t> *buffers)
{
  int off_ccache = 0;
  buffers->grow_ccache(off_ccache, comm->nthreads, 1);
  _ccache_stride = buffers->ccache_stride();

  int tp1 = atom->ntypes + 1;
  fc.set_ntypes(tp1,nr,nrho,memory);

  // Repeat cutsq calculation because done after call to init_style
  for (int i = 1; i <= atom->ntypes; i++) {
    for (int j = i; j <= atom->ntypes; j++) {
      double cut;
      if (setflag[i][j] != 0 || (setflag[i][i] != 0 && setflag[j][j] != 0))
        cut = init_one(i,j);
      else
        cut = 0.0;
      cutsq[i][j] = cutsq[j][i] = cut*cut;
    }
  }

  _onetype=-1;
  double oldscale=-1;
  for (int i = 1; i < tp1; i++) {
    int ioff = i * fc.frho_stride();
    for (int k = 0; k < nrho + 1; k++) {
      fc.frho_spline_f[ioff + k].a = frho_spline[type2frho[i]][k][0];
      fc.frho_spline_f[ioff + k].b = frho_spline[type2frho[i]][k][1];
      fc.frho_spline_f[ioff + k].c = frho_spline[type2frho[i]][k][2];
      fc.frho_spline_e[ioff + k].a = frho_spline[type2frho[i]][k][3];
      fc.frho_spline_e[ioff + k].b = frho_spline[type2frho[i]][k][4];
      fc.frho_spline_e[ioff + k].c = frho_spline[type2frho[i]][k][5];
      fc.frho_spline_e[ioff + k].d = frho_spline[type2frho[i]][k][6];
    }
    ioff = i * fc.rhor_istride();
    for (int j = 1; j < tp1; j++) {
      fc.scale_f[i][j] = scale[i][j];
      if (type2rhor[i][j] >= 0) {
        const int joff = ioff + j * fc.rhor_jstride();
        for (int k = 0; k < nr + 1; k++) {
          if ((type2rhor[j][i] < 0) || (type2rhor[i][j] < 0))
            continue;
          if (type2rhor[j][i] != type2rhor[i][j])
            _onetype = 0;
          else if (_onetype < 0)
            _onetype = i;
          if (oldscale < 0)
            oldscale = scale[i][j];
          else
            if (oldscale != scale[i][j])
              _onetype = 0;
          fc.rhor_spline_f[joff + k].a=rhor_spline[type2rhor[j][i]][k][0];
          fc.rhor_spline_f[joff + k].b=rhor_spline[type2rhor[j][i]][k][1];
          fc.rhor_spline_f[joff + k].c=rhor_spline[type2rhor[j][i]][k][2];
          fc.rhor_spline_e[joff + k].a=rhor_spline[type2rhor[j][i]][k][3];
          fc.rhor_spline_e[joff + k].b=rhor_spline[type2rhor[j][i]][k][4];
          fc.rhor_spline_e[joff + k].c=rhor_spline[type2rhor[j][i]][k][5];
          fc.rhor_spline_e[joff + k].d=rhor_spline[type2rhor[j][i]][k][6];
          fc.z2r_spline_t[joff + k].a=z2r_spline[type2z2r[j][i]][k][0];
          fc.z2r_spline_t[joff + k].b=z2r_spline[type2z2r[j][i]][k][1];
          fc.z2r_spline_t[joff + k].c=z2r_spline[type2z2r[j][i]][k][2];
          fc.z2r_spline_t[joff + k].d=z2r_spline[type2z2r[j][i]][k][3];
          fc.z2r_spline_t[joff + k].e=z2r_spline[type2z2r[j][i]][k][4];
          fc.z2r_spline_t[joff + k].f=z2r_spline[type2z2r[j][i]][k][5];
          fc.z2r_spline_t[joff + k].g=z2r_spline[type2z2r[j][i]][k][6];
        }
      }
    }
  }
  if (_onetype < 0) _onetype = 0;
}

/* ---------------------------------------------------------------------- */

template <class flt_t>
void PairEAMIntel::ForceConst<flt_t>::set_ntypes(const int ntypes,
                                                 const int nr, const int nrho,
                                                 Memory *memory) {
  if (memory != nullptr) _memory = memory;
  if ((ntypes != _ntypes) || (nr + 1 > _nr) || (nrho + 1 > _nrho)) {
    if (_ntypes > 0) {
      _memory->destroy(rhor_spline_f);
      _memory->destroy(rhor_spline_e);
      _memory->destroy(frho_spline_f);
      _memory->destroy(frho_spline_e);
      _memory->destroy(z2r_spline_t);
      _memory->destroy(scale_f);
    }
    if (ntypes > 0) {
      _nr = nr + 1;
      IP_PRE_edge_align(_nr, sizeof(flt_t));
      _memory->create(rhor_spline_f,ntypes*ntypes*_nr,"fc.rhor_spline_f");
      _memory->create(rhor_spline_e,ntypes*ntypes*_nr,"fc.rhor_spline_e");
      _memory->create(z2r_spline_t,ntypes*ntypes*_nr,"fc.z2r_spline_t");
      _nrho = nrho + 1;
      IP_PRE_edge_align(_nrho, sizeof(flt_t));
      _memory->create(frho_spline_f,ntypes*_nrho,"fc.frho_spline_f");
      _memory->create(frho_spline_e,ntypes*_nrho,"fc.frho_spline_e");
      _memory->create(scale_f,ntypes,ntypes,"fc.scale_f");
    }
  }
  _ntypes = ntypes;
}

/* ---------------------------------------------------------------------- */

int PairEAMIntel::pack_forward_comm(int n, int *list, double *buf,
                                    int /*pbc_flag*/, int * /*pbc*/)
{
  if (fix->precision() == FixIntel::PREC_MODE_DOUBLE)
    return pack_forward_comm(n, list, buf, fp);
  else
    return pack_forward_comm(n, list, buf, fp_float);
}

/* ---------------------------------------------------------------------- */

void PairEAMIntel::unpack_forward_comm(int n, int first, double *buf)
{
  if (fix->precision() == FixIntel::PREC_MODE_DOUBLE)
    unpack_forward_comm(n, first, buf, fp);
  else
    unpack_forward_comm(n, first, buf, fp_float);
}

/* ---------------------------------------------------------------------- */

template<class flt_t>
int PairEAMIntel::pack_forward_comm(int n, int *list, double *buf,
                                    flt_t *fp_f)
{
  int i,j,m;

  m = 0;
  for (i = 0; i < n; i++) {
    j = list[i];
    buf[m++] = fp_f[j];
  }
  return m;
}

/* ---------------------------------------------------------------------- */

template<class flt_t>
void PairEAMIntel::unpack_forward_comm(int n, int first, double *buf,
                                       flt_t *fp_f)
{
  int i,m,last;

  m = 0;
  last = first + n;
  for (i = first; i < last; i++) fp_f[i] = buf[m++];
}
