// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: W. Michael Brown (Intel)
------------------------------------------------------------------------- */

#include "pair_lj_cut_intel.h"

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

#include <cstring>
#include <memory>

using namespace LAMMPS_NS;

#define FC_PACKED1_T typename ForceConst<flt_t>::fc_packed1
#define FC_PACKED2_T typename ForceConst<flt_t>::fc_packed2

/* ---------------------------------------------------------------------- */

PairLJCutIntel::PairLJCutIntel(LAMMPS *lmp) :
  PairLJCut(lmp)
{
  suffix_flag |= Suffix::INTEL;
  // parameters are copied to packed arrays in init_style(), fix adapt would not update them
  reinitflag = 0;
  respa_enable = 0;
  cut_respa = nullptr;
}

/* ---------------------------------------------------------------------- */

void PairLJCutIntel::compute(int eflag, int vflag)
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

template <class flt_t, class acc_t>
void PairLJCutIntel::compute(int eflag, int vflag,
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

#ifdef LMP_INTEL_GNU_AVX512

/* ----------------------------------------------------------------------
   mixed precision forces of the atoms in ilist[iifrom:iito]
   ljc12o and lj34 point to the packed force constants of all type pairs
------------------------------------------------------------------------- */

template <int ONETYPE, int EFLAG, int NEWTON_PAIR>
static void eval_avx512(const int vflag, const int iifrom, const int iito,
                        const int *ilist, const int *numneigh,
                        const int *const *firstneigh, const float *x, double *f,
                        const float *ljc12o, const float *lj34, const int onetype,
                        const float *special_lj, const int ntypes,
                        double &evdwl, double *virial)
{
  using namespace ip_gnu;

  // force constants by type of atom j, 16 values per field

  constexpr int NTAB = 16;
  alignas(64) float table[NTAB][6][16];
  const bool use_table = !ONETYPE && (ntypes <= NTAB);
  if (use_table) {
    memset(table, 0, sizeof(table));
    for (int i = 1; i < ntypes; i++)
      for (int j = 1; j < ntypes; j++) {
        for (int k = 0; k < 4; k++) table[i][k][j] = ljc12o[(i * ntypes + j) * 4 + k];
        for (int k = 0; k < 2; k++) table[i][k + 4][j] = lj34[(i * ntypes + j) * 2 + k];
      }
  }

  const __m512 two = _mm512_set1_ps(2.0f);
  const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  const __m512 special = _mm512_broadcast_f32x4(_mm_loadu_ps(special_lj));
  __m512 cutsq = _mm512_set1_ps(ljc12o[4 * onetype]);
  __m512 lj1 = _mm512_set1_ps(ljc12o[4 * onetype + 1]);
  __m512 lj2 = _mm512_set1_ps(ljc12o[4 * onetype + 2]);
  __m512 offset = _mm512_set1_ps(ljc12o[4 * onetype + 3]);
  __m512 lj3 = _mm512_set1_ps(lj34[2 * onetype]);
  __m512 lj4 = _mm512_set1_ps(lj34[2 * onetype + 1]);
  __m512d esum = _mm512_setzero_pd();
  __m512d vsum[6] = {esum, esum, esum, esum, esum, esum};

  std::unique_ptr<PairBlock> block(new PairBlock);
  PairBlock &p = *block;
  p.clear();

  const auto force_block = [&]() {
    for (int k = 0; k < p.n; k += 16) {
      // lanes past the last pair are zero
      const __mmask16 mask = tail_mask(p.n - k);
      const __m512 delx = _mm512_maskz_load_ps(mask, p.x + k);
      const __m512 dely = _mm512_maskz_load_ps(mask, p.y + k);
      const __m512 delz = _mm512_maskz_load_ps(mask, p.z + k);
      const __m512 rsq = _mm512_maskz_load_ps(mask, p.r + k);
      if (!ONETYPE) {
        lj1 = _mm512_maskz_load_ps(mask, p.par[0] + k);
        lj2 = _mm512_maskz_load_ps(mask, p.par[1] + k);
      }
      __m512 r2inv = _mm512_maskz_rcp14_ps(mask, rsq);
      r2inv = _mm512_mul_ps(r2inv, _mm512_fnmadd_ps(rsq, r2inv, two));
      const __m512 r6inv = _mm512_mul_ps(r2inv, _mm512_mul_ps(r2inv, r2inv));
      const __m512 fpair = _mm512_mul_ps(_mm512_mul_ps(r6inv, r2inv),
                                         _mm512_fmsub_ps(lj1, r6inv, lj2));
      const __m512 fx = _mm512_mul_ps(fpair, delx);
      const __m512 fy = _mm512_mul_ps(fpair, dely);
      const __m512 fz = _mm512_mul_ps(fpair, delz);
      p.set_force(k, fx, fy, fz);

      if (EFLAG) {
        if (!ONETYPE) {
          lj3 = _mm512_load_ps(p.par[2] + k);
          lj4 = _mm512_load_ps(p.par[3] + k);
          offset = _mm512_load_ps(p.par[4] + k);
        }
        const __m512 e = _mm512_fmsub_ps(lj3, r6inv, lj4);
        esum = add_ps_pd(esum, _mm512_maskz_fmsub_ps(mask, r6inv, e, offset));
      }
      if (!NEWTON_PAIR && vflag) {
        vsum[0] = add_ps_pd(vsum[0], _mm512_mul_ps(delx, fx));
        vsum[1] = add_ps_pd(vsum[1], _mm512_mul_ps(dely, fy));
        vsum[2] = add_ps_pd(vsum[2], _mm512_mul_ps(delz, fz));
        vsum[3] = add_ps_pd(vsum[3], _mm512_mul_ps(delx, fy));
        vsum[4] = add_ps_pd(vsum[4], _mm512_mul_ps(delx, fz));
        vsum[5] = add_ps_pd(vsum[5], _mm512_mul_ps(dely, fz));
      }
    }
    if (NEWTON_PAIR) p.add_to_j(f, p.j);
    p.add_to_i(f);
    p.clear();
  };

  for (int ii = iifrom; ii < iito; ii++) {
    const int i = ilist[ii];
    const int *const jlist = firstneigh[i];
    const int jnum = numneigh[i];
    const float *const xi = x + 4 * (size_t) i;
    const __m512 xtmp = _mm512_set1_ps(xi[0]);
    const __m512 ytmp = _mm512_set1_ps(xi[1]);
    const __m512 ztmp = _mm512_set1_ps(xi[2]);
    const float *c12oi = nullptr, *c34i = nullptr, *tablei = nullptr;
    if (!ONETYPE) {
      int itype;
      memcpy(&itype, xi + 3, sizeof(int));
      c12oi = ljc12o + (size_t) itype * ntypes * 4;
      c34i = lj34 + (size_t) itype * ntypes * 2;
      if (use_table) tablei = table[itype][0];
    }
    if (!NEWTON_PAIR) _mm256_storeu_pd(f + 4 * (size_t) i, _mm256_setzero_pd());

    // collect the pairs inside the cutoff, long rows are split

    for (int jj = 0; jj < jnum; ) {
      const int jend = MIN(jnum, jj + PairBlock::NPAIR);
      if (p.full(jend - jj)) force_block();
      p.begin_row(i);
      for (; jj < jend; jj += 16) {
        __m512i sj = _mm512_maskz_loadu_epi32(tail_mask(jend - jj), jlist + jj);
        alignas(64) int j[16];
        _mm512_store_si512(j, _mm512_and_si512(sj, _mm512_set1_epi32(NEIGHMASK)));
        __m512 delx, dely, delz, type;
        load_xyzw(x, j, delx, dely, delz, type);
        delx = _mm512_sub_ps(delx, xtmp);
        dely = _mm512_sub_ps(dely, ytmp);
        delz = _mm512_sub_ps(delz, ztmp);
        const __m512 rsq = _mm512_fmadd_ps(delz, delz, _mm512_fmadd_ps(dely, dely,
                                                                       _mm512_mul_ps(delx, delx)));
        const __m512i jtype = _mm512_castps_si512(type);
        if (!ONETYPE) cutsq = type_lookup(c12oi, 4, 0, tablei, jtype);
        const __mmask16 mask = _mm512_mask_cmp_ps_mask(tail_mask(jend - jj), rsq, cutsq, _CMP_LT_OQ);
        const __m512i in = _mm512_maskz_compress_epi32(mask, iota);
        const int n = p.n;
        _mm512_storeu_ps(p.x + n, _mm512_permutexvar_ps(in, delx));
        _mm512_storeu_ps(p.y + n, _mm512_permutexvar_ps(in, dely));
        _mm512_storeu_ps(p.z + n, _mm512_permutexvar_ps(in, delz));
        _mm512_storeu_ps(p.r + n, _mm512_permutexvar_ps(in, rsq));
        sj = _mm512_permutexvar_epi32(in, sj);
        _mm512_storeu_si512(p.j + n, _mm512_and_si512(sj, _mm512_set1_epi32(NEIGHMASK)));
        if (!ONETYPE) {
          const __m512i t = _mm512_permutexvar_epi32(in, jtype);
          const __m512 factor = _mm512_permutevar_ps(special, _mm512_srli_epi32(sj, SBBITS));
          _mm512_storeu_ps(p.par[0] + n, _mm512_mul_ps(factor, type_lookup(c12oi, 4, 1, tablei, t)));
          _mm512_storeu_ps(p.par[1] + n, _mm512_mul_ps(factor, type_lookup(c12oi, 4, 2, tablei, t)));
          if (EFLAG) {
            const float *const table34 = tablei ? tablei + 64 : nullptr;
            _mm512_storeu_ps(p.par[2] + n, _mm512_mul_ps(factor, type_lookup(c34i, 2, 0, table34, t)));
            _mm512_storeu_ps(p.par[3] + n, _mm512_mul_ps(factor, type_lookup(c34i, 2, 1, table34, t)));
            _mm512_storeu_ps(p.par[4] + n, _mm512_mul_ps(factor, type_lookup(c12oi, 4, 3, tablei, t)));
          }
        }
        p.n = n + _mm_popcnt_u32(mask);
      }
      p.end_row();
    }
  }
  force_block();

  if (EFLAG) evdwl += _mm512_reduce_add_pd(esum);
  if (!NEWTON_PAIR && vflag)
    for (int k = 0; k < 6; k++) virial[k] += _mm512_reduce_add_pd(vsum[k]);
}

#endif

/* ---------------------------------------------------------------------- */

template <int ONETYPE, int EFLAG, int NEWTON_PAIR, class flt_t, class acc_t>
void PairLJCutIntel::eval(const int vflag,
                          IntelBuffers<flt_t,acc_t> *buffers,
                          const ForceConst<flt_t> &fc,
                          const int astart, const int aend)
{
  const int inum = aend - astart;
  if (inum == 0) return;
  int nlocal, nall, minlocal;
  fix->get_buffern(nlocal, nall, minlocal);

  ATOM_T * _noalias const x = buffers->get_x();

  const int * _noalias const ilist = list->ilist;
  const int * _noalias const numneigh = list->numneigh;
  const int ** _noalias const firstneigh = (const int **)list->firstneigh;  // NOLINT
  const flt_t * _noalias const special_lj = fc.special_lj;
  const FC_PACKED1_T * _noalias const ljc12o = fc.ljc12o[0];
  const FC_PACKED2_T * _noalias const lj34 = fc.lj34[0];

  const int ntypes = atom->ntypes + 1;
  const int eatom = this->eflag_atom;

  // Determine how much data to transfer
  int f_stride;
  IP_PRE_get_transfern(NEWTON_PAIR, buffers, f_stride);

  int tc;
  FORCE_T * _noalias f_start;
  acc_t * _noalias ev_global;
  IP_PRE_get_buffers(buffers, fix, tc, f_start, ev_global);
  const int nthreads = tc;

  const bool mixed = ip_gnu::have_avx512<flt_t,acc_t>();
  const bool use_avx512 = mixed && !(EFLAG && eatom);
  // bonded styles add to the forces of each thread, so those must stay complete
  const bool local_ranges = mixed && NEWTON_PAIR && (nthreads > 1) && !atom->molecular;
  const bool use_chunks = use_avx512 && local_ranges;
  const bool new_chunks = local_ranges && ((neighbor->ago == 0) || !chunks.valid(nthreads, nall));
  if (new_chunks) chunks.setup(nthreads, nall);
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
      int iifrom, iip, iito, tid;
      IP_PRE_omp_stride_id(iifrom, iip, iito, tid, inum, nthreads);
      if (use_avx512 || local_ranges) {
        IP_PRE_omp_range(iifrom, iito, tid, inum, nthreads);
        iip = 1;
      }
      iifrom += astart;
      iito += astart;

      int foff;
      if (NEWTON_PAIR) foff = tid * f_stride - minlocal;
      else foff = -minlocal;
      FORCE_T * _noalias const f = f_start + foff;
      if (new_chunks) chunks.mark(tid, iifrom, iito, ilist, numneigh, firstneigh);
      if (use_chunks) chunks.clear(tid, (double *) f, 4);
      else if (NEWTON_PAIR) memset(f + minlocal, 0, f_stride * sizeof(FORCE_T));

      flt_t cutsq, lj1, lj2, lj3, lj4, offset;
      if (ONETYPE) {
        cutsq = ljc12o[_onetype].cutsq;
        lj1 = ljc12o[_onetype].lj1;
        lj2 = ljc12o[_onetype].lj2;
        lj3 = lj34[_onetype].lj3;
        lj4 = lj34[_onetype].lj4;
        offset = ljc12o[_onetype].offset;
      }
      #ifdef LMP_INTEL_GNU_AVX512
      if (use_avx512) {
        double evdwl = 0.0, virial[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        eval_avx512<ONETYPE,EFLAG,NEWTON_PAIR>(vflag, iifrom, iito, ilist, numneigh, firstneigh,
                                               (const float *) x, (double *) f,
                                               (const float *) ljc12o, (const float *) lj34,
                                               ONETYPE ? _onetype : 0, (const float *) special_lj,
                                               ntypes, evdwl, virial);
        if (EFLAG) oevdwl += evdwl;
        if (NEWTON_PAIR == 0 && vflag == VIRIAL_PAIR) {
          ov0 += virial[0];
          ov1 += virial[1];
          ov2 += virial[2];
          ov3 += virial[3];
          ov4 += virial[4];
          ov5 += virial[5];
        }
        iifrom = iito;
      }
      #endif
      for (int ii = iifrom; ii < iito; ii += iip) {
        const int i = ilist[ii];
        int itype, ptr_off;
        const FC_PACKED1_T * _noalias ljc12oi;
        const FC_PACKED2_T * _noalias lj34i;
        if (!ONETYPE) {
          itype = x[i].w;
          ptr_off = itype * ntypes;
          ljc12oi = ljc12o + ptr_off;
          lj34i = lj34 + ptr_off;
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

        #if defined(LMP_SIMD_COMPILER)
#if defined(USE_OMP_SIMD)
        #pragma omp simd reduction(+:fxtmp, fytmp, fztmp, fwtmp, sevdwl, \
                                   sv0, sv1, sv2, sv3, sv4, sv5)         \
          aligned(jlist,x,ljc12oi,special_lj,f,lj34i:64)
#endif
        #endif
        for (int jj = 0; jj < jnum; jj++) {
          flt_t forcelj, evdwl;
          forcelj = evdwl = (flt_t)0.0;

          int j, jtype, sbindex;
          if (!ONETYPE) {
            sbindex = jlist[jj] >> SBBITS & 3;
            j = jlist[jj] & NEIGHMASK;
          } else
            j = IP_PRE_dword_index(jlist[jj]);

          const flt_t delx = xtmp - x[j].x;
          const flt_t dely = ytmp - x[j].y;
          const flt_t delz = ztmp - x[j].z;
          if (!ONETYPE) {
            jtype = IP_PRE_dword_index(x[j].w);
            cutsq = ljc12oi[jtype].cutsq;
          }
          const flt_t rsq = delx * delx + dely * dely + delz * delz;

          #ifdef INTEL_VMASK
          if (rsq < cutsq) {
          #endif
            flt_t factor_lj;
            if (!ONETYPE) factor_lj = special_lj[sbindex];
            flt_t r2inv = 1.0 / rsq;
            flt_t r6inv = r2inv * r2inv * r2inv;
            #ifndef INTEL_VMASK
            if (rsq > cutsq) r6inv = (flt_t)0.0;
            #endif
            if (!ONETYPE) {
              lj1 = ljc12oi[jtype].lj1;
              lj2 = ljc12oi[jtype].lj2;
            }
            forcelj = r6inv * (lj1 * r6inv - lj2);
            flt_t fpair;
            if (!ONETYPE)
              fpair = factor_lj * forcelj * r2inv;
            else
              fpair = forcelj * r2inv;

            const flt_t fpx = fpair * delx;
            fxtmp += fpx;
            if (NEWTON_PAIR) f[j].x -= fpx;
            const flt_t fpy = fpair * dely;
            fytmp += fpy;
            if (NEWTON_PAIR) f[j].y -= fpy;
            const flt_t fpz = fpair * delz;
            fztmp += fpz;
            if (NEWTON_PAIR) f[j].z -= fpz;

            if (EFLAG) {
              if (!ONETYPE) {
                lj3 = lj34i[jtype].lj3;
                lj4 = lj34i[jtype].lj4;
                offset = ljc12oi[jtype].offset;
              }
              evdwl = r6inv * (lj3 * r6inv - lj4);
              #ifdef INTEL_VMASK
              evdwl -= offset;
              #else
              if (rsq < cutsq) evdwl -= offset;
              #endif
              if (!ONETYPE) evdwl *= factor_lj;
              sevdwl += evdwl;
              if (eatom) {
                fwtmp += (flt_t)0.5 * evdwl;
                if (NEWTON_PAIR)
                  f[j].w += (flt_t)0.5 * evdwl;
              }
            }

            if (NEWTON_PAIR == 0)
              IP_PRE_ev_tally_nborv(vflag, delx, dely, delz, fpx, fpy, fpz);
          #ifdef INTEL_VMASK
          } // if rsq
          #endif
        } // for jj
        if (NEWTON_PAIR) {
          f[i].x += fxtmp;
          f[i].y += fytmp;
          f[i].z += fztmp;
        } else {
          f[i].x = fxtmp;
          f[i].y = fytmp;
          f[i].z = fztmp;
        }

        IP_PRE_ev_tally_atom(NEWTON_PAIR, EFLAG, vflag, f, fwtmp);
      } // for ii

      if (use_chunks) {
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
      IP_PRE_fdotr_reduce_omp(NEWTON_PAIR && !use_chunks, nall, minlocal, nthreads, f_start,
                              f_stride, x, vflag, ov0, ov1, ov2, ov3,
                              ov4, ov5);
    } // end omp

    IP_PRE_fdotr_reduce(NEWTON_PAIR && !use_chunks, nall, nthreads, f_stride, vflag,
                        ov0, ov1, ov2, ov3, ov4, ov5);

    if (EFLAG || vflag) {
      if (NEWTON_PAIR == 0) {
        oevdwl *= (acc_t)0.5;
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
    fix->add_result_array(f_start, ev_global, eatom, use_chunks ? 2 : vflag);
  else
    fix->add_result_array(f_start, nullptr, 0, use_chunks ? 2 : 0);
}

/* ---------------------------------------------------------------------- */

void PairLJCutIntel::init_style()
{
  PairLJCut::init_style();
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
void PairLJCutIntel::pack_force_const(ForceConst<flt_t> &fc,
                                      IntelBuffers<flt_t,acc_t> *buffers)
{
  _onetype = 0;

  int tp1 = atom->ntypes + 1;
  fc.set_ntypes(tp1,memory);

  // Repeat cutsq calculation because done after call to init_style
  int mytypes = 0;
  for (int i = 1; i <= atom->ntypes; i++) {
    for (int j = i; j <= atom->ntypes; j++) {
      double cut;
      if (setflag[i][j] != 0 || (setflag[i][i] != 0 && setflag[j][j] != 0)) {
        cut = init_one(i,j);
        mytypes++;
        _onetype = i * tp1 + j;
      } else {
        cut = 0.0;
      }
      cutsq[i][j] = cutsq[j][i] = cut*cut;
    }
  }
  if (mytypes > 1 || atom->molecular) _onetype = 0;

  for (int i = 0; i < 4; i++) {
    fc.special_lj[i] = force->special_lj[i];
    fc.special_lj[0] = 1.0;
  }

  for (int i = 1; i < tp1; i++) {
    for (int j = 1; j < tp1; j++) {
      fc.ljc12o[i][j].lj1 = lj1[i][j];
      fc.ljc12o[i][j].lj2 = lj2[i][j];
      fc.lj34[i][j].lj3 = lj3[i][j];
      fc.lj34[i][j].lj4 = lj4[i][j];
      fc.ljc12o[i][j].cutsq = cutsq[i][j];
      fc.ljc12o[i][j].offset = offset[i][j];
    }
  }
}

/* ---------------------------------------------------------------------- */

template <class flt_t>
void PairLJCutIntel::ForceConst<flt_t>::set_ntypes(const int ntypes,
                                                   Memory *memory) {
  if (memory != nullptr) _memory = memory;
  if (ntypes != _ntypes) {
    if (_ntypes > 0) {
      _memory->destroy(ljc12o);
      _memory->destroy(lj34);
    }
    if (ntypes > 0) {
      _memory->create(ljc12o,ntypes,ntypes,"fc.c12o");
      _memory->create(lj34,ntypes,ntypes,"fc.lj34");
    }
  }
  _ntypes = ntypes;
}
