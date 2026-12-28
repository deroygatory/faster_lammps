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

#include "npair_bin.h"

#include "atom.h"
#include "atom_vec.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "molecule.h"
#include "my_page.h"
#include "neigh_list.h"
#include "neighbor.h"

#include <cmath>

using namespace LAMMPS_NS;
using namespace NeighConst;

/* ---------------------------------------------------------------------- */

template<int HALF, int NEWTON, int TRI, int SIZE, int ATOMONLY>
NPairBin<HALF, NEWTON, TRI, SIZE, ATOMONLY>::NPairBin(LAMMPS *lmp) : NPair(lmp) {}

/* ----------------------------------------------------------------------
   Full:
     binned neighbor list construction for all neighbors
     every neighbor pair appears in list of both atoms i and j
   Half + Newtoff:
     binned neighbor list construction with partial Newton's 3rd law
     each owned atom i checks own bin and other bins in stencil
     pair stored once if i,j are both owned and i < j
     pair stored by me if j is ghost (also stored by proc owning j)
   Half + Newton:
     binned neighbor list construction with full Newton's 3rd law
     each owned atom i checks its own bin and other bins in Newton stencil
     every pair stored exactly once by some processor
------------------------------------------------------------------------- */

template<int HALF, int NEWTON, int TRI, int SIZE, int ATOMONLY>
void NPairBin<HALF, NEWTON, TRI, SIZE, ATOMONLY>::build(NeighList *list)
{
  int i, j, k, m, n, itype, ibin, which, imol, iatom, ncand;
  tagint itag, jtag, tagprev;
  double xtmp, ytmp, ztmp, delx, dely, delz, rsq, radsum, cut, cutsq;
  int *neighptr;

  // atoms in the order of the bins and of the linked list of each bin

  struct BinAtom {
    double x, y, z;
    int j, type;
  };

  const double delta = 0.01 * force->angstrom;

  double **x = atom->x;
  double *radius = atom->radius;
  int *type = atom->type;
  int *mask = atom->mask;
  tagint *tag = atom->tag;
  tagint *molecule = atom->molecule;
  tagint **special = atom->special;
  int **nspecial = atom->nspecial;
  int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;
  if (includegroup) nlocal = atom->nfirst;

  int *molindex = atom->molindex;
  int *molatom = atom->molatom;
  Molecule **onemols = atom->avec->onemols;

  int history = list->history;
  int mask_history = 1 << HISTBITS;

  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;
  MyPage<int> *ipage = list->ipage;

  int inum = 0;
  ipage->reset();

  BinAtom *binatoms;
  int *binfirst, *cand, *rangelo, *rangehi;
  memory->create(binatoms, nall, "npair:binatoms");
  memory->create(binfirst, mbins + 1, "npair:binfirst");
  memory->create(cand, nall, "npair:cand");
  memory->create(rangelo, nstencil, "npair:rangelo");
  memory->create(rangehi, nstencil, "npair:rangehi");

  m = 0;
  for (ibin = 0; ibin < mbins; ibin++) {
    binfirst[ibin] = m;
    for (j = binhead[ibin]; j >= 0; j = bins[j])
      binatoms[m++] = {x[j][0], x[j][1], x[j][2], j, type[j]};
  }
  binfirst[mbins] = m;

  // merge consecutive bins of the stencil into ranges

  int nrange = 0;
  for (k = 0; k < nstencil; k++) {
    if ((k == 0) || (stencil[k] != stencil[k-1] + 1)) rangelo[nrange++] = stencil[k];
    rangehi[nrange-1] = stencil[k] + 1;
  }

  for (i = 0; i < nlocal; i++) {
    n = 0;
    neighptr = ipage->vget();

    itag = tag[i];
    itype = type[i];
    xtmp = x[i][0];
    ytmp = x[i][1];
    ztmp = x[i][2];

    // list of special neighbors of atom i

    const tagint *ispecial = nullptr;
    const int *inspecial = nullptr;
    tagprev = 0;
    if (!ATOMONLY) {
      if (molecular == Atom::TEMPLATE) {
        imol = molindex[i];
        iatom = molatom[i];
        tagprev = tag[i] - iatom - 1;
        if ((imol >= 0) && onemols[imol]->special) {
          ispecial = onemols[imol]->special[iatom];
          inspecial = onemols[imol]->nspecial[iatom];
        }
      } else if (molecular != Atom::ATOMIC) {
        ispecial = special[i];
        inspecial = nspecial[i];
      }
    }

    ibin = atom2bin[i];

    // find all atoms within the cutoff first
    // no branch on the result, since it is hard to predict

    ncand = 0;
    const double *const cutsqi = cutneighsq[itype];

    for (k = 0; k < nrange; k++) {
      m = binfirst[ibin + rangelo[k]];
      if (HALF && NEWTON && (!TRI) && (k == 0)) {
        // Half neighbor list, newton on, orthonormal
        // first bin is i's bin, loop over rest of its atoms, ghosts are at the end
        while (binatoms[m].j != i) m++;
        m++;
      }
      const int mend = binfirst[ibin + rangehi[k]];

      for (; m < mend; m++) {
        const BinAtom &b = binatoms[m];
        delx = xtmp - b.x;
        dely = ytmp - b.y;
        delz = ztmp - b.z;
        rsq = delx * delx + dely * dely + delz * delz;
        if (SIZE) {
          cut = radius[i] + radius[b.j] + skin;
          cutsq = cut * cut;
        } else
          cutsq = cutsqi[b.type];
        cand[ncand] = m;
        ncand += (rsq <= cutsq);
      }
    }

    for (k = 0; k < ncand; k++) {
      const BinAtom &b = binatoms[cand[k]];
      j = b.j;

      if (!HALF) {
        // Full neighbor list
        // only skip i = j
        if (i == j) continue;
      } else if (!NEWTON) {
        // Half neighbor list, newton off
        // only store pair if i < j
        // stores own/own pairs only once
        // stores own/ghost pairs on both procs
        if (j <= i) continue;
      } else if (TRI) {
        // for triclinic, bin stencil is full in all 3 dims
        // must use itag/jtag to eliminate half the I/J interactions
        // cannot use I/J exact coord comparison
        //   b/c transforming orthog -> lambda -> orthog for ghost atoms
        //   with an added PBC offset can shift all 3 coords by epsilon
        if (j <= i) continue;
        if (j >= nlocal) {
          jtag = tag[j];
          if (itag > jtag) {
            if ((itag + jtag) % 2 == 0) continue;
          } else if (itag < jtag) {
            if ((itag + jtag) % 2 == 1) continue;
          } else {
            if (fabs(b.z - ztmp) > delta) {
              if (b.z < ztmp) continue;
            } else if (fabs(b.y - ytmp) > delta) {
              if (b.y < ytmp) continue;
            } else {
              if (b.x < xtmp) continue;
            }
          }
        }
      } else {
        // Half neighbor list, newton on, orthonormal
        // store every pair for every bin in stencil, except for i's bin
        // if j is owned atom, store it, since j is beyond i in linked list
        // if j is ghost, only store if j coords are "above and to the "right" of i
        if ((j >= nlocal) && (cand[k] < binfirst[ibin + 1])) {
          if (b.z < ztmp) continue;
          if (b.z == ztmp) {
            if (b.y < ytmp) continue;
            if (b.y == ytmp && b.x < xtmp) continue;
          }
        }
      }

      if (exclude && exclusion(i, j, itype, b.type, mask, molecule)) continue;

      delx = xtmp - b.x;
      dely = ytmp - b.y;
      delz = ztmp - b.z;

      if (SIZE && history) {
        rsq = delx * delx + dely * dely + delz * delz;
        radsum = radius[i] + radius[j];
        if (rsq < (radsum * radsum)) j = j ^ mask_history;
      }

      if (!ATOMONLY && ispecial) {
        which = find_special(ispecial, inspecial, tag[b.j] - tagprev);
        if ((which != 0) && !domain->minimum_image_check(delx, dely, delz)) {
          if (which < 0) continue;
          j = j ^ (which << SBBITS);
        }
      }
      neighptr[n++] = j;
    }

    ilist[inum++] = i;
    firstneigh[i] = neighptr;
    numneigh[i] = n;
    ipage->vgot(n);
    if (ipage->status()) error->one(FLERR, Error::NOLASTLINE, "Neighbor list overflow, boost neigh_modify one" + utils::errorurl(36));
  }

  memory->destroy(binatoms);
  memory->destroy(binfirst);
  memory->destroy(cand);
  memory->destroy(rangelo);
  memory->destroy(rangehi);

  list->inum = inum;
  if (!HALF) list->gnum = 0;
}

namespace LAMMPS_NS {
template class NPairBin<0,1,0,0,0>;
template class NPairBin<1,0,0,0,0>;
template class NPairBin<1,1,0,0,0>;
template class NPairBin<1,1,1,0,0>;
template class NPairBin<0,1,0,1,0>;
template class NPairBin<1,0,0,1,0>;
template class NPairBin<1,1,0,1,0>;
template class NPairBin<1,1,1,1,0>;
template class NPairBin<0,1,0,0,1>;
template class NPairBin<1,0,0,0,1>;
template class NPairBin<1,1,0,0,1>;
template class NPairBin<1,1,1,0,1>;
template class NPairBin<0,1,0,1,1>;
template class NPairBin<1,0,0,1,1>;
template class NPairBin<1,1,0,1,1>;
template class NPairBin<1,1,1,1,1>;
}
