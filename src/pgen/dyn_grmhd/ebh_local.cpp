//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dyngr_tov.cpp
//  \brief Problem generator for TOV star. Only works when ADM is enabled.

#include <math.h>     // abs(), cos(), exp(), log(), NAN, pow(), sin(), sqrt()

#include <algorithm>
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "z4c/z4c.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "eos/primitive-solver/numtools_root.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "utils/tov/tov.hpp"
#include "utils/tov/tov_polytrope.hpp"
#include "utils/tov/tov_tabulated.hpp"
#include "utils/tov/tov_piecewise_poly.hpp"

#include <Kokkos_Random.hpp>

namespace {

struct PunctureParams {
  Real rho;
  Real P;
  Real mass;
  Real lapse;
  Real Ye;

  // Bondi solution parameters
  Real hinf;
  Real csq_inf;
  Real Macc;
  Real r_s;
  Real rho_s;
  Real csq_s;
  Real ursq_s;

  virtual ~PunctureParams() {}

  // This is a two-point Pade approximant that agrees with the sonic point and the
  // asymptotic limit
  KOKKOS_INLINE_FUNCTION
  Real ComputeApproximateRho(Real r) const {
    Real x = r_s/r;
    Real drho = rho_s - rho;
    Real L = rho*mass/(r_s*csq_inf*drho);

    return rho + drho*L*x/(1. + (L - 1.)*x);
  }
};

template<class TOVEOS>
struct PunctureParamsImpl : public PunctureParams {
  PunctureParamsImpl(ParameterInput* pin) : eos{pin} {}
  virtual ~PunctureParamsImpl() {}

  KOKKOS_INLINE_FUNCTION
  void GetSolutionAtPoint(Real x, Real y, Real z, Real& rho_x, Real& P_x, Real& Wvx,
                          Real& Wvy, Real& Wvz) const {
    Real rsqr = x*x + y*y + z*z;
    Real r = Kokkos::sqrt(rsqr);
    
    // The Bondi similarity solution is
    // \alpha_c r^2 \rho u^r = Macc
    //   h u_t = h_\infty
    // We can recast this as
    //   -h(\rho) \alpha_c \sqrt{1 - 2M/r + (Macc/\alpha_c r^2 \rho)^2} = h_\infty,
    // then solve for \rho.
    auto f = [&](Real rho_sol) {
      Real e_sol = eos.template GetEFromRho<tov::LocationTag::Device>(rho_sol);
      Real P_sol = eos.template GetPFromRho<tov::LocationTag::Device>(rho_sol);
      Real h_sol = (e_sol + P_sol)/rho_sol;

      Real ur = Macc/(lapse*rsqr*rho_sol);

      return h_sol*h_sol*((1.0 - 2*mass/r) + ur*ur) - hinf*hinf;
    };

    Real lb, ub;
    if (r > r_s) {
      // There are two possible roots to the solution outside the sonic point. We could
      // attempt to classify them, but for many situations we can compute an approximate
      // solution using a two-point Pade approximant.
      lb = ComputeApproximateRho(r);
      ub = rho_s;
    } else {
      lb = rho_s;
      ub = rho_s*(r_s*r_s/rsqr);
    }

    bool result = root.FalsePosition(f, lb, ub, rho_x, 1e-13);

    P_x = eos.template GetPFromRho<tov::LocationTag::Device>(rho_x);
    Real betar = lapse*2*mass/(r + 2*mass);
    Real ur = Macc/(lapse*rsqr*rho_x);
    Real H = mass/r;
    Real ut = (1. + (1. + 2*H)*ur*ur)/(lapse*(Kokkos::sqrt(1. - 2*H + ur*ur) - 2*H*ur));
    Wvx = (ur + betar*ut)*x/r;
    Wvy = (ur + betar*ut)*y/r;
    Wvz = (ur + betar*ut)*z/r;
  }

  TOVEOS eos;
  NumTools::Root root;
};

PunctureParams* pparams;

} // namespace

template<class TOVEOS>
void FixedBC(Mesh *pm);

void FinalizeEBH(ParameterInput* pin, Mesh *pm) {
  if (pparams != nullptr) {
    delete pparams;
  }
}

// Compute the constants needed for the relativistic Bondi solution.
template<class TOVEOS>
void ComputeBondiSolution(TOVEOS& eos) {
  // Compute the enthalpy at infinity
  Real e = eos.template GetEFromRho<tov::LocationTag::Host>(pparams->rho);
  pparams->hinf = (e + pparams->P)/pparams->rho;
  pparams->csq_inf = eos.template
                     GetSoundSpeedSquaredFromRho<tov::LocationTag::Host>(pparams->rho);

  // Now perform a root solve to get the rest-mass density at the sonic point.
  // The enthalpy satisfies
  //   h_\infty = h(\rho_s)/\sqrt{1 + 3c_s^2(\rho_s)},
  // so we use this to construct a root function.
  Real lb = pparams->rho;
  Real ub = 2*pparams->rho;
  auto root = NumTools::Root();
  Real rho_s;

  auto froot = [&] (Real rho) -> Real {
    Real e = eos.template GetEFromRho<tov::LocationTag::Host>(rho);
    Real P = eos.template GetPFromRho<tov::LocationTag::Host>(rho);
    Real csq = eos.template GetSoundSpeedSquaredFromRho<tov::LocationTag::Host>(rho);

    return (e + P)/(rho*Kokkos::sqrt(1.0 + 3*csq)) - pparams->hinf;
  };

  auto hcomp = [&] (Real rho) -> Real {
    Real e = eos.template GetEFromRho<tov::LocationTag::Host>(rho);
    Real P = eos.template GetPFromRho<tov::LocationTag::Host>(rho);

    return (e + P)/rho;
  };

  // We must have dh/d\rho > 0 for the EOS to be causal. Similarly, we can bound
  // h_s <= 2hinf by causality, so we can find an upper bound
  // by doubling the density until the enthalpy is greater than 2 hinf.
  while (hcomp(ub) < 2*pparams->hinf) {
    ub *= 2;
  }

  bool result = root.FalsePosition(froot, lb, ub, rho_s, 1e-13);

  // Now compute the other variables at the sonic point.
  Real csq_s = eos.template GetSoundSpeedSquaredFromRho<tov::LocationTag::Host>(rho_s);
  Real ursq_s = csq_s/(1.0 + 3*csq_s);
  Real r_s = 1.0/(2*ursq_s)*pparams->mass;

  pparams->csq_s = csq_s;
  pparams->ursq_s = ursq_s;
  pparams->rho_s = rho_s;
  pparams->r_s = r_s;

  // Get the mass accretion rate
  pparams->Macc = -pparams->lapse*r_s*r_s*rho_s*Kokkos::sqrt(ursq_s);

  // Print out information
  if (global_variable::my_rank == 0) {
    std::cout << "Bondi parameters: \n"
              << "--------------------\n"
              << "  rho     = " << pparams->rho << "\n"
              << "  P       = " << pparams->P << "\n"
              << "  mass    = " << pparams->mass << "\n"
              << "  alpha_c = " << pparams->lapse << "\n";
    std::cout << "Bondi solution: \n"
              << "--------------------\n"
              << "  hinf    = " << pparams->hinf << "\n"
              << "  Macc    = " << pparams->Macc << "\n"
              << "  rho_s   = " << pparams->rho_s << "\n"
              << "  r_s     = " << pparams->r_s << "\n";
  }
}

template<class TOVEOS>
void SetupPuncture(ParameterInput *pin, Mesh* pmy_mesh_, const bool restart) {
  Real rho = pin->GetOrAddReal("problem", "rhoc", 1.28e-3);
  Real mass = pin->GetOrAddReal("problem", "mass", 1.0e-3);
  Real lapse = pin->GetOrAddReal("problem", "lapse", 1.0);

  pparams = new PunctureParamsImpl<TOVEOS>(pin);

  pparams->rho = rho;
  pparams->mass = mass;
  pparams->lapse = lapse;

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  // Use the TOV solver with the specified EOS.
  TOVEOS eos{pin};

  Real P = eos.template GetPFromRho<tov::LocationTag::Host>(rho);
  pparams->P = P;
  Real Ye = 0.0;
  constexpr bool use_ye = tov::UsesYe<TOVEOS>;
  if constexpr (use_ye) {
    Ye = eos.template GetYeFromRho<tov::LocationTag::Host>(rho);
    pparams->Ye = Ye;
  }

  ComputeBondiSolution(eos);

  // Don't update the solution, just return.
  if (restart) {
    return;
  }

  //auto& u0_ = pmbp->pmhd->u0;
  auto& w0_ = pmbp->pmhd->w0;
  int& nvars_ = pmbp->pmhd->nmhd;
  int& nscal_ = pmbp->pmhd->nscalars;

  // Capture variables for kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;
  int &js = indcs.js;
  int &ks = indcs.ks;
  int &ie = indcs.ie;
  int &je = indcs.je;
  int &ke = indcs.ke;
  int nmb1 = pmbp->nmb_thispack - 1;

  auto& params_ = *dynamic_cast<PunctureParamsImpl<TOVEOS>*>(pparams);

  auto &size = pmbp->pmb->mb_size;
  auto &adm = pmbp->padm->adm;
  Kokkos::Random_XorShift64_Pool<> rand_pool64(pmbp->gids);
  par_for("pgen_tov1", DevExeSpace(), 0, nmb1, 0, (n3-1), 0, (n2-1), 0, (n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    // Use Schwarzschild in KS coordinates
    // Need radial coordinate to find psi4
    Real r = sqrt(SQR(x1v) + SQR(x2v) + SQR(x3v));
    const Real eps = 1e-3*mass;
    if (r < eps) {
      r = 0.5*(eps + r*r/eps);
    }
    Real l[3] = {x1v/r, x2v/r, x3v/r};
    Real H = mass/r;
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        adm.g_dd(m,a,b,k,j,i) = 2*H*l[a]*l[b];
      }
    }
    adm.g_dd(m,0,0,k,j,i) += 1.0;
    adm.g_dd(m,1,1,k,j,i) += 1.0;
    adm.g_dd(m,2,2,k,j,i) += 1.0;

    // We rescale the lapse based on the expected lapse of the center of the star.
    Real alpha = lapse/Kokkos::sqrt(1.0 + 2*H);
    adm.alpha(m,k,j,i) = alpha;

    for (int a = 0; a < 3; a++) {
      adm.beta_u(m,a,k,j,i) = 2.*lapse*H/(1. + 2*H)*l[a];
    }

    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        adm.vK_dd(m,a,b,k,j,i) = 2*H/(r*Kokkos::sqrt(1. + 2*H))*(((a == b) ? 1.0 : 0.0) -
                                                (2. + H)*l[a]*l[b]);
      }
    }

    // Set hydrodynamic quantities
    if (r <= 2*mass) {
      w0_(m,IDN,k,j,i) = 0.0;
      w0_(m,IPR,k,j,i) = 0.0;
      w0_(m,IVX,k,j,i) = 0.0;
      w0_(m,IVY,k,j,i) = 0.0;
      w0_(m,IVZ,k,j,i) = 0.0;
    } else {
      Real rho_x, P_x, Wvx, Wvy, Wvz;
      params_.GetSolutionAtPoint(x1v, x2v, x3v, rho_x, P_x, Wvx, Wvy, Wvz);
      w0_(m,IDN,k,j,i) = rho_x;
      w0_(m,IPR,k,j,i) = P_x;
      w0_(m,IVX,k,j,i) = Wvx;
      w0_(m,IVY,k,j,i) = Wvy;
      w0_(m,IVZ,k,j,i) = Wvz;
    }
    auto &nvars = nvars_;
    auto &nscal = nscal_;
    auto &eos_ = eos;
    auto &rho_ = rho;
    constexpr bool use_ye_ = use_ye;
    if constexpr (use_ye_) {
      if (nscal >= 1) {
        w0_(m,nvars,k,j,i) = eos_.template GetYeFromRho<tov::LocationTag::Device>(rho_);
      }
    }
  });

  // parse some parameters
  Real b_norm = pin->GetOrAddReal("problem", "b_norm", 0.0);

  // compute magnetic field for all faces
  int nmb = pmbp->nmb_thispack;
  auto &b0 = pmbp->pmhd->b0;
  par_for("pgen_Bfc", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    b0.x1f(m,k,j,i) = 0.0;
    b0.x2f(m,k,j,i) = 0.0;
    b0.x3f(m,k,j,i) = b_norm;

    // Include extra face-component at edge of block in each direction
    if (i==ie) {
      b0.x1f(m,k,j,i+1) = 0.0;
    }
    if (j==je) {
      b0.x2f(m,k,j+1,i) = 0.0;
    }
    if (k==ke) {
      b0.x3f(m,k+1,j,i) = b_norm;
    }
  });

  // Compute cell-centered fields
  auto &bcc_ = pmbp->pmhd->bcc0;
  par_for("pgen_Bcc", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // cell-centered fields are simple linear average of face-centered fields
    Real& w_bx = bcc_(m,IBX,k,j,i);
    Real& w_by = bcc_(m,IBY,k,j,i);
    Real& w_bz = bcc_(m,IBZ,k,j,i);
    w_bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
    w_by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
    w_bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
  });
}

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//  \brief Sets initial conditions for TOV star in DynGRMHD
//  Compile with '-D PROBLEM=dyngr_tov' to enroll as user-specific problem generator

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (!pmbp->pcoord->is_dynamical_relativistic) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "TOV star problem can only be run when <adm> block is present"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  pgen_final_func = &FinalizeEBH;

  // Select the right TOV template based on the EOS we need.
  if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_ideal) {
    user_bcs_func = &FixedBC<tov::PolytropeEOS>;
    SetupPuncture<tov::PolytropeEOS>(pin, pmy_mesh_, restart);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_compose) {
    user_bcs_func = &FixedBC<tov::TabulatedEOS>;
    SetupPuncture<tov::TabulatedEOS>(pin, pmy_mesh_, restart);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_hybrid) {
    user_bcs_func = &FixedBC<tov::TabulatedEOS>;
    SetupPuncture<tov::TabulatedEOS>(pin, pmy_mesh_, restart);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_piecewise_poly) {
    user_bcs_func = &FixedBC<tov::PiecewisePolytropeEOS>;
    SetupPuncture<tov::PiecewisePolytropeEOS>(pin, pmy_mesh_, restart);
  } else {
    std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Unknown EOS requested for TOV star problem" << std::endl
              << "Defaulting to fixed polytropic EOS" << std::endl;
    SetupPuncture<tov::PolytropeEOS>(pin, pmy_mesh_, restart);
  }

  pmbp->pcoord->UpdateExcisionMasks();

  // Once we've recomputed the Bondi solution, we don't need to update anything else.
  if (restart) {
    return;
  }

  // Mesh block info for loop limits
  auto &indcs = pmy_mesh_->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;

  // Convert primitives to conserved
  pmbp->pdyngr->PrimToConInit(0, (n1-1), 0, (n2-1), 0, (n3-1));

  if (pmbp->pz4c != nullptr) {
    switch (indcs.ng) {
      case 2: pmbp->pz4c->ADMToZ4c<2>(pmbp, pin);
              pmbp->pz4c->ADMConstraints<2>(pmbp);
              break;
      case 3: pmbp->pz4c->ADMToZ4c<3>(pmbp, pin);
              pmbp->pz4c->ADMConstraints<3>(pmbp);
              break;
      case 4: pmbp->pz4c->ADMToZ4c<4>(pmbp, pin);
              pmbp->pz4c->ADMConstraints<4>(pmbp);
              break;
    }
  }

  return;
}

template<class TOVEOS>
void FixedBC(Mesh *pm) {
  auto &indcs = pm->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;  int &ie  = indcs.ie;
  int &js = indcs.js;  int &je  = indcs.je;
  int &ks = indcs.ks;  int &ke  = indcs.ke;
  auto &mb_bcs = pm->pmb_pack->pmb->mb_bcs;

  auto w0_ = pm->pmb_pack->pmhd->w0;

  int nmb = pm->pmb_pack->nmb_thispack;
  int nvar = w0_.extent_int(1);
  int& nscal_ = pm->pmb_pack->pmhd->nscalars;
  auto &size = pm->pmb_pack->pmb->mb_size;

  constexpr bool use_ye = tov::UsesYe<TOVEOS>;
  auto& params_ = *dynamic_cast<PunctureParamsImpl<TOVEOS>*>(pparams);

  // Enforce initial conditions on primitive variables; leave magnetic field alone.
  // We call the C2P to ensure that we get the updated cell-centered field.
  pm->pmb_pack->pdyngr->ConToPrimBC(is-ng, is-1, 0, (n2-1), 0, (n3-1));
  pm->pmb_pack->pdyngr->ConToPrimBC(ie+1, ie+ng, 0, (n2-1), 0, (n3-1));
  par_for("x1_bcs", DevExeSpace(), 0, (nmb-1), 0, (n3-1), 0, (n2-1), 0, (ng-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x1v = CellCenterX(-i-1, indcs.nx1, x1min, x1max);
      Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);
      Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

      Real rho, P, Ye, Wvx, Wvy, Wvz;
      params_.GetSolutionAtPoint(x1v, x2v, x3v, rho, P, Wvx, Wvy, Wvz);
      w0_(m, IDN, k, j, is-i-1) = rho;
      w0_(m, IVX, k, j, is-i-1) = Wvx;
      w0_(m, IVY, k, j, is-i-1) = Wvy;
      w0_(m, IVZ, k, j, is-i-1) = Wvz;
      w0_(m, IPR, k, j, is-i-1) = P;
      int nscal = nscal_;
      constexpr bool use_ye_ = use_ye;
      if constexpr (use_ye_) {
        if (nscal > 0) {
          w0_(m, IYF, k, j, is-i-1) = params_.eos.template
                                      GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x1v = CellCenterX(ie+i+1-is, indcs.nx1, x1min, x1max);
      Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);
      Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

      Real rho, P, Ye, Wvx, Wvy, Wvz;
      params_.GetSolutionAtPoint(x1v, x2v, x3v, rho, P, Wvx, Wvy, Wvz);
      w0_(m, IDN, k, j, ie+i+1) = rho;
      w0_(m, IVX, k, j, ie+i+1) = Wvx;
      w0_(m, IVY, k, j, ie+i+1) = Wvy;
      w0_(m, IVZ, k, j, ie+i+1) = Wvz;
      w0_(m, IPR, k, j, ie+i+1) = P;
      int nscal = nscal_;
      constexpr bool use_ye_ = use_ye;
      if constexpr (use_ye_) {
        if (nscal > 0) {
          w0_(m, IYF, k, j, ie+i+1) = params_.eos.template
                                      GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    }
  });
  pm->pmb_pack->pdyngr->PrimToConInit(is-ng, is-1, 0, (n2-1), 0, (n3-1));
  pm->pmb_pack->pdyngr->PrimToConInit(ie+1, ie+ng, 0, (n2-1), 0, (n3-1));

  pm->pmb_pack->pdyngr->ConToPrimBC(0, (n1-1), js-ng, js-1, 0, (n3-1));
  pm->pmb_pack->pdyngr->ConToPrimBC(0, (n1-1), je+1, je+ng, 0, (n3-1));
  par_for("x2_bcs", DevExeSpace(), 0, (nmb-1), 0, (n3-1), 0, (ng-1), 0, (n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);
      Real x2v = CellCenterX(-j-1, indcs.nx2, x2min, x2max);
      Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

      Real rho, P, Ye, Wvx, Wvy, Wvz;
      params_.GetSolutionAtPoint(x1v, x2v, x3v, rho, P, Wvx, Wvy, Wvz);
      w0_(m, IDN, k, js-j-1, i) = rho;
      w0_(m, IVX, k, js-j-1, i) = Wvx;
      w0_(m, IVY, k, js-j-1, i) = Wvy;
      w0_(m, IVZ, k, js-j-1, i) = Wvz;
      w0_(m, IPR, k, js-j-1, i) = P;
      int nscal = nscal_;
      constexpr bool use_ye_ = use_ye;
      if constexpr (use_ye_) {
        if (nscal > 0) {
          w0_(m, IYF, k, js-j-1, i) = params_.eos.template
                                      GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);
      Real x2v = CellCenterX(je+j+1-js, indcs.nx2, x2min, x2max);
      Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

      Real rho, P, Ye, Wvx, Wvy, Wvz;
      params_.GetSolutionAtPoint(x1v, x2v, x3v, rho, P, Wvx, Wvy, Wvz);
      w0_(m, IDN, k, je+j+1, i) = rho;
      w0_(m, IVX, k, je+j+1, i) = Wvx;
      w0_(m, IVY, k, je+j+1, i) = Wvy;
      w0_(m, IVZ, k, je+j+1, i) = Wvz;
      w0_(m, IPR, k, je+j+1, i) = P;
      int nscal = nscal_;
      constexpr bool use_ye_ = use_ye;
      if constexpr (use_ye_) {
        if (nscal > 0) {
          w0_(m, IYF, k, je+j+1, i) = params_.eos.template
                                      GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    }
  });
  pm->pmb_pack->pdyngr->PrimToConInit(0, (n1-1), js-ng, js-1, 0, (n3-1));
  pm->pmb_pack->pdyngr->PrimToConInit(0, (n1-1), je+1, je+ng, 0, (n3-1));

  pm->pmb_pack->pdyngr->ConToPrimBC(0, (n1-1), 0, (n2-1), ks-ng, ks-1);
  pm->pmb_pack->pdyngr->ConToPrimBC(0, (n1-1), 0, (n2-1), ke+1, ke+ng);
  par_for("x3_bcs", DevExeSpace(), 0, (nmb-1), 0, (ng-1), 0, (n2-1), 0, (n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);
      Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);
      Real x3v = CellCenterX(-k-1, indcs.nx3, x3min, x3max);

      Real rho, P, Ye, Wvx, Wvy, Wvz;
      params_.GetSolutionAtPoint(x1v, x2v, x3v, rho, P, Wvx, Wvy, Wvz);
      w0_(m, IDN, ks-k-1, j, i) = rho;
      w0_(m, IVX, ks-k-1, j, i) = Wvx;
      w0_(m, IVY, ks-k-1, j, i) = Wvy;
      w0_(m, IVZ, ks-k-1, j, i) = Wvz;
      w0_(m, IPR, ks-k-1, j, i) = P;
      int nscal = nscal_;
      constexpr bool use_ye_ = use_ye;
      if constexpr (use_ye_) {
        if (nscal > 0) {
          w0_(m, IYF, ks-k-1, j, i) = params_.eos.template
                                      GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);
      Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);
      Real x3v = CellCenterX(ke+k+1-ks, indcs.nx3, x3min, x3max);

      Real rho, P, Ye, Wvx, Wvy, Wvz;
      params_.GetSolutionAtPoint(x1v, x2v, x3v, rho, P, Wvx, Wvy, Wvz);
      w0_(m, IDN, ke+k+1, j, i) = rho;
      w0_(m, IVX, ke+k+1, j, i) = Wvx;
      w0_(m, IVY, ke+k+1, j, i) = Wvy;
      w0_(m, IVZ, ke+k+1, j, i) = Wvz;
      w0_(m, IPR, ke+k+1, j, i) = P;
      int nscal = nscal_;
      constexpr bool use_ye_ = use_ye;
      if constexpr (use_ye_) {
        if (nscal > 0) {
          w0_(m, IYF, ke+k+1, j, i) = params_.eos.template
                                      GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    }
  });
  pm->pmb_pack->pdyngr->PrimToConInit(0, (n1-1), 0, (n2-1), ks-ng, ks-1);
  pm->pmb_pack->pdyngr->PrimToConInit(0, (n1-1), 0, (n2-1), ke+1, ke+ng);

}
