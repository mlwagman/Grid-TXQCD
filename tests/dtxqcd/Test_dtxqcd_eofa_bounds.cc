// Test_dtxqcd_eofa_bounds:
//
// EOFA-identity bounds check for the doubled DTXQCD operator.
//
// The standard DWF EOFA identity is
//
//   det(D_light)/det(D_PV) = det(1 - K),      K = (D_light - D_PV)·D_PV^{-1}
//
// and Chen-Christ-Zhang rewrite the RHS as a positive Gaussian PF integral
// via the L/R heatbath.  That rewrite is provably positive iff
//
//   spectral_radius(K)  <  1
//
// (equivalently: the eigenvalues of (1 - K) lie in an open half-plane
// bounded away from zero, so det(1 - K) is a positive real).  If the
// bound is violated, the HMC Gaussian silently samples |det(1 - K)| and
// drops the sign — same sign problem we already have with the rational
// PF, dressed up.
//
// For DTXQCD this bound is what would tell us whether porting the code
// to DWF-EOFA can actually cure the small-λ sign problem or would just
// hide it.  This test evaluates spectral_radius(K_48) over equilibrium
// aux draws at each λ, with M48_PV = M48 at aux = 0 (the DTXQCD-QCD
// Fierz baseline).  |K_48| < 1 at all λ ⇒ EOFA identity holds ⇒ sign-
// free representation is possible.  |K_48| ≥ 1 at small λ ⇒ EOFA won't
// save us; the sign problem is a real feature of the doubled operator.
//
// Env knobs:
//   LAMBDA        (default 1.0)  aux draw scale (variance = 1/λ²)
//   MASS          (default -0.245) production light mass
//   CSW           (default 1.24930970916466) production csw
//   N_AUX         (default 4)    number of independent aux draws
//   N_POW_ITER    (default 60)   power-iteration depth per draw
//   CG_TOL        (default 1e-6) tolerance for M48_PV^{-1} solves
//   PV_LAMBDA     (default 0)    if > 0, use aux at 1/PV_LAMBDA² as PV
//                                regulator (heavy-aux); default 0 means
//                                aux=0 for M48_PV.
//   SIGMA         (default 0)    saddle-shift for aux draw (Σ in
//                                FillAuxFields; 0 gives Gaussian only).
//
// Usage:
//   LAMBDA=0.1 N_AUX=4 ./Test_dtxqcd_eofa_bounds --grid 4.4.4.4 --mpi 1.1.1.1

#include <Grid/Grid.h>
#include <Grid/qcd/action/dtxqcd/Dtxqcd.h>
#include <Grid/qcd/action/dtxqcd/DTXQCDWilsonCloverFermionEO.h>

using namespace Grid;

// Vector-space helpers on DTXQCDFermionDoubled.
inline RealD DoubledNorm2(const DTXQCDFermionDoubled &x) {
  RealD s = 0.0;
  for (int a = 0; a < DtxqcdNf; ++a) {
    s += norm2(x.upper.f[a]);
    s += norm2(x.lower.f[a]);
  }
  return s;
}

inline ComplexD DoubledInner(const DTXQCDFermionDoubled &x,
                             const DTXQCDFermionDoubled &y) {
  ComplexD z = 0.0;
  for (int a = 0; a < DtxqcdNf; ++a) {
    z += innerProduct(x.upper.f[a], y.upper.f[a]);
    z += innerProduct(x.lower.f[a], y.lower.f[a]);
  }
  return z;
}

inline void DoubledScale(DTXQCDFermionDoubled &x, RealD s) {
  for (int a = 0; a < DtxqcdNf; ++a) {
    x.upper.f[a] = s * x.upper.f[a];
    x.lower.f[a] = s * x.lower.f[a];
  }
}

inline void DoubledCopy(DTXQCDFermionDoubled &dst,
                        const DTXQCDFermionDoubled &src) {
  for (int a = 0; a < DtxqcdNf; ++a) {
    dst.upper.f[a] = src.upper.f[a];
    dst.lower.f[a] = src.lower.f[a];
  }
}

inline void DoubledAxpy(DTXQCDFermionDoubled &y, RealD a,
                        const DTXQCDFermionDoubled &x,
                        const DTXQCDFermionDoubled &b) {
  // y = a*x + b
  for (int i = 0; i < DtxqcdNf; ++i) {
    y.upper.f[i] = a * x.upper.f[i] + b.upper.f[i];
    y.lower.f[i] = a * x.lower.f[i] + b.lower.f[i];
  }
}

inline void DoubledSub(DTXQCDFermionDoubled &r,
                       const DTXQCDFermionDoubled &a,
                       const DTXQCDFermionDoubled &b) {
  for (int i = 0; i < DtxqcdNf; ++i) {
    r.upper.f[i] = a.upper.f[i] - b.upper.f[i];
    r.lower.f[i] = a.lower.f[i] - b.lower.f[i];
  }
}

inline void DoubledZero(DTXQCDFermionDoubled &x) {
  for (int i = 0; i < DtxqcdNf; ++i) {
    x.upper.f[i] = Zero();
    x.lower.f[i] = Zero();
  }
}

inline void DoubledNormalize(DTXQCDFermionDoubled &x) {
  RealD n = std::sqrt(DoubledNorm2(x));
  if (n < 1e-30) return;
  DoubledScale(x, 1.0 / n);
}

inline void DoubledGaussian(GridParallelRNG &pRNG, DTXQCDFermionDoubled &x) {
  for (int a = 0; a < DtxqcdNf; ++a) {
    gaussian(pRNG, x.upper.f[a]);
    gaussian(pRNG, x.lower.f[a]);
  }
}

// MdagM: y = M† M x.  Straight from the operator.
inline void MdagM(DTXQCDWilsonCloverFermionEO &Op,
                  const DTXQCDFermionDoubled &x,
                  DTXQCDFermionDoubled &y) {
  DTXQCDFermionDoubled t(x.Grid());
  Op.M(const_cast<DTXQCDFermionDoubled &>(x), t);
  Op.Mdag(t, y);
}

// Solve M w = v via CG on the normal equation (M†M) w = M† v.
// Returns iteration count.
static int SolveM(DTXQCDWilsonCloverFermionEO &Op,
                  const DTXQCDFermionDoubled &v,
                  DTXQCDFermionDoubled &w,
                  RealD tol, int max_iter) {
  DTXQCDFermionDoubled b(v.Grid()), r(v.Grid()), p(v.Grid()),
      Ap(v.Grid()), tmp(v.Grid());
  Op.Mdag(const_cast<DTXQCDFermionDoubled &>(v), b);
  DoubledZero(w);
  DoubledCopy(r, b);
  DoubledCopy(p, b);
  RealD r2 = DoubledNorm2(r);
  RealD b2 = DoubledNorm2(b);
  RealD tol2 = tol * tol * b2;
  int k = 0;
  for (k = 0; k < max_iter; ++k) {
    MdagM(Op, p, Ap);
    RealD pAp = DoubledInner(p, Ap).real();
    RealD alpha = r2 / pAp;
    for (int i = 0; i < DtxqcdNf; ++i) {
      w.upper.f[i] = w.upper.f[i] + alpha * p.upper.f[i];
      w.lower.f[i] = w.lower.f[i] + alpha * p.lower.f[i];
      r.upper.f[i] = r.upper.f[i] - alpha * Ap.upper.f[i];
      r.lower.f[i] = r.lower.f[i] - alpha * Ap.lower.f[i];
    }
    RealD r2n = DoubledNorm2(r);
    if (r2n < tol2) { k++; break; }
    RealD beta = r2n / r2;
    for (int i = 0; i < DtxqcdNf; ++i) {
      p.upper.f[i] = r.upper.f[i] + beta * p.upper.f[i];
      p.lower.f[i] = r.lower.f[i] + beta * p.lower.f[i];
    }
    r2 = r2n;
  }
  return k;
}

// Apply K = (M_L - M_PV) · M_PV^{-1} = M_L · M_PV^{-1} - I
//   K v = M_L (M_PV^{-1} v) - v
// Returns CG iteration count for the M_PV solve (diagnostic).
static int ApplyK(DTXQCDWilsonCloverFermionEO &M_L,
                  DTXQCDWilsonCloverFermionEO &M_PV,
                  const DTXQCDFermionDoubled &v,
                  DTXQCDFermionDoubled &Kv,
                  RealD cg_tol, int cg_max) {
  DTXQCDFermionDoubled w(v.Grid()), t(v.Grid());
  int iters = SolveM(M_PV, v, w, cg_tol, cg_max);
  M_L.M(w, t);
  DoubledSub(Kv, t, v);
  return iters;
}

int main(int argc, char **argv) {
  Grid_init(&argc, &argv);

  RealD lambda = 1.0;
  RealD mass   = -0.2450;
  RealD csw    = 1.24930970916466;
  int   n_aux  = 4;
  int   n_pow  = 60;
  RealD cg_tol = 1e-6;
  int   cg_max = 20000;
  RealD pv_lambda = 0.0;   // 0 => aux=0 PV; else use 1/PV_LAMBDA² variance
  RealD Sigma  = 0.0;      // saddle shift for aux draw

  if (const char *v = std::getenv("LAMBDA");     v && *v) lambda    = std::atof(v);
  if (const char *v = std::getenv("MASS");       v && *v) mass      = std::atof(v);
  if (const char *v = std::getenv("CSW");        v && *v) csw       = std::atof(v);
  if (const char *v = std::getenv("N_AUX");      v && *v) n_aux     = std::atoi(v);
  if (const char *v = std::getenv("N_POW_ITER"); v && *v) n_pow     = std::atoi(v);
  if (const char *v = std::getenv("CG_TOL");     v && *v) cg_tol    = std::atof(v);
  if (const char *v = std::getenv("CG_MAX");     v && *v) cg_max    = std::atoi(v);
  if (const char *v = std::getenv("PV_LAMBDA");  v && *v) pv_lambda = std::atof(v);
  if (const char *v = std::getenv("SIGMA");      v && *v) Sigma     = std::atof(v);

  std::cout << GridLogMessage
            << "DTXQCD EOFA bounds check:"
            << " λ=" << lambda << " m=" << mass << " csw=" << csw
            << " N_AUX=" << n_aux << " N_POW=" << n_pow
            << " CG_TOL=" << cg_tol
            << " PV=" << (pv_lambda > 0 ? std::string("aux@λ=") +
                                            std::to_string(pv_lambda)
                                        : std::string("aux=0"))
            << " Σ=" << Sigma << std::endl;

  Coordinate latt = GridDefaultLatt();
  if (latt.size() == 0) latt = Coordinate(std::vector<int>{4, 4, 4, 4});
  Coordinate simd = GridDefaultSimd(Nd, vComplex::Nsimd());
  Coordinate mpi  = GridDefaultMpi();
  GridCartesian         Grid_(latt, simd, mpi);
  GridRedBlackCartesian RBGrid(&Grid_);

  GridSerialRNG   sRNG;   sRNG.SeedFixedIntegers({7, 11, 13, 17, 19});
  GridParallelRNG pRNG(&Grid_);
  pRNG.SeedFixedIntegers({23, 29, 31, 37, 41});

  // Gauge: weak-field (matches production init).  Fixed across aux draws.
  DTXQCDField U(&Grid_);
  DTXQCDCompositeImpl::ColdConfiguration(pRNG, U);
  DTXQCDCompositeImpl::GenerateWeakFieldGauge(pRNG, U, /*wf=*/0.1);
  std::cout << GridLogMessage << "Weak-field gauge, plaq="
            << WilsonLoops<PeriodicGimplR>::avgPlaquette(U.U) << std::endl;

  // PV operator: same U, aux = 0 (or heavy-aux if PV_LAMBDA > 0).
  DTXQCDField U_PV(&Grid_);
  U_PV = U;                                     // copies U + zero aux slots
  if (pv_lambda > 0.0) {
    DTXQCDCompositeImpl::FillAuxFields(pRNG, U_PV, pv_lambda, /*Σ*/ 0.0);
  } else {
    U_PV.sigma = Zero(); U_PV.pi = Zero(); U_PV.d = Zero();
    U_PV.n     = Zero(); U_PV.s  = Zero(); U_PV.p = Zero();
  }
  DTXQCDWilsonCloverFermionEO M_PV(U_PV.U, Grid_, RBGrid, mass, csw,
                                    U_PV.sigma, U_PV.pi, U_PV.d,
                                    U_PV.n, U_PV.s, U_PV.p);

  std::vector<RealD> rho_samples;
  int   any_over_one = 0;

  for (int idraw = 0; idraw < n_aux; ++idraw) {
    // Light operator: same U, aux equilibrium at 1/λ.
    DTXQCDField U_L(&Grid_);
    U_L = U;
    DTXQCDCompositeImpl::FillAuxFields(pRNG, U_L, lambda, Sigma);
    DTXQCDWilsonCloverFermionEO M_L(U_L.U, Grid_, RBGrid, mass, csw,
                                     U_L.sigma, U_L.pi, U_L.d,
                                     U_L.n, U_L.s, U_L.p);

    // Power iteration on K = (M_L - M_PV) · M_PV^{-1}
    DTXQCDFermionDoubled v(&Grid_), Kv(&Grid_);
    DoubledGaussian(pRNG, v);
    DoubledNormalize(v);

    RealD rho = 0.0;
    int   total_cg = 0;
    for (int k = 0; k < n_pow; ++k) {
      int iters = ApplyK(M_L, M_PV, v, Kv, cg_tol, cg_max);
      total_cg += iters;
      RealD n2 = DoubledNorm2(Kv);
      rho = std::sqrt(n2);
      if (rho < 1e-30) break;
      DoubledCopy(v, Kv);
      DoubledScale(v, 1.0 / rho);
      if ((k + 1) % 20 == 0) {
        std::cout << GridLogMessage
                  << "  [draw " << idraw << " iter " << (k + 1) << "] ρ ≈ "
                  << rho << "  (avg CG " << (total_cg / (k + 1)) << ")"
                  << std::endl;
      }
    }
    rho_samples.push_back(rho);
    if (rho >= 1.0) any_over_one++;
    std::cout << GridLogMessage
              << "DRAW " << idraw << ": spectral_radius(K_48) ≈ " << rho
              << (rho < 1.0 ? "  (< 1 — EOFA identity would hold)"
                            : "  (>= 1 — EOFA identity BLOWN, sign hidden)")
              << std::endl;
  }

  // Aggregate
  RealD mean = 0.0, mx = 0.0;
  for (auto r : rho_samples) {
    mean += r;
    if (r > mx) mx = r;
  }
  mean /= (RealD)std::max<size_t>(rho_samples.size(), 1);

  std::cout << GridLogMessage
            << "===================================================" << std::endl
            << "  DTXQCD EOFA bounds check summary" << std::endl
            << "    λ            = " << lambda << std::endl
            << "    m            = " << mass    << std::endl
            << "    csw          = " << csw     << std::endl
            << "    N_AUX        = " << n_aux   << std::endl
            << "    mean ρ(K_48) = " << mean    << std::endl
            << "    max  ρ(K_48) = " << mx      << std::endl
            << "    draws with ρ ≥ 1 = " << any_over_one << " / "
                                         << rho_samples.size() << std::endl
            << "  VERDICT: "
            << (any_over_one == 0
                    ? "EOFA identity CAN hold at this λ (all draws ρ < 1)"
                    : "EOFA identity FAILS at this λ (some draws ρ ≥ 1)")
            << std::endl
            << "===================================================" << std::endl;

  Grid_finalize();
  return (any_over_one == 0) ? 0 : 1;
}
