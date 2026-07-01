// Stub for the fused aux+clover GPU fast path.  The real implementation lives
// in the cluster GPU tree (added in the Style-C / MP-CG QUDA infrastructure
// merges) but was not pushed alongside its include site.  This stub keeps the
// CPU build alive by advertising the feature as always-disabled — callers
// then fall through to the AddDiagAndCrossAndClover reference path, which
// is bit-identical to what production ran before the fused fast path landed.
//
// If/when the real header is committed upstream, this file should be deleted
// (or replaced by the real one) — nothing else needs to change on the caller
// side because everything routes through DtxqcdFusedAuxClover::Enabled().

#pragma once

#include <Grid/GridCore.h>

NAMESPACE_BEGIN(Grid);

struct DtxqcdFusedAuxClover {
  static bool Enabled() { return false; }
};

// Never actually invoked when Enabled() == false, but the compiler still has
// to see a declaration.  Signature must match the (single) call site in
// DTXQCDWilsonCloverFermionEO.h::M.
template <class SigmaField, class PiField, class DField, class NField,
          class SField, class PField, class FSField, class Fermion>
inline void ApplyFusedAuxCrossClover(RealD /*csw*/, const SigmaField &,
                                     const PiField &, const DField &,
                                     const NField &, const SField &,
                                     const PField &, const FSField &,
                                     const Fermion &, Fermion &,
                                     bool /*accumulate*/) {
  // Intentionally empty — Enabled() is false so this template is never
  // instantiated on any real code path.
}

NAMESPACE_END(Grid);
