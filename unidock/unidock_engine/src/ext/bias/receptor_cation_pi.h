#ifndef UD2_EXT_RECEPTOR_CATION_PI_H
#define UD2_EXT_RECEPTOR_CATION_PI_H

#include "ext/bias/receptor_pi_pi.h"
#include <type_traits>

// Undirected ligand ring. w = F(d, offset) (n.v)^2 / d^2, v = cation - centroid.
// Store the derivative of the positive weight in the same Newell frame used by
// the template ring term. The negative energy scale is applied to winners only.
SCOPE_INLINE Real cation_pi_weight(const Real* coords, const RingBiasRow& row,
                                   const CationSite& site, RingBiasFrame& frame) {
    const int m = row.n;
    if (m != 5 && m != 6) return 0;
    Real c[3]{}, normal[3]{};
    const Real inv = Real(1) / m;
    for (int k = 0; k < m; ++k) {
        const Real* x = coords + 3 * row.atoms[k];
        for (int j = 0; j < 3; ++j) c[j] += x[j];
    }
    for (int j = 0; j < 3; ++j) c[j] *= inv;
    for (int k = 0; k < m; ++k) {
        const Real* a = coords + 3 * row.atoms[k];
        const Real* b = coords + 3 * row.atoms[k+1 == m ? 0 : k+1];
        const Real u[3] = {a[0]-c[0], a[1]-c[1], a[2]-c[2]};
        const Real v[3] = {b[0]-c[0], b[1]-c[1], b[2]-c[2]};
        Real cross[3];
        cross_product(u, v, cross);
        for (int j = 0; j < 3; ++j) normal[j] += cross[j];
    }
    const Real v[3] = {site.xyz[0]-c[0], site.xyz[1]-c[1], site.xyz[2]-c[2]};
    const Real area = cal_norm(normal);
    const Real d2 = dot_product(v, v);
    // Degenerate face or an undefined angle at coincident centers.
    if (!(area > Real(1e-5)) || !(d2 > Real(1e-10))) return 0;
    const Real d = sqrt(d2);
    const Real n[3] = {normal[0]/area, normal[1]/area, normal[2]/area};
    const Real h = dot_product(n, v);
    const Real cos2 = h*h / d2;
    const Real dr = d - Real(4.3);
    const Real radial = Real(1)/Real(0.81), lateral = Real(1)/Real(2.25);
    const Real tangent[3] = {v[0]-h*n[0], v[1]-h*n[1], v[2]-h*n[2]};
    const Real f = exp(-Real(0.5) * (dr*dr*radial + dot_product(tangent,tangent)*lateral));
    // d/dc = -d/dv, and d/dN = (I - nn^T) d/dn / |N|.
    for (int j = 0; j < 3; ++j) {
        frame.gc[j] = inv * f * (cos2 * (dr*radial/d*v[j] + lateral*tangent[j])
                                  - Real(2)/d2 * (h*n[j] - cos2*v[j]));
        frame.w[j] = tangent[j];
    }
    frame.so = f*h*(Real(2)/d2 + cos2*lateral)/area;
    return f*cos2;
}

template<class Site>
struct ReceptorRingTerm {
    static SCOPE_INLINE Real weight(const Real* coords, const RingBiasRow& row,
                                    const Site& site, RingBiasFrame& frame) {
        if constexpr (std::is_same_v<Site, AromaticSite>) return pi_pi_weight(coords, row, site, frame);
        else return cation_pi_weight(coords, row, site, frame);
    }

    // One candidate per lane at a time. A tie shares the derivative but never
    // duplicates the energy, including when rings share one or more atoms.
    static SCOPE_INLINE Real maximum(const RingBiasTerm& rings, const Real* coords,
                                     const Site& site, int lane, int stride, int& ties) {
        Real best = 0;
        ties = 0;
        for (int i = lane; i < rings.n; i += stride) {
            RingBiasFrame frame;
            const Real w = weight(coords, rings.rows[i], site, frame);
            if (w > best) { best = w; ties = 1; }
            else if (w == best) ++ties;
        }
#ifdef __CUDA_ARCH__
        for (int delta = stride / 2; delta; delta /= 2) {
            const Real other = __shfl_xor_sync(0xffffffffu, best, delta, stride);
            const int num = __shfl_xor_sync(0xffffffffu, ties, delta, stride);
            if (other > best) { best = other; ties = num; }
            else if (other == best) ties += num;
        }
#endif
        return best;
    }

    static SCOPE_INLINE void accumulate(const RingBiasTerm& rings, const Site* sites,
                                        int count, bool use_max, Real k, int lane, int stride,
                                        const Real* coords, Real& energy, Real* aux_f) {
        if (!rings.n || !count || k == 0) return;
        Real global = 0;
        int site_ties = 0;
        if (use_max && count > 1) {
            for (int j = 0; j < count; ++j) {
                int ties;
                const Real w = maximum(rings, coords, sites[j], lane, stride, ties);
                if (w > global) { global = w; site_ties = 1; }
                else if (w == global) ++site_ties;
            }
            if (!(global > 0)) return;
        }
        const Real scale = -Real(120)*k / (site_ties ? site_ties : 1);
        for (int j = 0; j < count; ++j) {
            int ties;
            const Real best = maximum(rings, coords, sites[j], lane, stride, ties);
            if (!(best > 0) || (site_ties && best != global)) continue;
            if (lane == 0) energy += scale*best;
            for (int i = lane; i < rings.n; i += stride) {
                const auto& row = rings.rows[i];
                RingBiasFrame frame;
                if (weight(coords, row, sites[j], frame) != best) continue;
                for (int r = 0; r < row.n; ++r) {
                    Real g[3];
                    ring_bias_atom_grad(coords, row, frame, r, g);
                    for (int a = 0; a < 3; ++a)
                        RingBiasTerm::add_force(aux_f + row.atoms[r]*3+a, (scale/ties)*g[a]);
                }
            }
        }
    }
};

using CationPiTerm = ReceptorRingTerm<CationSite>;
using PiPiTerm = ReceptorRingTerm<AromaticSite>;
#endif
