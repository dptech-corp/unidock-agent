#ifndef UD2_RECEPTOR_HBOND_H
#define UD2_RECEPTOR_HBOND_H

#include <cmath>
#include "score/hbond_cone.h"

// One receptor site. n counts integers, including both entries of each
// [ligand D, H or -1-X] pair when the site is an acceptor (nh == 0).
struct ReceptorHBondTerm {
    const int* atoms = nullptr;
    int n = 0;
    struct Ramp { Real value, slope; };

    static SCOPE_INLINE Ramp smooth(Real x, Real a, Real b) {
        const Real t = (x - a) / (b - a);
        if (t <= 0) return {0, 0};
        if (t >= 1) return {1, 0};
        return {t * t * (3 - 2 * t), 6 * t * (1 - t) / (b - a)};
    }

    // D, H and angle ramps. z = -cos(D-H-A). Partial derivatives are
    // with respect to the two distances and z, before the Cartesian chain rule.
    static SCOPE_INLINE Real gates(Real d, Real h, Real z, Real& gd, Real& gh, Real& gz) {
        const Ramp angle = smooth(z, Real(0.17364817766693035), Real(0.8191520442889918));
        const Ramp D = d < Real(2.7) ? smooth(d, Real(2.2), Real(2.7)) : smooth(d, Real(4.5), Real(3.2));
        const Ramp H = h < Real(1.7) ? smooth(h, Real(1.2), Real(1.7)) : smooth(h, Real(3.5), Real(2.2));
        gd = D.slope * H.value * angle.value;
        gh = H.slope * D.value * angle.value;
        gz = angle.slope * D.value * H.value;
        return D.value * H.value * angle.value;
    }

    // For a receptor donor only ligand A moves. For a ligand donor D and
    // H (or the cone antecedent X) move. Both directions use the same cone.
    static SCOPE_INLINE Real weight(const Real* D, const Real* HX, const Real* A, bool cone,
                                   Real* gA, Real* gD, Real* gHX) {
        Real da[3], da2 = 0;
        for (int j = 0; j < 3; ++j) {
            da[j] = A[j] - D[j];
            da2 += da[j] * da[j];
        }
        if (da2 <= Real(2.2)*Real(2.2) || da2 >= Real(4.5)*Real(4.5)) return 0;
        const Real d = sqrt(da2);
        Real gd, gh, gz;
        if (cone) {
            // The native helper uses gD as its switch for all three gradients.
            Real ga[3], fixedD[3], fixedX[3];
            const Real z = -hbond_cone_cos(D, HX, A, gA ? fixedD : gD, gA ? fixedX : gHX, ga);
            if (z <= Real(0.17364817766693035)) return 0;
            // Same unit-length cone as the native score. Since d²=1+h²+2hz,
            // dh=(d dd-h dz)/(h+z). The native routine differentiates -z.
            const Real h = sqrt(da2 + z*z - 1) - z;
            const Real w = gates(d, h, z, gd, gh, gz);
            if (gA || gD) {
                const Real radial = gd / d + gh / (h + z);
                const Real angular = gh * h / (h + z) - gz;
                for (int j = 0; j < 3; ++j) {
                    if (gA) gA[j] = angular * ga[j] + radial * da[j];
                    if (gD) {
                        gD[j] = angular * gD[j] - radial * da[j];
                        gHX[j] *= angular;
                    }
                }
            }
            return w;
        }

        Real ha[3], axis[3], ha2 = 0, dh2 = 0, dot = 0;
        for (int j = 0; j < 3; ++j) {
            ha[j] = A[j] - HX[j];
            axis[j] = HX[j] - D[j];
            ha2 += ha[j] * ha[j];
            dh2 += axis[j] * axis[j];
            dot += axis[j] * ha[j];
        }
        if (ha2 <= Real(1.2)*Real(1.2) || ha2 >= Real(3.5)*Real(3.5) || dh2 <= 0) return 0;
        const Real h = sqrt(ha2), inv = Real(1) / (sqrt(dh2) * h);
        const Real z = dot * inv;
        const Real w = gates(d, h, z, gd, gh, gz);
        if (gA || gD) {
            for (int j = 0; j < 3; ++j) {
                const Real a = gd / d * da[j] + gh / h * ha[j] + gz * (axis[j] * inv - z * ha[j] / ha2);
                if (gA) gA[j] = a;
                if (gD) {
                    gD[j] = -gd / d * da[j] + gz * (z * axis[j] / dh2 - ha[j] * inv);
                    gHX[j] = -a - gD[j];
                }
            }
        }
        return w;
    }

    template<bool ReceptorCone>
    SCOPE_INLINE Real candidate(int i, const Real* site, int nh, const Real* coords,
                                Real* first = nullptr, Real* second = nullptr) const {
        if constexpr (ReceptorCone)
            return weight(site, site+3, coords + 3*atoms[i], true, first, nullptr, nullptr);
        if (nh) {
            return weight(site, site + 3*(1 + i%nh), coords + 3*atoms[i/nh],
                          false, first, nullptr, nullptr);
        }
        const int hx = atoms[2*i+1];
        return weight(coords + 3*atoms[2*i], coords + 3*(hx < 0 ? -1-hx : hx),
                      site, hx < 0, nullptr, first, second);
    }

    // One maximum over the entire Cartesian product of this site's partners.
    template<bool ReceptorCone = false>
    SCOPE_INLINE Real maximum(const Real* site, int nh, int lane, int stride,
                              const Real* coords, int& ties) const {
        const int count = nh ? n * nh : n / 2;
        Real best = 0;
        ties = 0;
        for (int i = lane; i < count; i += stride) {
            const Real w = candidate<ReceptorCone>(i, site, nh, coords);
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

    // Split the derivative equally at exact positive ties. Only one lane
    // adds the energy. Sites sharing ligand atoms are synchronized by the caller.
    template<bool ReceptorCone = false>
    SCOPE_INLINE void accumulate(const Real* site, int nh, Real k, int lane, int stride,
                                 const Real* coords, Real& energy, Real* aux_f) const {
        if (!n || k == 0) return;
        const int count = nh ? n * nh : n / 2;
        int ties;
        const Real best = maximum<ReceptorCone>(site, nh, lane, stride, coords, ties);
        if (best <= 0) return;
        const Real scale = -Real(120) * k;
        if (lane == 0) energy += scale * best;
        if (best == 1) return;

        // Tied candidates may share an atom, even across donor sites with
        // a common antecedent. Serialize that rare case to avoid write races.
        if (ties > 1 && lane != 0) return;
        for (int i = lane; i < count; i += ties > 1 ? 1 : stride) {
            Real first[3], second[3];
            if (candidate<ReceptorCone>(i, site, nh, coords, first, second) != best) continue;
            const int p = 3*(nh ? atoms[i/nh] : atoms[2*i]);
            for (int j = 0; j < 3; ++j) aux_f[p+j] += (scale / ties) * first[j];
            if (!nh) {
                const int hx = atoms[2*i+1];
                const int q = 3*(hx < 0 ? -1-hx : hx);
                for (int j = 0; j < 3; ++j) aux_f[q+j] += (scale / ties) * second[j];
            }
        }
    }
};

#endif
