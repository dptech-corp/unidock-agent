#pragma once

#include "myutils/mymath.h"
#include "score/gaff2.h"

/// Nonbonded cutoff for inter-molecular interactions (Angstrom)
static constexpr Real FF_CUTOFF = 12.0;
static constexpr Real FF_CUTOFF_SQ = FF_CUTOFF * FF_CUTOFF;

// Quintic switching function for Cartesian ligand–receptor FF interactions.
template<class T> struct FFReceptorSwitch {
    T weight, derivative;
};
template<class T> SCOPE_INLINE FFReceptorSwitch<T> ff_receptor_switch(T r) {
    constexpr T start = 10;
    if (r <= start)
        return {1, 0};
    if (r >= FF_CUTOFF)
        return {0, 0};
    const T t = (r - start) / (FF_CUTOFF - start);
    const T u = 1 - t;
    return {u * u * u * (1 + 3 * t + 6 * t * t), -30 * t * t * u * u / (FF_CUTOFF - start)};
}

/// Minimum distance to avoid division by zero (Angstrom)
static constexpr Real FF_MIN_DIST = 0.5;

static constexpr Real EPSILON_FF = 1e-10;

// From the 0.1 A coordinate cap, 23 halvings reach about 1.2e-8 A.
// Stop sooner when the trial rounds back to the current pose.
static constexpr int FF_CARTESIAN_LINE_SEARCH_TRIALS = 24;

// Recheck apparent convergence and exhausted line searches at higher
// precision. Accumulating float potentials into a double sum alone can
// still hide a small downhill step.
static constexpr Real FF_CONVERGED_GRAD_SQ = Real(.01);

// Near convergence, retry an exhausted BFGS direction *before* throwing
// away the curvature estimate. Away from the minimum, try a fresh diagonal
// in working precision first. A failed steepest step is the last fallback.
SCOPE_INLINE bool ff_retry_precise(Real gg, bool steepest, bool feasible) {
    return feasible && (steepest || gg < 25 * FF_CONVERGED_GRAD_SQ);
}

// The soft box has a kink at each face. The ordinary evaluator returns the
// interior slope there. For minimization use the minimum-norm subgradient.
struct FFBoxAxis {
    Real lo, hi, slope;

    SCOPE_INLINE Real gradient(Real x, Real g) const {
        if (x == lo && g > 0)
            return g > slope ? g - slope : 0;
        if (x == hi && g < 0)
            return g < -slope ? g + slope : 0;
        return g;
    }

    // Visit a crossed face exactly. The next step may continue through it
    // if the force exceeds the penalty. Suppress Hessian coupling only while
    // this coordinate is stationary at the kink.
    SCOPE_INLINE Real trial(Real x, Real next, Real g) const {
        if (g == 0 && (x == lo || x == hi))
            return x;
        if ((x < lo && next > lo) || (x > lo && next < lo))
            return lo;
        if ((x < hi && next > hi) || (x > hi && next < hi))
            return hi;
        return next;
    }
};

// Correct a trial coordinate pair at the Cartesian bond-length guard. Splitting
// the radial displacement preserves the pair midpoint when both atoms are mobile.
SCOPE_INLINE void project_ff_trial_bond(Real* a, Real* b, Real r0, bool fixed_a, bool fixed_b) {
    if (r0 <= 1e-6f || (fixed_a && fixed_b))
        return;
    Real d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const Real r = cal_norm(d);
    if (r < EPSILON_FF || std::fabs(r - r0) <= Real(.2) * r0)
        return;
    const Real target = (r > r0 ? Real(1.199) : Real(.801)) * r0;
    const Real scale = (r - target) / (r * (fixed_a || fixed_b ? 1 : 2));
    for (int k = 0; k < 3; k++) {
        if (!fixed_a)
            a[k] += scale * d[k];
        if (!fixed_b)
            b[k] -= scale * d[k];
    }
}

template<class T>
SCOPE_INLINE T ff_dot3(const T* a, const T* b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

template<class T = Real>
SCOPE_INLINE T compute_dihedral_angle(const Real* p0, const Real* p1, const Real* p2, const Real* p3) {
    // Vectors along bonds
    T b1[3] = {T(p1[0])-p0[0], T(p1[1])-p0[1], T(p1[2])-p0[2]};
    T b2[3] = {T(p2[0])-p1[0], T(p2[1])-p1[1], T(p2[2])-p1[2]};
    T b3[3] = {T(p3[0])-p2[0], T(p3[1])-p2[1], T(p3[2])-p2[2]};

    // Normal vectors to planes
    T n1[3], n2[3];
    cross_product(b1, b2, n1);  // b1 x b2
    cross_product(b2, b3, n2);  // b2 x b3

    // Cross product of normals
    T m[3];
    cross_product(n1, n2, m);

    T b2_len = std::sqrt(ff_dot3(b2, b2));
    if (b2_len < EPSILON_FF) return 0;

    T x = ff_dot3(n1, n2);
    T y = ff_dot3(m, b2) / b2_len;

    return std::atan2(y, x);
}


SCOPE_INLINE void distribute_dihedral_forces(const Real* p0, const Real* p1, const Real* p2, const Real* p3,
                                Real dE_dphi,
                                Real* f0, Real* f1, Real* f2, Real* f3) {
    // Bond vectors
    Real b1[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
    Real b2[3] = {p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]};
    Real b3[3] = {p3[0]-p2[0], p3[1]-p2[1], p3[2]-p2[2]};

    // Normal vectors
    Real m[3], n[3];
    cross_product(b1, b2, m);  // m = b1 x b2
    cross_product(b2, b3, n);  // n = b2 x b3

    Real mm = dot_product(m, m);
    Real nn = dot_product(n, n);
    Real b2sq = dot_product(b2, b2);
    Real b2len = std::sqrt(b2sq);

    if (mm < EPSILON_FF || nn < EPSILON_FF || b2len < EPSILON_FF) return;

    Real b1_dot_b2 = dot_product(b1, b2);
    Real b3_dot_b2 = dot_product(b3, b2);

    // Force on atom 0: F0 = -dE/dphi * |b2| / |m|^2 * m
    Real scale0 = -dE_dphi * b2len / mm;
    // Force on atom 3: F3 = dE/dphi * |b2| / |n|^2 * n
    Real scale3 = dE_dphi * b2len / nn;

    Real F0[3] = {scale0 * m[0], scale0 * m[1], scale0 * m[2]};
    Real F3[3] = {scale3 * n[0], scale3 * n[1], scale3 * n[2]};

    // Force on atom 1 and 2 (from chain rule via bond vectors)
    Real fga = b1_dot_b2 / b2sq;
    Real hgb = b3_dot_b2 / b2sq;

    // b1 and b3 both point forward along the chain. Project the endpoint
    // derivatives along b2 to get the derivatives on its two central atoms.
    Real c1a = -1 - fga;
    Real c1b = hgb;
    Real c2a = fga;
    Real c2b = -1 - hgb;

    // Accumulate forces
    for (int k = 0; k < 3; k++) {
        f0[k] += F0[k];
        f1[k] += c1a * F0[k] + c1b * F3[k];
        f2[k] += c2a * F0[k] + c2b * F3[k];
        f3[k] += F3[k];
    }
}


// atan2 retains the bend when the normalized dot product rounds to +/-1.
// Reuse the plane normal for both the angle and its Cartesian derivatives.
template<class T = Real>
SCOPE_INLINE T ff_angle_term(const Real* pi, const Real* pj, const Real* pk,
                                T theta0, Real fc, Real* fi = nullptr,
                                Real* fj = nullptr, Real* fk = nullptr) {
    const T a[3] = {T(pi[0]) - pj[0], T(pi[1]) - pj[1], T(pi[2]) - pj[2]};
    const T c[3] = {T(pk[0]) - pj[0], T(pk[1]) - pj[1], T(pk[2]) - pj[2]};
    const T a2 = ff_dot3(a, a);
    const T c2 = ff_dot3(c, c);
    if (a2 < EPSILON_FF * EPSILON_FF || c2 < EPSILON_FF * EPSILON_FF)
        return 0;

    T normal[3];
    cross_product(a, c, normal);
    if (sizeof(T) < sizeof(double) && ff_dot3(normal, normal) < T(1e-6) * a2 * c2) {
        // Near collinearity the products nearly cancel. Form them exactly for
        // float inputs so even a fused multiply-add preserves a zero normal.
        const double u[3] = {a[0], a[1], a[2]};
        const double v[3] = {c[0], c[1], c[2]};
        cross_product(u, v, normal);
    }
    const T length = std::sqrt(ff_dot3(normal, normal));
    const T theta = std::atan2(length, ff_dot3(a, c));
    T derivative;
    const T energy = ff_angle(theta, theta0, fc, &derivative);
    // A perfectly straight angle has no preferred bending plane.
    if (!fi || length == 0)
        return energy;

    const T scale = derivative / length;
    const T scale_i = scale / a2;
    const T scale_k = scale / c2;
    T da[3], dc[3];
    cross_product(a, normal, da);
    cross_product(normal, c, dc);
    for (int k = 0; k < 3; k++) {
        T gi = scale_i * da[k];
        T gk = scale_k * dc[k];
        fi[k] += gi;
        fk[k] += gk;
        fj[k] -= (gi + gk);
    }
    return energy;
}
