#pragma once

#include "myutils/mymath.h"

/// Nonbonded cutoff for inter-molecular interactions (Angstrom)
static constexpr Real FF_CUTOFF = 12.0;
static constexpr Real FF_CUTOFF_SQ = FF_CUTOFF * FF_CUTOFF;

/// Minimum distance to avoid division by zero (Angstrom)
static constexpr Real FF_MIN_DIST = 0.5;

static constexpr Real EPSILON_FF = 1e-10;


SCOPE_INLINE Real compute_dihedral_angle(const Real* p0, const Real* p1, const Real* p2, const Real* p3) {
    // Vectors along bonds
    Real b1[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
    Real b2[3] = {p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]};
    Real b3[3] = {p3[0]-p2[0], p3[1]-p2[1], p3[2]-p2[2]};

    // Normal vectors to planes
    Real n1[3], n2[3];
    cross_product(b1, b2, n1);  // b1 x b2
    cross_product(b2, b3, n2);  // b2 x b3

    // Cross product of normals
    Real m[3];
    cross_product(n1, n2, m);

    Real b2_len = cal_norm(b2);
    if (b2_len < EPSILON_FF) return 0;

    Real x = dot_product(n1, n2);
    Real y = dot_product(m, b2) / b2_len;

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

    // F1 = -F0 + fga*F0 - hgb*F3 = (fga-1)*F0 - hgb*F3
    // F2 = -F3 - fga*F0 + hgb*F3 = -fga*F0 + (hgb-1)*F3
    Real c1a = fga - 1.0f;
    Real c1b = -hgb;
    Real c2a = -fga;
    Real c2b = hgb - 1.0f;

    // Accumulate forces
    for (int k = 0; k < 3; k++) {
        f0[k] += F0[k];
        f1[k] += c1a * F0[k] + c1b * F3[k];
        f2[k] += c2a * F0[k] + c2b * F3[k];
        f3[k] += F3[k];
    }
}


SCOPE_INLINE void distribute_angle_forces(const Real* pi, const Real* pj, const Real* pk,
                             Real dE_dtheta,
                             Real* fi, Real* fj, Real* fk) {
    Real a[3] = {pi[0]-pj[0], pi[1]-pj[1], pi[2]-pj[2]};
    Real c[3] = {pk[0]-pj[0], pk[1]-pj[1], pk[2]-pj[2]};

    Real a_len = cal_norm(a);
    Real c_len = cal_norm(c);
    if (a_len < EPSILON_FF || c_len < EPSILON_FF) return;

    Real ac_inv = 1.0f / (a_len * c_len);
    Real a2_inv = 1.0f / (a_len * a_len);
    Real c2_inv = 1.0f / (c_len * c_len);

    Real cos_t = dot_product(a, c) * ac_inv;
    if (cos_t > 1.0f) cos_t = 1.0f;
    if (cos_t < -1.0f) cos_t = -1.0f;

    Real sin_t = std::sqrt(1.0f - cos_t * cos_t);
    if (sin_t < 1e-7f) sin_t = 1e-7f;

    Real inv_neg_sin = -1.0f / sin_t;

    Real d_a[3], d_c[3];
    for (int k = 0; k < 3; k++) {
        d_a[k] = (c[k] * ac_inv - cos_t * a[k] * a2_inv) * inv_neg_sin;
        d_c[k] = (a[k] * ac_inv - cos_t * c[k] * c2_inv) * inv_neg_sin;
    }

    for (int k = 0; k < 3; k++) {
        Real gi = dE_dtheta * d_a[k];
        Real gk = dE_dtheta * d_c[k];
        fi[k] += gi;
        fk[k] += gk;
        fj[k] -= (gi + gk);
    }
}
