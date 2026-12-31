#ifndef UD2_HBOND_CONE_H
#define UD2_HBOND_CONE_H

#include <cmath>
#include "myutils/common.h"

/**
 * @brief cos(D-H...A) for the best hydrogen on the bond cone of rotatable donor D (heavy
 * neighbour X) toward acceptor A, with optional gradients w.r.t. D, X and A.
 * Same hydrogen as hbond_cone_h, expressed through the X-D-A angle phi and r = |DA|:
 * the D->H / D->A angle is alpha = |phi - beta| (beta = 109.47 deg), and the D-H-A triangle
 * (|DH| = 1) gives |HA|^2 = 1 + r^2 - 2 r cos(alpha), cos(theta) = (1 - r cos(alpha)) / |HA|.
 * Degenerate input (D on X or A) returns cos = 1 (no hydrogen bond credit) and zero gradients.
 * The angle gradient is skipped when A lies on the X-D axis (sin(phi) ~ 0); the weight is
 * already clamped to zero there for hydrogen-bond distances.
 */
SCOPE_INLINE Real hbond_cone_cos(const Real* D, const Real* X, const Real* A,
                                 Real* gD, Real* gX, Real* gA) {
    const Real cos_b = Real(-0.33380686);  // cos(109.47 deg)
    const Real sin_b = Real(0.94264149);
    Real u[3] = {X[0] - D[0], X[1] - D[1], X[2] - D[2]};
    Real a[3] = {A[0] - D[0], A[1] - D[1], A[2] - D[2]};
    Real nu = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    Real r = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (nu < Real(1e-6) || r < Real(1e-6)) {
        if (gD) { for (int k = 0; k < 3; k++) { gD[k] = 0; gX[k] = 0; gA[k] = 0; } }
        return Real(1);
    }
    for (int k = 0; k < 3; k++) { u[k] /= nu; a[k] /= r; }
    Real cos_phi = u[0] * a[0] + u[1] * a[1] + u[2] * a[2];
    if (cos_phi > Real(1)) cos_phi = Real(1);
    if (cos_phi < Real(-1)) cos_phi = Real(-1);
    Real sin_phi = sqrt(Real(1) - cos_phi * cos_phi);
    Real c = cos_phi * cos_b + sin_phi * sin_b;  // cos(alpha) = cos(phi - beta)
    Real h2 = Real(1) + r * r - Real(2) * r * c;
    if (h2 < Real(1e-12)) h2 = Real(1e-12);
    Real h = sqrt(h2);
    Real cos_t = (Real(1) - r * c) / h;
    if (gD == nullptr) return cos_t;

    Real h3 = h2 * h;
    Real dct_dr = (-c * h2 - (Real(1) - r * c) * (r - c)) / h3;
    Real dct_dc = r * r * (c - r) / h3;
    Real dc_dphi = -(sin_phi * cos_b - cos_phi * sin_b);  // -sin(phi - beta)
    Real kX = 0, kA = 0;
    if (sin_phi > Real(1e-4)) { kX = Real(1) / (nu * sin_phi); kA = Real(1) / (r * sin_phi); }
    Real s = dct_dc * dc_dphi;
    for (int k = 0; k < 3; k++) {
        Real dphi_dX = (cos_phi * u[k] - a[k]) * kX;
        Real dphi_dA = (cos_phi * a[k] - u[k]) * kA;
        gX[k] = s * dphi_dX;
        gA[k] = dct_dr * a[k] + s * dphi_dA;
        gD[k] = -(gX[k] + gA[k]);
    }
    return cos_t;
}

#endif
