#ifndef UD2_EXT_RECEPTOR_PI_PI_H
#define UD2_EXT_RECEPTOR_PI_PI_H

#include "ext/bias/ring_term.h"

// Positive contact weight and its derivative. x points from the receptor
// centroid to the ligand centroid. Only the ligand moves. The angular and
// projection factors are even in each normal, so either ring face can bind.
SCOPE_INLINE Real pi_pi_weight(const Real* coords, const RingBiasRow& row,
                               const AromaticSite& site, RingBiasFrame& frame) {
    frame = {};
    const int m = row.n;
    if ((m != 5 && m != 6) || site.count < 1 || site.count > 2) return 0;
    const Real inv = Real(1)/m;
    Real c[3]{}, N[3]{};
    for (int i=0; i<m; ++i)
        for (int j=0; j<3; ++j) c[j] += coords[3*row.atoms[i]+j];
    for (int j=0; j<3; ++j) c[j] *= inv;
    for (int i=0; i<m; ++i) {
        const Real* a = coords+3*row.atoms[i];
        const Real* b = coords+3*row.atoms[i+1 == m ? 0 : i+1];
        const Real u[3] = {a[0]-c[0],a[1]-c[1],a[2]-c[2]};
        const Real v[3] = {b[0]-c[0],b[1]-c[1],b[2]-c[2]};
        Real cross[3];
        cross_product(u,v,cross);
        for (int j=0; j<3; ++j) N[j] += cross[j];
    }
    const Real area = cal_norm(N);
    if (!(area > Real(1e-5))) return 0;
    const Real n[3] = {N[0]/area, N[1]/area, N[2]/area};
    Real best = 0;
    int ties = 0;
    for (int f=0; f<site.count; ++f) {
        const auto& r = site.frames[f];
        const Real x[3] = {c[0]-r.c[0], c[1]-r.c[1], c[2]-r.c[2]};
        const Real s = dot_product(x,x);
        if (!(s > 4)) continue;
        const Real d = sqrt(s);
        const Real a = dot_product(x,n), b = dot_product(x,r.n);
        const Real L = a*a, R = b*b, z = dot_product(n,r.n);
        const Real q = z*z < 1 ? z*z : Real(1);
        // Parallel: mean squared lateral displacement B, optimal at 1 A^2.
        const Real B = s - Real(.5)*(L+R);
        const Real dp = d-Real(3.95), slip = B-1;
        const Real ip = Real(1)/Real(.36), islip = Real(1)/Real(6.25);
        const Real ep = site.geometry == PI_T_SHAPED ? Real(0) :
            exp(-Real(.5)*(ip*dp*dp + islip*slip*slip));
        // T: the larger squared projection identifies the face normal.
        // The other normal should be transverse to the centroid vector.
        const Real dt = d-Real(5);
        const Real it = Real(1)/Real(.4225), io = Real(1)/Real(1.8225), ih = Real(1)/Real(2.56);
        const Real off = s-(L>R ? L : R), edge = L>R ? R : L;
        const Real et = site.geometry == PI_PARALLEL ? Real(0) :
            exp(-Real(.5)*(it*dt*dt + io*(off>0 ? off : Real(0)) + ih*edge));
        const Real P = q*q*ep, T = (1-q)*(1-q)*et;
        const Real peak = P>T ? P : T;
        const Real t = d < Real(3.1) ? (d-2)/Real(1.1) : Real(1);
        const Real gate = t*t*(3-2*t);
        const Real score = gate*peak;
        if (!(score > 0) || score < best) continue;
        if (score > best) {
            best = score;
            ties = 0;
            frame = {};
        }
        ++ties;
        // Take the mean subgradient at a geometry, face or fused-ring tie.
        const Real par = P>T ? Real(1) : (P<T ? Real(0) : Real(.5));
        const Real face = L>R ? Real(1) : (L<R ? Real(0) : Real(.5));
        const Real wp = par*score, wt = (1-par)*score;
        const Real dd = peak*6*t*(1-t)/Real(1.1) - wp*dp*ip - wt*dt*it;
        const Real dB = -wp*slip*islip;
        const Real ds = dB - Real(.5)*wt*io;
        const Real dL = Real(.5)*(-dB + wt*(face*io-(1-face)*ih));
        const Real dR = Real(.5)*(-dB + wt*((1-face)*io-face*ih));
        const Real dq = 2*gate*(par*q*ep - (1-par)*(1-q)*et);
        // dW/dx via d, s, L, R. dW/dN = (I - nn^T) dW/dn / |N|.
        for (int j=0; j<3; ++j) {
            frame.gc[j] += inv*((dd/d + 2*ds)*x[j] + 2*a*dL*n[j] + 2*b*dR*r.n[j]);
            frame.w[j] += 2*(a*dL*(x[j]-a*n[j]) + z*dq*(r.n[j]-z*n[j]));
        }
    }
    if (ties) {
        for (int j=0; j<3; ++j) frame.gc[j] /= ties;
        frame.so = Real(1)/(area*ties);
    }
    return best;
}
#endif
