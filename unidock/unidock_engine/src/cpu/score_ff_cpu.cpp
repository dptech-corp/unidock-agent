//
// CPU Full Force Field Scoring Implementation
//
// Convention: aux_f stores the energy GRADIENT ∂E/∂x (same as Vina scoring).
// For a pair (i,j): aux_f[i] += -(dE/dr / r) * (x_j - x_i) = ∂E/∂x_i
// This is the NEGATIVE of force; cal_grad_ff_cpu then projects this into
// internal coordinates for BFGS, which uses p = -H*g for descent.
//

#include "score_ff_cpu.h"
#include "score/gaff2.h"
#include <cstring>
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

template<class T>
static double cal_e_f_ff_impl(const FlexPose* pose, const FlexTopo& flex_topo,
                    const FixMol& /* fix_mol */, const FFMinData& ff,
                    Real* aux_f, FFMinimizeMode mode) {
    double energy = 0;
    const int nlig = ff.lig_atoms.natom;
    const int nrec = ff.rec_atoms.natom;
    const Real* __restrict__ lig_coords = pose->coords;
    // Use receptor coordinates from DMS (ff.rec_atoms), NOT from fix_mol.
    // fix_mol only contains atoms within the docking box (subset),
    // while ff.rec_atoms has ALL protein atoms from DMS.

    // Initialize forces to zero
    std::memset(aux_f, 0, nlig * 3 * sizeof(Real));

    // Use precomputed pair_type lookup (built once at DMS load time)
    const uint8_t* __restrict__ pt = ff.pair_type.data();

    // ================================================================
    // 1. Intra-molecular nonbonded (non-excluded, non-1-4)
    // ================================================================
    for (int i = 0; i < nlig; i++) {
        for (int j = i + 1; j < nlig; j++) {
            // O(1) lookup: skip excluded (1-2/1-3) and 1-4 pairs
            uint8_t ptype = pt[FFMinData::tri_index(j, i)];
            if (ptype != FF_PAIR_NORMAL) continue;

            T dx = T(lig_coords[j*3])   - lig_coords[i*3];
            T dy = T(lig_coords[j*3+1]) - lig_coords[i*3+1];
            T dz = T(lig_coords[j*3+2]) - lig_coords[i*3+2];
            T r2 = dx*dx + dy*dy + dz*dz;
            T r = std::sqrt(r2);
            if (r < FF_MIN_DIST) r = FF_MIN_DIST;

            // Lorentz-Berthelot combining rules
            Real sig_ij = (ff.lig_atoms.sigma[i] + ff.lig_atoms.sigma[j]) * 0.5f;
            Real eps_ij = std::sqrt(ff.lig_atoms.epsilon[i] * ff.lig_atoms.epsilon[j]);

            T dE_dr_lj = 0, dE_dr_coul = 0;
            energy += ff_lj(r, sig_ij, eps_ij, &dE_dr_lj);
            energy += ff_coulomb(r, ff.lig_atoms.charge[i], ff.lig_atoms.charge[j], &dE_dr_coul);

            T dE_dr = dE_dr_lj + dE_dr_coul;
            if (mode == FFMIN_CARTESIAN && r2 < FF_MIN_DIST * FF_MIN_DIST) dE_dr = 0;
            T f_scale = -dE_dr / r;  // = -(dE/dr)/r for gradient accumulation

            aux_f[i*3]   += f_scale * dx;  // ∂E/∂x_i contribution
            aux_f[i*3+1] += f_scale * dy;
            aux_f[i*3+2] += f_scale * dz;
            aux_f[j*3]   -= f_scale * dx;  // ∂E/∂x_j contribution (opposite sign)
            aux_f[j*3+1] -= f_scale * dy;
            aux_f[j*3+2] -= f_scale * dz;
        }
    }

    // ================================================================
    // 2. 1-4 pair interactions (pre-scaled from DMS)
    // ================================================================
    for (const auto& p : ff.lig_pairs_14) {
        int i = p.i, j = p.j;
        T dx = T(lig_coords[j*3])   - lig_coords[i*3];
        T dy = T(lig_coords[j*3+1]) - lig_coords[i*3+1];
        T dz = T(lig_coords[j*3+2]) - lig_coords[i*3+2];
        T r2 = dx*dx + dy*dy + dz*dz;
        T r = std::sqrt(r2);
        if (r < FF_MIN_DIST) r = FF_MIN_DIST;

        T dE_dr = 0;
        energy += ff_pair14(r, p.aij, p.bij, p.qij, &dE_dr);

        if (mode == FFMIN_CARTESIAN && r2 < FF_MIN_DIST * FF_MIN_DIST) dE_dr = 0;
        T f_scale = -dE_dr / r;
        aux_f[i*3]   += f_scale * dx;
        aux_f[i*3+1] += f_scale * dy;
        aux_f[i*3+2] += f_scale * dz;
        aux_f[j*3]   -= f_scale * dx;
        aux_f[j*3+1] -= f_scale * dy;
        aux_f[j*3+2] -= f_scale * dz;
    }

    // ================================================================
    // 2b. Bond stretch (harmonic, fc absorbs the 1/2 factor)
    // ================================================================
    for (const auto& b : ff.lig_bonds) {
        int i = b.i, j = b.j;
        T dx = T(lig_coords[j*3])   - lig_coords[i*3];
        T dy = T(lig_coords[j*3+1]) - lig_coords[i*3+1];
        T dz = T(lig_coords[j*3+2]) - lig_coords[i*3+2];
        T r = std::sqrt(dx*dx + dy*dy + dz*dz);
        if (r < EPSILON_FF) continue;

        T dE_dr = 0;
        energy += ff_bond(r, b.r0, b.fc, &dE_dr);

        T f_scale = -dE_dr / r;
        aux_f[i*3]   += f_scale * dx;
        aux_f[i*3+1] += f_scale * dy;
        aux_f[i*3+2] += f_scale * dz;
        aux_f[j*3]   -= f_scale * dx;
        aux_f[j*3+1] -= f_scale * dy;
        aux_f[j*3+2] -= f_scale * dz;
    }

    // ================================================================
    // 2c. Angle bend (harmonic, fc absorbs the 1/2 factor)
    // ================================================================
    for (const auto& a : ff.lig_angles) {
        const Real* pi = lig_coords + a.i * 3;
        const Real* pj = lig_coords + a.j * 3;
        const Real* pk = lig_coords + a.k * 3;

        energy += ff_angle_term<T>(pi, pj, pk, a.theta0, a.fc,
                                aux_f + a.i * 3, aux_f + a.j * 3, aux_f + a.k * 3);
    }

    // ================================================================
    // 3. Torsion energy (all dihedrals from DMS)
    // ================================================================
    for (const auto& tor : ff.lig_torsions) {
        const Real* pp0 = lig_coords + tor.p0 * 3;
        const Real* pp1 = lig_coords + tor.p1 * 3;
        const Real* pp2 = lig_coords + tor.p2 * 3;
        const Real* pp3 = lig_coords + tor.p3 * 3;

        T phi = compute_dihedral_angle<T>(pp0, pp1, pp2, pp3);

        T dE_dphi = 0;
        energy += ff_torsion(phi, tor.phi0, tor.fc, &dE_dphi);

        // Distribute torsion force to 4 atoms
        distribute_dihedral_forces(pp0, pp1, pp2, pp3, dE_dphi,
                                   aux_f + tor.p0*3,
                                   aux_f + tor.p1*3,
                                   aux_f + tor.p2*3,
                                   aux_f + tor.p3*3);
    }

    // ================================================================
    // 4. Inter-molecular LJ + Coulomb (ligand-receptor, within cutoff)
    //    Receptor coords from ff.rec_atoms (DMS), stored as separate x/y/z vectors
    // ================================================================
    const Real* __restrict__ rec_x = ff.rec_atoms.x.data();
    const Real* __restrict__ rec_y = ff.rec_atoms.y.data();
    const Real* __restrict__ rec_z = ff.rec_atoms.z.data();

    for (int i = 0; i < nlig; i++) {
        T lx = lig_coords[i*3];
        T ly = lig_coords[i*3+1];
        T lz = lig_coords[i*3+2];

        for (int j = 0; j < nrec; j++) {
            T dx = rec_x[j] - lx;
            T dy = rec_y[j] - ly;
            T dz = rec_z[j] - lz;
            T r2 = dx*dx + dy*dy + dz*dz;

            if (r2 >= FF_CUTOFF_SQ) continue;

            T r = std::sqrt(r2);
            if (r < FF_MIN_DIST) r = FF_MIN_DIST;

            // Cross-type combining rules
            Real sig_ij = (ff.lig_atoms.sigma[i] + ff.rec_atoms.sigma[j]) * 0.5f;
            Real eps_ij = std::sqrt(ff.lig_atoms.epsilon[i] * ff.rec_atoms.epsilon[j]);

            T dE_dr_lj = 0, dE_dr_coul = 0;
            T pair = ff_lj(r, sig_ij, eps_ij, &dE_dr_lj);
            pair += ff_coulomb(r, ff.lig_atoms.charge[i], ff.rec_atoms.charge[j], &dE_dr_coul);
            const auto sw = mode == FFMIN_CARTESIAN ? ff_receptor_switch(r) : FFReceptorSwitch<T>{1, 0};
            energy += sw.weight * pair;
            T dE_dr = sw.weight * (dE_dr_lj + dE_dr_coul) + sw.derivative * pair;
            if (mode == FFMIN_CARTESIAN && r2 < FF_MIN_DIST * FF_MIN_DIST) dE_dr = 0;
            T f_scale = -dE_dr / r;

            // Only accumulate force on ligand atom (receptor is fixed)
            aux_f[i*3]   += f_scale * dx;
            aux_f[i*3+1] += f_scale * dy;
            aux_f[i*3+2] += f_scale * dz;
        }
    }

    // ================================================================
    // 5. Box penalty (reuse existing implementation)
    // ================================================================
    for (int i = 0; i < nlig; i++) {
        Real coord_x = lig_coords[i*3];
        Real coord_y = lig_coords[i*3+1];
        Real coord_z = lig_coords[i*3+2];
        Real f_tmp[3] = {0, 0, 0};
        energy += cal_box_penalty_clamp_coord_cpu(&coord_x, &coord_y, &coord_z, f_tmp);
        aux_f[i*3]   += f_tmp[0];
        aux_f[i*3+1] += f_tmp[1];
        aux_f[i*3+2] += f_tmp[2];
    }

    return energy;
}


double cal_e_f_ff_cpu(const FlexPose* pose, const FlexTopo& topo, const FixMol& receptor,
                      const FFMinData& ff, Real* aux_f, FFMinimizeMode mode) {
    return cal_e_f_ff_impl<Real>(pose, topo, receptor, ff, aux_f, mode);
}


std::vector<FFAtomTerms> score_decomp_ff(const FlexPose* pose, const FFMinData& ff, FFMinimizeMode mode) {
    const int nlig = ff.lig_atoms.natom;
    const int nrec = ff.rec_atoms.natom;
    const Real* __restrict__ lig_coords = pose->coords;

    std::vector<FFAtomTerms> atom_terms(nlig);

    // Use precomputed pair_type lookup
    const uint8_t* __restrict__ pt = ff.pair_type.data();

    // 1. Intra-molecular nonbonded (non-excluded, non-1-4)
    for (int i = 0; i < nlig; i++) {
        for (int j = i + 1; j < nlig; j++) {
            if (pt[FFMinData::tri_index(j, i)] != FF_PAIR_NORMAL) continue;

            Real dx = lig_coords[j*3]   - lig_coords[i*3];
            Real dy = lig_coords[j*3+1] - lig_coords[i*3+1];
            Real dz = lig_coords[j*3+2] - lig_coords[i*3+2];
            Real r = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (r < FF_MIN_DIST) r = FF_MIN_DIST;

            Real sig_ij = (ff.lig_atoms.sigma[i] + ff.lig_atoms.sigma[j]) * 0.5f;
            Real eps_ij = std::sqrt(ff.lig_atoms.epsilon[i] * ff.lig_atoms.epsilon[j]);

            Real dE_dummy = 0;
            Real e_lj   = ff_lj(r, sig_ij, eps_ij, &dE_dummy);
            Real e_coul = ff_coulomb(r, ff.lig_atoms.charge[i], ff.lig_atoms.charge[j], &dE_dummy);

            // Split evenly between the two atoms
            atom_terms[i].intra_lj      += e_lj * 0.5f;
            atom_terms[j].intra_lj      += e_lj * 0.5f;
            atom_terms[i].intra_coulomb  += e_coul * 0.5f;
            atom_terms[j].intra_coulomb  += e_coul * 0.5f;
        }
    }

    // 2. 1-4 pair interactions (pre-scaled from DMS) — count as intra
    for (const auto& p : ff.lig_pairs_14) {
        int i = p.i, j = p.j;
        Real dx = lig_coords[j*3]   - lig_coords[i*3];
        Real dy = lig_coords[j*3+1] - lig_coords[i*3+1];
        Real dz = lig_coords[j*3+2] - lig_coords[i*3+2];
        Real r = std::sqrt(dx*dx + dy*dy + dz*dz);
        if (r < FF_MIN_DIST) r = FF_MIN_DIST;

        // Decompose pair14 into LJ and Coulomb parts separately
        Real inv_r = 1.0f / r;
        Real inv_r2 = inv_r * inv_r;
        Real inv_r6 = inv_r2 * inv_r2 * inv_r2;
        Real inv_r12 = inv_r6 * inv_r6;

        Real e_lj   = p.aij * inv_r12 - p.bij * inv_r6;
        Real e_coul = COULOMB_CONST * p.qij / DDD_FACTOR * inv_r2;

        atom_terms[i].intra_lj      += e_lj * 0.5f;
        atom_terms[j].intra_lj      += e_lj * 0.5f;
        atom_terms[i].intra_coulomb  += e_coul * 0.5f;
        atom_terms[j].intra_coulomb  += e_coul * 0.5f;
    }

    // 3. Torsion energy — distribute half to p1, half to p2 (central bond atoms)
    for (const auto& tor : ff.lig_torsions) {
        const Real* pp0 = lig_coords + tor.p0 * 3;
        const Real* pp1 = lig_coords + tor.p1 * 3;
        const Real* pp2 = lig_coords + tor.p2 * 3;
        const Real* pp3 = lig_coords + tor.p3 * 3;

        Real phi = compute_dihedral_angle(pp0, pp1, pp2, pp3);
        Real dE_dummy = 0;
        Real e_tor = ff_torsion(phi, tor.phi0, tor.fc, &dE_dummy);

        atom_terms[tor.p1].torsion += e_tor * 0.5f;
        atom_terms[tor.p2].torsion += e_tor * 0.5f;
    }

    // 3b. Bond stretch (harmonic) — split evenly between the two atoms.
    //     Per-atom attribution of a 2-body term is arbitrary; only the sum is
    //     physical, so an even split keeps decomp_sum == cal_e_f_ff_cpu total.
    for (const auto& b : ff.lig_bonds) {
        int i = b.i, j = b.j;
        Real dx = lig_coords[j*3]   - lig_coords[i*3];
        Real dy = lig_coords[j*3+1] - lig_coords[i*3+1];
        Real dz = lig_coords[j*3+2] - lig_coords[i*3+2];
        Real r = std::sqrt(dx*dx + dy*dy + dz*dz);
        if (r < EPSILON_FF) continue;

        Real dE_dummy = 0;
        Real e_bond = ff_bond(r, b.r0, b.fc, &dE_dummy);
        atom_terms[i].bond += e_bond * 0.5f;
        atom_terms[j].bond += e_bond * 0.5f;
    }

    // 3c. Angle bend (harmonic) — split evenly among the three atoms.
    for (const auto& a : ff.lig_angles) {
        const Real* pi = lig_coords + a.i * 3;
        const Real* pj = lig_coords + a.j * 3;
        const Real* pk = lig_coords + a.k * 3;

        Real e_angle = ff_angle_term(pi, pj, pk, a.theta0, a.fc);
        Real third = e_angle / 3.0f;
        atom_terms[a.i].angle += third;
        atom_terms[a.j].angle += third;
        atom_terms[a.k].angle += third;
    }

    // 4. Inter-molecular LJ + Coulomb (ligand-receptor, within cutoff)
    //    Receptor coordinates come from ff.rec_atoms (DMS source), not from FixMol
    for (int i = 0; i < nlig; i++) {
        Real lx = lig_coords[i*3];
        Real ly = lig_coords[i*3+1];
        Real lz = lig_coords[i*3+2];

        for (int j = 0; j < nrec; j++) {
            Real dx = ff.rec_atoms.x[j] - lx;
            Real dy = ff.rec_atoms.y[j] - ly;
            Real dz = ff.rec_atoms.z[j] - lz;
            Real r2 = dx*dx + dy*dy + dz*dz;
            if (r2 >= FF_CUTOFF_SQ) continue;

            Real r = std::sqrt(r2);
            if (r < FF_MIN_DIST) r = FF_MIN_DIST;

            Real sig_ij = (ff.lig_atoms.sigma[i] + ff.rec_atoms.sigma[j]) * 0.5f;
            Real eps_ij = std::sqrt(ff.lig_atoms.epsilon[i] * ff.rec_atoms.epsilon[j]);

            Real dE_dummy = 0;
            Real e_lj   = ff_lj(r, sig_ij, eps_ij, &dE_dummy);
            Real e_coul = ff_coulomb(r, ff.lig_atoms.charge[i], ff.rec_atoms.charge[j], &dE_dummy);

            const Real weight = mode == FFMIN_CARTESIAN ? ff_receptor_switch(r).weight : 1;
            atom_terms[i].inter_lj      += weight * e_lj;
            atom_terms[i].inter_coulomb += weight * e_coul;
        }
    }

    // Compute totals
    for (int i = 0; i < nlig; i++) {
        atom_terms[i].total = atom_terms[i].inter_lj + atom_terms[i].inter_coulomb
                            + atom_terms[i].intra_lj + atom_terms[i].intra_coulomb
                            + atom_terms[i].torsion
                            + atom_terms[i].bond + atom_terms[i].angle;
    }

    return atom_terms;
}


void cal_grad_ff_cpu(const Real* aux_f, const FlexTopo& flex_topo,
                     const FlexPose* pose, FlexPoseGradient* out_g) {
    // Vina and internal FF use the same incremental pose update and all-atom projection.
    cal_grad_cpu(aux_f, flex_topo, pose, out_g);
}


Real cal_e_grad_ff_cpu(const FlexPose* pose, FlexPoseGradient* out_g,
                       const FlexTopo& flex_topo,
                       const FixMol& fix_mol, const FFMinData& ff,
                       Real* aux_f) {
    Real energy = cal_e_f_ff_cpu(pose, flex_topo, fix_mol, ff, aux_f);
    cal_grad_ff_cpu(aux_f, flex_topo, pose, out_g);
    return energy;
}


double cal_e_grad_cartesian_cpu(const FlexPose* pose, const FlexTopo& flex_topo,
                              const FixMol& fix_mol, const FFMinData& ff,
                              Real* grad, Real* aux_f, bool precise) {
    // aux_f already stores +dE/dx (see header convention). Gradient = aux_f directly.
    double energy = precise ? cal_e_f_ff_impl<double>(pose, flex_topo, fix_mol, ff, aux_f, FFMIN_CARTESIAN)
                            : cal_e_f_ff_impl<Real>(pose, flex_topo, fix_mol, ff, aux_f, FFMIN_CARTESIAN);
    std::memcpy(grad, aux_f, flex_topo.natom * 3 * sizeof(Real));
    return energy;
}
