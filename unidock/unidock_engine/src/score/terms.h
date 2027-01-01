//
// The list of extension terms a ligand's search energy carries besides the Vina pair terms (plan step 5b), and the
// one dispatch both kernels call. A compile-time list of plain structs, one per term, read by the CPU and CUDA
// kernels through FlexParamVina::terms; no virtual calls, so the kernel keeps its register budget.
//
// Adding a term (step 6 did it for the ring bias): its struct and row data under ext/bias, a member of TermSet, its
// run-wide settings in TermSettings (filled from DockParam by term_settings_of), one line each in active_as and
// accumulate_as. The kernels (cpu/score_cpu.cpp "4.", cuda/bfgs.cuh "3b.") and the constant upload (cuda/common.cu,
// one struct) do not change; the new term's rows need their own per-ligand upload next to the bias rows'
// (cpu/task_cpu.cpp, cuda/task.cu, cuda/vina.cu).
//

#ifndef UD2_SCORE_TERMS_H
#define UD2_SCORE_TERMS_H

#include <algorithm>
#include <stdexcept>
#include <vector>
#include "ext/bias/bias_term.h"
#include "ext/bias/receptor_hbond.h"
#include "ext/bias/receptor_cation_pi.h"
#include "ext/bias/ring_term.h"

/**
 * @brief The run-wide settings of every term (DockParam::bias_type / bias_k / ring_bias), one struct. The CPU path reads
 * the copy every FlexParamVina carries (TermSet::settings, filled per ligand by DockTask::alloc_device); the CUDA
 * kernel reads the one __constant__ mirror g_term_settings (cuda/common.cuh) that init_constants uploads from the
 * same DockParam, so its guard stays a constant-memory operand and not a global load through FlexParamVina.
 */
struct TermSettings {
    int  bias_type = BT_NO;
    Real bias_k = 0.3;        // bias_k: scale of every bias row's V_set (atom rows and ring rows)
    RingBiasParams ring;      // the ring term's k, s, d0 (DockParam::ring_bias)
    Real hbond_dh[12]{};
    int hbond_nh = 1;
    bool hbond_receptor_cone = false;
    int site_count = 0;
    bool hbond_max = false;
    ReceptorHBondSite sites[MAX_HBOND_SITES]{};
    Real pi_k = 0;       // independent second weight in combined mode
    int cation_count = 0;
    bool cation_max = false;
    CationSite cations[MAX_CATION_SITES]{};
    int aromatic_count = 0;
    bool aromatic_max = false;
    AromaticSite aromatics[MAX_AROMATIC_SITES]{};
};

#if USE_CUDA
// Update only the extension terms, leaving native Vina and its angular H-bonds intact.
void upload_term_settings(const TermSettings& settings);
#endif

/// Keep the full settings for host diagnostics even when the current optimizer omits bias.
inline TermSettings term_settings_of(const DockParam& dock_param, bool bias_enabled = true){
    TermSettings s;
    s.bias_type = static_cast<int>(bias_enabled ? dock_param.bias_type : BT_NO);
    s.bias_k = dock_param.bias_k;
    s.pi_k = dock_param.bias_type == BT_RECEPTOR_COMBINED ? dock_param.pi_k : Real(0);
    if (dock_param.bias_type == BT_RECEPTOR_COMBINED &&
        (dock_param.hbond_resolved.empty() ||
         dock_param.cation_resolved.empty() == dock_param.aromatic_resolved.empty()))
        throw std::invalid_argument("Both receptor terms must have resolved sites");
    s.ring = dock_param.ring_bias;
    std::copy_n(dock_param.hbond_dh, 12, s.hbond_dh);
    s.hbond_nh = dock_param.hbond_nh;
    s.hbond_receptor_cone = dock_param.hbond_receptor_cone;
    if (dock_param.hbond_resolved.size() > MAX_HBOND_SITES ||
        dock_param.hbond_sites.size() != dock_param.hbond_resolved.size())
        throw std::invalid_argument("Invalid or unresolved receptor H-bond sites");
    s.site_count = static_cast<int>(dock_param.hbond_resolved.size());
    s.hbond_max = dock_param.hbond_max;
    std::copy(dock_param.hbond_resolved.begin(), dock_param.hbond_resolved.end(), s.sites);
    if (dock_param.cation_resolved.size() > MAX_CATION_SITES ||
        dock_param.cation_sites.size() != dock_param.cation_resolved.size() ||
        (dock_param.bias_type == BT_RECEPTOR_CATION_PI && dock_param.cation_resolved.empty()))
        throw std::invalid_argument("Invalid or unresolved receptor cation sites");
    s.cation_count = static_cast<int>(dock_param.cation_resolved.size());
    s.cation_max = dock_param.cation_max;
    std::copy(dock_param.cation_resolved.begin(), dock_param.cation_resolved.end(), s.cations);
    if (dock_param.aromatic_resolved.size() > MAX_AROMATIC_SITES ||
        dock_param.aromatic_sites.size() != dock_param.aromatic_resolved.size() ||
        (dock_param.bias_type == BT_RECEPTOR_PI_PI && dock_param.aromatic_resolved.empty()))
        throw std::invalid_argument("Invalid or unresolved receptor aromatic sites");
    for (const auto& site : dock_param.aromatic_resolved)
        if (site.count < 1 || site.count > 2)
            throw std::invalid_argument("Invalid receptor aromatic frame count");
    s.aromatic_count = static_cast<int>(dock_param.aromatic_resolved.size());
    s.aromatic_max = dock_param.aromatic_max;
    std::copy(dock_param.aromatic_resolved.begin(), dock_param.aromatic_resolved.end(), s.aromatics);
    return s;
}

inline TermSettings refinement_term_settings(const DockParam& dock_param) {
    const Real k = dock_param.bias_stages.refinement_k(dock_param.bias_k);
    const Real pi = dock_param.bias_type == BT_RECEPTOR_COMBINED ? dock_param.pi_refine_weight() : Real(0);
    auto settings = term_settings_of(dock_param, k != Real(0) || pi != Real(0));
    settings.pi_k = pi;
    settings.bias_k = k;
    return settings;
}

struct TermSet {
    ReceptorHBondTerm receptor;       // ligand acceptor IDs
    ReceptorHBondTerm ligand_donors;  // ligand D,H or D,-1-X pairs
    PositionBiasTerm bias;          // ext/bias: ud2align position bias (ud2_bias table)
    RingBiasTerm ring;              // ext/bias: ud2align aromatic-ring bias (ud2_ring_bias tables), scored under BT_ALIGN
    TermSettings settings;          // the CPU path's copy of the run's settings

    /// True when some term contributes under the settings s: the CUDA kernel's guard around accumulate_as and
    /// its tile.sync (a term with no rows for this ligand contributes nothing).
    SCOPE_INLINE bool active_as(const TermSettings& s) const {
        if (s.bias_type == BT_RECEPTOR_COMBINED)
            return ((receptor.n || ligand_donors.n) && s.bias_k > 0) ||
                   (ring.n && (s.cation_count || s.aromatic_count) && s.pi_k > 0);
        if (s.bias_type == BT_RECEPTOR_PI_PI)
            return ring.n > 0 && s.aromatic_count > 0 && s.bias_k > 0;
        if (s.bias_type == BT_RECEPTOR_CATION_PI)
            return ring.n > 0 && s.cation_count > 0 && s.bias_k > 0;
        if (s.bias_type == BT_RECEPTOR_HBOND)
            return (receptor.n > 0 || ligand_donors.n > 0) && s.bias_k > 0;
        return bias_active_as(s) || ring_active_as(s);
    }
    /// The position bias contributes: a bias type and the ligand's row table (all atoms, possibly without rows).
    SCOPE_INLINE bool bias_active_as(const TermSettings& s) const {
        return (s.bias_type == BT_POS || s.bias_type == BT_ALIGN) && bias.inds != nullptr;
    }
    /// The ring bias contributes: Z-align bias and ring rows for this ligand (the October gate).
    SCOPE_INLINE bool ring_active_as(const TermSettings& s) const { return s.bias_type == BT_ALIGN && ring.n > 0; }

    void bind_receptor_rows(const UDFlexMol& m) {
        receptor = {m.hbond_acceptors.data(), static_cast<int>(m.hbond_acceptors.size())};
        ligand_donors = {m.hbond_donor_pairs.data(), static_cast<int>(m.hbond_donor_pairs.size())};
    }

    // The sum uses one optimum per receptor atom. For max, first select
    // winning sites, then average their subgradients at exact ties. Within
    // each site the single-site calculation still shares tied triplets.
    SCOPE_INLINE void accumulate_sites(const TermSettings& s, int lane, int stride,
                                       const Real* coords, Real& energy, Real* aux_f) const {
        unsigned winners = 0;
        int tied_sites = 0;
        if (s.hbond_max) {
            Real best = 0;
            for (int i = 0; i < s.site_count; ++i) {
                const auto& site = s.sites[i];
                const auto& rows = site.nh ? receptor : ligand_donors;
                if (!rows.n) continue;
                int ties;
                const Real w = site.cone
                    ? rows.maximum<true>(site.dh, 1, lane, stride, coords, ties)
                    : rows.maximum(site.dh, site.nh, lane, stride, coords, ties);
                if (w > best) {
                    best = w;
                    winners = 1u << i;
                    tied_sites = 1;
                } else if (w == best && w > 0) {
                    winners |= 1u << i;
                    ++tied_sites;
                }
            }
            if (!tied_sites) return;
            if (lane == 0) energy -= Real(120) * s.bias_k * best;
            if (best == 1) return;
        }
        const Real k = s.hbond_max ? s.bias_k / tied_sites : s.bias_k;
        for (int i = 0; i < s.site_count; ++i) {
            if (s.hbond_max && !(winners & (1u << i))) continue;
            const auto& site = s.sites[i];
            const auto& rows = site.nh ? receptor : ligand_donors;
            Real e = 0;
            if (site.cone)
                rows.accumulate<true>(site.dh, 1, k, lane, stride, coords, e, aux_f);
            else
                rows.accumulate(site.dh, site.nh, k, lane, stride, coords, e, aux_f);
            if (!s.hbond_max) energy += e;
#ifdef __CUDA_ARCH__
            // Different winners can write a common atom (including D or X).
            __syncwarp();
#endif
        }
    }

    /// Energy and +dE/dx of every term, in order, under the settings s: the position bias on atoms lane,
    /// lane + stride, ... below natom (one lane per atom, so aux_f is written without atomics), then the ring bias
    /// on rows lane, lane + stride, ... (atomics on the device). Each term guards itself, so the plain run (every
    /// term off) adds nothing. On the device the warp is synchronised between the two (lane i's plain += on its
    /// atom must land before another lane's atomic on the same atom), as the October kernel did with its tile.sync
    /// between blocks 3b and 3c; the caller's tile.sync follows the last term.
    SCOPE_INLINE void accumulate_as(const TermSettings& s, int lane, int stride, int natom, const Real* coords,
                                    const int* types, Real& energy, Real* aux_f,
                                    Real* parts = nullptr) const {
        const bool combined = s.bias_type == BT_RECEPTOR_COMBINED;
        if (combined || (s.bias_type == BT_RECEPTOR_HBOND && s.site_count)) {
            if (parts) parts[0] = 0;
            if (s.bias_k != 0) accumulate_sites(s, lane, stride, coords, parts ? parts[0] : energy, aux_f);
            if (parts) energy += parts[0];
            if (!combined) return;
#ifdef __CUDA_ARCH__
            // An H-bond partner may also belong to the winning aromatic ring.
            __syncwarp();
#endif
        }
        if (combined || s.bias_type == BT_RECEPTOR_CATION_PI || s.bias_type == BT_RECEPTOR_PI_PI) {
            if (parts) parts[1] = 0;
            const Real k = combined ? s.pi_k : s.bias_k;
            Real& e = parts ? parts[1] : energy;
            if (s.aromatic_count)
                PiPiTerm::accumulate(ring, s.aromatics, s.aromatic_count, s.aromatic_max,
                                     k, lane, stride, coords, e, aux_f);
            else
                CationPiTerm::accumulate(ring, s.cations, s.cation_count, s.cation_max,
                                         k, lane, stride, coords, e, aux_f);
            if (parts) energy += parts[1];
            return;
        }
        if (s.bias_type == BT_RECEPTOR_HBOND) {
            // Specialize once per site so the existing explicit-H calculation
            // stays independent of the cone branch inside the candidate loop.
            if (s.hbond_receptor_cone)
                receptor.accumulate<true>(s.hbond_dh, 1, s.bias_k, lane, stride, coords, energy, aux_f);
            else if (s.hbond_nh)
                receptor.accumulate(s.hbond_dh, s.hbond_nh, s.bias_k, lane, stride, coords, energy, aux_f);
            else
                ligand_donors.accumulate(s.hbond_dh, 0, s.bias_k, lane, stride, coords, energy, aux_f);
            return;
        }
        const bool bias_on = bias_active_as(s);
        if (bias_on){
            bias.accumulate_as(s.bias_type, s.bias_k, lane, stride, natom, coords, types, energy, aux_f);
        }
        if (ring_active_as(s)){
#ifdef __CUDA_ARCH__
            if (bias_on) __syncwarp();
#endif
            ring.accumulate_as(s.bias_k, s.ring, lane, stride, coords, energy, aux_f);
        }
    }

    /// active_as / accumulate_as under this struct's own settings (the CPU path; serial: lane 0, stride 1).
    SCOPE_INLINE bool active() const { return active_as(settings); }
    SCOPE_INLINE void accumulate(int natom, const Real* coords, const int* types, Real& energy, Real* aux_f) const {
        accumulate_as(settings, 0, 1, natom, coords, types, energy, aux_f);
    }
};

/**
 * @brief One ligand's TermSet on the host, for the pose pass (DockTask::run_score, plan step 7): the position-bias
 * rows flattened once by flatten_bias_rows, the layout the CPU fill (cpu/task_cpu.cpp) and the CUDA fill
 * (cuda/task.cu) share, so both builds evaluate the same rows; the ring term on the ligand's own rows
 * (UDFlexMol::ring, as the CPU fill points it); the run's settings (term_settings_of). energy() is TermSet::accumulate,
 * the code both kernels run, at one pose's coordinates, its force going to a scratch buffer that is dropped.
 * Points into its own vectors and into the ligand, so it is not copied and the ligand outlives it. One per ligand
 * and thread: energy() writes the scratch buffer.
 */
struct HostTermSet {
    std::vector<int> bias_inds;     // natom * 2
    std::vector<Real> bias_params;  // bias.rows.size() * 5
    std::vector<Real> scratch_f;    // natom * 3, the dropped +dE/dx
    const int* types;               // the ligand's vina types (the hydrogen switch of the Z-align potential)
    int natom;
    TermSet terms;

    HostTermSet(const UDFlexMol& m, const TermSettings& s)
        : bias_inds(m.natom * 2), bias_params(m.bias.rows.size() * 5), scratch_f(m.natom * 3),
          types(m.vina_types.data()), natom(m.natom){
        flatten_bias_rows(m, bias_inds.data(), bias_params.data());
        terms.bias.inds = bias_inds.data();
        terms.bias.params = bias_params.data();   // read only through an atom's row range, so never when empty
        const auto& rows = m.search_rings(s.bias_type);
        terms.ring.n = static_cast<int>(rows.size());
        terms.ring.rows = rows.empty() ? nullptr : rows.data();
        terms.bind_receptor_rows(m);
        terms.settings = s;
    }
    HostTermSet(const HostTermSet&) = delete;
    HostTermSet& operator=(const HostTermSet&) = delete;

    /// Energy of every term at coords (natom * 3), in the order the search adds them (atom bias, then ring bias);
    /// 0 when every term is off under the settings.
    Real energy(const Real* coords, Real* parts = nullptr){
        std::fill(scratch_f.begin(), scratch_f.end(), Real(0));
        Real e = 0;
        terms.accumulate_as(terms.settings, 0, 1, natom, coords, types, e, scratch_f.data(), parts);
        return e;
    }
};

#endif // UD2_SCORE_TERMS_H
