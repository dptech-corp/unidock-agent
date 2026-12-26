//
// Created by Congcong Liu on 24-11-21.
//

#ifndef CLUSTER_H
#define CLUSTER_H


#include <algorithm>
#include <cmath>
#include <vector>
#include "model/model.h"

inline int grid_refinement_limit(const DockParam& param, bool use_grid) {
    if (!param.refinement_enabled()) return 0;
    if (!use_grid || param.refine_top_k == -1) return -1;
    // Never shrink a larger explicitly requested output or reranking pool.
    return std::max({param.refine_top_k, param.rescore_pool, param.num_pose});
}

// Indices refer to the whole batch, but selection is independent for each ligand.
inline void select_refinement_candidates(std::vector<int>& ids, const std::vector<Real>& energies, int limit) {
    if (limit <= 0 || ids.size() <= static_cast<size_t>(limit)) return;
    std::nth_element(ids.begin(), ids.begin() + limit, ids.end(), [&](int a, int b) {
        const Real ea = energies[a], eb = energies[b];
        if (std::isnan(ea)) return std::isnan(eb) && a < b;
        if (std::isnan(eb)) return true;
        return ea == eb ? a < b : ea < eb;
    });
    ids.resize(limit);
    std::sort(ids.begin(), ids.end());  // Restore trajectory order for the GPU and host filter.
}

// Returns the cluster count before selection. Both output lists contain the retained IDs.
int cluster_cu(int* out_clustered_pose_inds_cu, int* out_npose_clustered, std::vector<std::vector<int>>* clustered_pose_inds_list,
                const FlexPose* poses_cu, const FlexTopo* list_flex_topo,
                Real* aux_list_e_cu, int* aux_list_cluster_cu, int* aux_rmsd_ij_cu,
                int nflex, int exhaustiveness, Real rmsd_limit, int refine_limit,
                const std::vector<std::vector<int>>& atom_indices = {});

#endif //CLUSTER_H
