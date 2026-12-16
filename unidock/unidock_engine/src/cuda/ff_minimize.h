#pragma once

#include "format/dms_reader.h"

// A DockTask has one rigid receptor. The poses reference host storage after
// filtering and donor-H placement. Only the search dihedrals are written back.
struct FFCudaLigand {
    const FFMinData* ff;
    const UDFlexMol* molecule;
    std::vector<int> frozen_atoms;
};
struct FFCudaPose {
    int ligand;
    FlexPose* pose;
    Real initial_energy = 0;
    Real rmsd = 0;
    FFMinimizeResult result{};
};

void minimize_ff_cuda(const std::vector<FFCudaLigand>& ligands, std::vector<FFCudaPose>& poses,
                      FFMinimizeMode mode, int steps,
                      std::vector<std::vector<Real>>* initial_cartesian_gradients = nullptr);
