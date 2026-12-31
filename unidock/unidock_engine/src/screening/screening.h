#ifndef SCREENING_H
#define SCREENING_H

#include <array>
#include <iostream>
#include "model/model.h"
#include "constants/constants.h"
#include "format/dms_reader.h"


// ----------------------------------------------  Config ----------------------------------------------
struct Config {
    int MAX_NUM_OF_ATOMS;
    int MAX_NUM_OF_TORSION;

    constexpr Config(int num_atom, int num_torsion):
        MAX_NUM_OF_ATOMS(num_atom),
        MAX_NUM_OF_TORSION(num_torsion) {}
};

static constexpr Config SmallConfig{40, 8};
static constexpr Config MediumConfig{80, 16};
static constexpr Config LargeConfig{120, 24};
static constexpr Config ExtraLargeConfig{160, 32};

static constexpr int NGroup = 4;
inline constexpr int heuristic_opt_steps(int natom_max) { return (25 + natom_max) / 3; }
static constexpr std::array<const char*, NGroup + 1> GroupNames = {"small", "medium", "large", "extra", "overflow"};
static constexpr std::array<Config, NGroup> Configs = {SmallConfig, MediumConfig, LargeConfig, ExtraLargeConfig};
static constexpr int NatomThresholds[NGroup] = {SmallConfig.MAX_NUM_OF_ATOMS, MediumConfig.MAX_NUM_OF_ATOMS,
    LargeConfig.MAX_NUM_OF_ATOMS, ExtraLargeConfig.MAX_NUM_OF_ATOMS};
static constexpr int NTorsionThresholds[NGroup] = {SmallConfig.MAX_NUM_OF_TORSION, MediumConfig.MAX_NUM_OF_TORSION,
    LargeConfig.MAX_NUM_OF_TORSION, ExtraLargeConfig.MAX_NUM_OF_TORSION};




/// Select the backend and return the batch budget in MB. Fixed poses need only host memory.
int setup_screening_backend(const DockParam& params, int gpu_device_id);

// Rows in the request follow the original ligand order, even when grouping changes it.
void validate_atom_selections(const DockParam& params, const UDFlexMolList& ligands);
void validate_population_bias(const DockParam& params, const UDFlexMolList& ligands);
DockParam batch_parameters(const DockParam& params, const std::vector<int>& group,
                           int offset, int count);

void run_screening(UDFixMol & dpfix_mol, UDFlexMolList &dpflex_mols, const std::vector<std::string>& fns_flex,
                   const std::string &dp_out, DockParam& dock_param, int device_max_memory,
                   const std::vector<Real>& vdw_radii = {},
                   const AtomTypeProps& type_props = AtomTypeProps(),
                   std::string name_base = "ud2",
                   const std::vector<FFMinData>& ff_data_list = {},
                   const std::vector<SDFMolData>& sdf_data_list = {});





#endif
