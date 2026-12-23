//
// Created by Congcong Liu on 24-12-9.
//

#include <algorithm>
#include <array>
#include <limits>
#include <catch2/catch_amalgamated.hpp>

#include "optimize/bfgs.h"
#include "config/parse.h"
#include "cuda/common.cuh"
#include "cpu/common_cpu.h"
#include "cpu/score_cpu.h"
#include "cpu/spatial_grid.h"


// Both backends read their scoring constants from their own tables (constant memory on
// the device, g_cpu_constants on the host). Upload the same box and atom-type table to
// both so the CPU backend can serve as the reference for the GPU kernel.
static void init_device_constants(const AtomTypeProps& atp){
    DockParam dock_param;
    dock_param.box.x_lo = -30; dock_param.box.x_hi = 30;
    dock_param.box.y_lo = -30; dock_param.box.y_hi = 30;
    dock_param.box.z_lo = -30; dock_param.box.z_hi = 30;
    init_constants(dock_param, atp);
    init_constants_cpu(dock_param, atp);
    g_cpu_constants.USE_TORSION_PENALTY = false;
}

// CPU-backend energy and gradient of the same system (needs the receptor grid).
static Real cpu_ref(const FixMol& fix_mol, const FixParamVina& fix_param, const FlexParamVina& flex_param,
                    const FlexPose& x, const FlexTopo& flex_topo, FlexPoseGradient* out_g){
    free_spatial_grid(g_cpu_constants.receptor_grid);
    build_spatial_grid(g_cpu_constants.receptor_grid, fix_mol.coords, fix_param.atom_types, fix_mol.natom,
                       g_cpu_constants.atp, g_cpu_constants.vdw_radii);
    std::vector<Real> aux_f(flex_topo.natom * 3, 0);
    FlexPoseGradient g_tmp;
    std::vector<Real> torsions(flex_topo.ntorsion);
    g_tmp.dihedrals_g = torsions.data();
    if (out_g == nullptr) out_g = &g_tmp;
    return cal_e_grad_cpu(&x, out_g, flex_topo, fix_mol, flex_param, fix_param, aux_f.data());
}


void prepare_param_by_topo(const FlexTopo* flex_topo, const FixMol* fix_mol, const FixParamVina* fix_param, FlexParamVina* flex_param){
    flex_param->npair_intra = flex_topo->natom * (flex_topo->natom - 1) / 2;
    if (flex_param->npair_intra > 0){
        flex_param->pairs_intra = new int[flex_param->npair_intra * 2];
        flex_param->r1_plus_r2_intra = new Real[flex_param->npair_intra];
    }else{
        flex_param->pairs_intra = nullptr;
        flex_param->r1_plus_r2_intra = nullptr;
    }
    flex_param->atom_types = new int[flex_topo->natom];
    int ipair = 0;
    for (int i = 0; i < flex_topo->natom; i++){
        for (int j = i + 1; j < flex_topo->natom; j++){
            flex_param->pairs_intra[ipair * 2] = i;
            flex_param->pairs_intra[ipair * 2 + 1] = j;
            flex_param->r1_plus_r2_intra[ipair] = VN_VDW_RADII[flex_topo->vn_types[i]] + VN_VDW_RADII[flex_topo->vn_types[j]];
            ipair++;
        }
        flex_param->atom_types[i] = flex_topo->vn_types[i];
    }

    flex_param->npair_inter = flex_topo->natom * fix_mol->natom;
    flex_param->pairs_inter = new int[flex_param->npair_inter * 2];
    flex_param->r1_plus_r2_inter = new Real[flex_param->npair_inter];
    ipair = 0;
    for (int i = 0; i < flex_topo->natom; i++){
        for (int j = 0; j < fix_mol->natom; j++){
            flex_param->pairs_inter[ipair * 2] = i;
            flex_param->pairs_inter[ipair * 2 + 1] = j;
            flex_param->r1_plus_r2_inter[ipair] = VN_VDW_RADII[flex_param->atom_types[i]] + VN_VDW_RADII[fix_param->atom_types[j]];
            ipair++;
        }
    }
}

void prepare_flex_1(FixMol* fix_mol, FixParamVina* fix_param, FlexParamVina* flex_param,
    FlexPose* x, FlexTopo* flex_topo, FlexPose* out_x_new, FlexPoseGradient* out_g_new,
    Real r = 1.1){

    fix_mol->natom = 1;
    fix_mol->coords = new Real[3];
    fix_mol->coords[0] = 0.;
    fix_mol->coords[1] = 0.;
    fix_mol->coords[2] = 0.;
    fix_param->atom_types = new int[1];
    fix_param->atom_types[0] = VN_TYPE_C_H;

    flex_topo->natom = 1;
    flex_topo->vn_types = new int[1];
    flex_topo->vn_types[0] = VN_TYPE_C_H;

    prepare_param_by_topo(flex_topo, fix_mol, fix_param, flex_param);

    x->energy = 999;
    x->center[0] = r;
    x->center[1] = 0.;
    x->center[2] = 0.;
    x->coords = new Real[3];
    x->coords[0] = r;
    x->coords[1] = 0.;
    x->coords[2] = 0.;
    x->dihedrals = nullptr;

    out_x_new->energy = 999;
    out_x_new->coords = new Real[3];
    std::fill(out_x_new->coords, out_x_new->coords + 3, 0.);
    out_x_new->dihedrals = nullptr;

    out_g_new->dihedrals_g = nullptr;
}




TEST_CASE("test bfgs process", "[bfgs]"){
    Real out_e = 9999, out_alpha = -9999;
    FixMol fix_mol;
    FixParamVina fix_param;
    FlexParamVina flex_param{};
    FlexPose x;
    FlexTopo flex_topo;
    FlexPose out_x_new;
    FlexPoseGradient out_g_new;
    Vina vina;
    Real e_ref = 0;
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    init_device_constants(atp);

    //--------------- Test 1 -----------------
    // One Carbon as receptor, one Carbon as flex
    for (Real r = 0; r < 2; r += 0.5){
        // Set Receptor
        prepare_flex_1(&fix_mol, &fix_param, &flex_param, &x, &flex_topo, &out_x_new, &out_g_new, r);

        cal_e_grad_one_gpu(fix_mol, fix_param, flex_param, x, flex_topo, &out_g_new, &out_e);
        FlexPoseGradient g_cpu;
        e_ref = cpu_ref(fix_mol, fix_param, flex_param, x, flex_topo, &g_cpu);
        REQUIRE_THAT(out_e, Catch::Matchers::WithinAbs(e_ref, 1e-4));
        REQUIRE_THAT(out_g_new.center_g[0], Catch::Matchers::WithinAbs(g_cpu.center_g[0], 1e-4));
        REQUIRE_THAT(out_g_new.center_g[1], Catch::Matchers::WithinAbs(0, 1e-4));
        REQUIRE_THAT(out_g_new.center_g[2], Catch::Matchers::WithinAbs(0, 1e-4));
        REQUIRE_THAT(out_g_new.orientation_g[0], Catch::Matchers::WithinAbs(0, 1e-4));
        REQUIRE_THAT(out_g_new.orientation_g[1], Catch::Matchers::WithinAbs(0, 1e-4));
        REQUIRE_THAT(out_g_new.orientation_g[2], Catch::Matchers::WithinAbs(0, 1e-4));
    }

    // r == 1.5, record the g
    Real g[3] = { -out_g_new.center_g[0], -out_g_new.center_g[1], -out_g_new.center_g[2] };
    line_search_one_gpu(fix_mol, fix_param,
        flex_param, x,
        flex_topo,
        &out_x_new, &out_g_new, &out_e, &out_alpha);

    REQUIRE_THAT(out_alpha, Catch::Matchers::WithinAbs(1, 1e-4));
    REQUIRE_THAT(out_x_new.coords[0], Catch::Matchers::WithinAbs(x.coords[0] + out_alpha * g[0], 1e-4));
    REQUIRE_THAT(out_x_new.coords[1], Catch::Matchers::WithinAbs(x.coords[1] + out_alpha * g[1], 1e-4));
    REQUIRE_THAT(out_x_new.coords[2], Catch::Matchers::WithinAbs(x.coords[2] + out_alpha * g[2], 1e-4));
    REQUIRE_THAT(out_e, Catch::Matchers::WithinAbs(cpu_ref(fix_mol, fix_param, flex_param, out_x_new, flex_topo, nullptr), 1e-4));
    //![bfgs]
}


void pose_step_gpu(FlexPose& pose, const FlexTopo& topo, const FlexPoseGradient& step, Real alpha);

TEST_CASE("CUDA pose gradients follow incremental rotations", "[cal_e_grad_one][rotation]"){
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    init_device_constants(atp);

    // Four-atom chain, either rigid or rotatable about the central bond.
    Real origin[] = {-2, -1.5, -1};
    int types[] = {VN_TYPE_C_H, VN_TYPE_C_H, VN_TYPE_C_H, VN_TYPE_C_H};
    FixMol fix_mol{1, origin};
    FixParamVina fix_param{types};
    FlexTopo flex_topo{};
    flex_topo.natom = 4;
    flex_topo.ntorsion = GENERATE(0, 1);
    flex_topo.vn_types = types;
    int axis[] = {1, 2}, indices[] = {0, 0}, moving[] = {3}, ranges[] = {0, 0};
    Real limits[] = {-3, 3};
    flex_topo.axis_atoms = axis;
    flex_topo.rotated_inds = indices;
    flex_topo.rotated_atoms = moving;
    flex_topo.range_inds = ranges;
    flex_topo.range_list = limits;
    int pair[] = {0, 3};
    Real radii[] = {2 * VN_VDW_RADII[VN_TYPE_C_H]};
    FlexParamVina flex_param{};
    flex_param.atom_types = types;
    flex_param.npair_intra = 1;
    flex_param.pairs_intra = pair;
    flex_param.r1_plus_r2_intra = radii;

    auto evaluate = [&](const FlexPose& pose, FlexPoseGradient& grad){
        Real energy;
        cal_e_grad_one_gpu_cap(fix_mol, fix_param, flex_param, pose, flex_topo, &grad, &energy,
                               /*grid=*/false, /*authentic=*/false);
        return energy;
    };

    for (Real angle : {Real(0), Real(0.25), Real(1)}){
        CAPTURE(flex_topo.ntorsion, angle);
        std::array<Real, 12> xyz = {-1.5, .75, 0, -.75, 0, 0, .75, 0, 0, 1.25, .5, .75};
        Real dihedral = 0, twist = 0, dt = 0;
        FlexPose x{};
        x.coords = xyz.data();
        x.dihedrals = &dihedral;
        for (int k = 0; k < 3; ++k)
            x.center[k] = (xyz[k] + xyz[k+3] + xyz[k+6] + xyz[k+9]) / 4;
        FlexPoseGradient prior{};
        prior.dihedrals_g = &twist;
        prior.orientation_g[0] = Real(2) / 3;
        prior.orientation_g[1] = Real(-1) / 3;
        prior.orientation_g[2] = Real(2) / 3;
        pose_step_gpu(x, flex_topo, prior, angle);
        FlexPoseGradient grad{};
        grad.dihedrals_g = &dt;
        const Real energy = evaluate(x, grad);
        const Real e_ref = cpu_ref(fix_mol, fix_param, flex_param, x, flex_topo, nullptr);
        REQUIRE_THAT(energy, Catch::Matchers::WithinAbs(e_ref, 1e-4));

        // Each trial starts from the current coordinates. Perturbing prior instead
        // would differentiate the previous rotation in a different coordinate system.
        for (int i = 0; i < dof_g + flex_topo.ntorsion; ++i){
            CAPTURE(i);
            FlexPoseGradient direction{};
            Real torsion_step = 0;
            direction.dihedrals_g = &torsion_step;
            grad_index_write(&direction, i, 1);
            auto trial_energy = [&](Real alpha){
                auto trial_xyz = xyz;
                Real trial_dihedral = dihedral, trial_dt = 0;
                FlexPose trial = x;
                trial.coords = trial_xyz.data();
                trial.dihedrals = &trial_dihedral;
                pose_step_gpu(trial, flex_topo, direction, alpha);
                FlexPoseGradient unused{};
                unused.dihedrals_g = &trial_dt;
                return evaluate(trial, unused);
            };
            const Real h = Real(0.005);
            const Real numeric = (trial_energy(h) - trial_energy(-h)) / (2 * h);
            REQUIRE_THAT(grad_index_read(&grad, i), Catch::Matchers::WithinAbs(numeric, 0.001));
        }
    }

    //![cal_e_grad_one]
}

void box_trials_gpu(FlexPose& pose, const FlexTopo& topo, const FlexPoseGradient& step,
                    bool check_box, int* votes, int trials = 2, int* resets = nullptr);

TEST_CASE("CUDA box trials use the post-torsion centroid and discard rejected steps", "[box_trials]"){
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    DockParam params;
    params.box.x_lo = -2; params.box.x_hi = 2;
    params.box.y_lo = -2; params.box.y_hi = 4;
    params.box.z_lo = -3; params.box.z_hi = 1;
    init_constants(params,atp);

    // The atoms extend beyond the box. Only the all-atom centroid must lie inside.
    const std::array<Real,12> xyz = {-2,-5,0, -1,0,0, 1,0,0, 2,5,0};
    int types[4] = {VN_TYPE_C_H,VN_TYPE_C_H,VN_TYPE_C_H,VN_TYPE_C_H};
    int axis[2] = {1,2}, indices[2] = {}, mobile[1] = {3}, ranges[2] = {};
    Real limits[2] = {-3,3}, twist = 0;
    FlexTopo topo{4,0,types,axis,ranges,limits,indices,mobile};
    FlexPoseGradient step{};
    step.dihedrals_g = &twist;
    step.orientation_g[1] = 0.25f;
    struct Result {
        std::array<Real,12> coords;
        std::array<Real,3> center;
        Real angle = 0;
        int votes[2] = {};
    };
    auto run = [&](bool checked, Real single_alpha = 0){
        Result result{xyz};
        FlexPose pose{};
        pose.coords = result.coords.data();
        pose.dihedrals = &result.angle;
        if (single_alpha > 0) pose_step_gpu(pose,topo,step,single_alpha);
        else box_trials_gpu(pose,topo,step,checked,result.votes);
        std::copy_n(pose.center,3,result.center.begin());
        return result;
    };
    auto compare = [&](bool full_feasible){
        auto checked = run(true);
        auto legacy = run(false);
        REQUIRE(legacy.votes[0] == TILE_SIZE);
        REQUIRE(legacy.votes[1] == TILE_SIZE);
        REQUIRE(checked.votes[0] == (full_feasible ? TILE_SIZE : 0));
        REQUIRE(checked.votes[1] == TILE_SIZE);
        REQUIRE(checked.center == legacy.center);
        REQUIRE(checked.coords == legacy.coords);
        REQUIRE(checked.angle == legacy.angle);
        // A fresh half step uses neither the preceding pose nor its scratch.
        REQUIRE(checked.coords == run(false,0.5f).coords);
        return checked;
    };

    SECTION("Exact faces and corners are inclusive, the next float is outside"){
        const Real faces[3][2] = {{-2,2},{-2,4},{-3,1}};
        for (int i=0; i<3; ++i){
            for (Real face : faces[i]){
                CAPTURE(i,face);
                step.center_g[i] = face;
                compare(true);
                step.center_g[i] = std::nextafter(face,2*face);
                compare(false);
                step.center_g[i] = 0;
            }
        }
        step.center_g[0] = -2; step.center_g[1] = 4; step.center_g[2] = 1;
        compare(true);
        step.center_g[0] = 3; step.center_g[1] = 5; step.center_g[2] = -5;
        const auto half = compare(false);
        const std::array<Real,3> expected = {1.5f,2.5f,-2.5f}, midpoint = {0,1,-1};
        REQUIRE(half.center == expected);
        REQUIRE(run(false,1).center == midpoint);
    }

    SECTION("A mobile branch crosses the upper z face but a translation can compensate"){
        topo.ntorsion = 1;
        twist = Real(1.5707963267948966);
        // Centroid z = 5 sin(alpha * pi/2) / 4. The full step reaches 1.25 Å.
        const auto half = compare(false);
        REQUIRE_THAT(half.center[2], Catch::Matchers::WithinAbs(1.25*std::sin(twist/2),1e-6));
        REQUIRE_THAT(half.angle, Catch::Matchers::WithinAbs(twist/2,1e-6));
        REQUIRE(run(false,1).center[2] == -1);
        step.center_g[2] = -0.5f;
        compare(true);
    }

    SECTION("Nonfinite translations reject both trials on every lane"){
        for (Real v : {std::numeric_limits<Real>::infinity(),std::numeric_limits<Real>::quiet_NaN()}){
            step.center_g[1] = v;
            const auto invalid = run(true);
            REQUIRE(invalid.votes[0] == 0);
            REQUIRE(invalid.votes[1] == 0);
        }
    }

    SECTION("Constrained docking skips rigid increments"){
        set_constraint_docking(params,true);
        init_constants(params,atp);
        step.center_g[2] = 5;
        const auto result = run(true);
        set_constraint_docking(params,false);
        init_constants(params,atp);
        REQUIRE(result.votes[0] == TILE_SIZE);
        REQUIRE(result.votes[1] == TILE_SIZE);
        REQUIRE(result.coords == xyz);
    }
}

TEST_CASE("CUDA reports midpoint resets for the current trial only", "[reset_update]"){
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    DockParam params;
    params.box.x_lo = -2; params.box.x_hi = 4;
    params.box.y_lo = -4; params.box.y_hi = 6;
    params.box.z_lo = -3; params.box.z_hi = 1;
    init_constants(params,atp);

    int types[4] = {VN_TYPE_C_H,VN_TYPE_C_H,VN_TYPE_C_H,VN_TYPE_C_H};
    int axis[2] = {1,2}, indices[2] = {}, mobile[1] = {3}, ranges[2] = {};
    Real limits[2] = {-3,3}, twist = 0;
    FlexTopo topo{4,0,types,axis,ranges,limits,indices,mobile};
    FlexPoseGradient step{};
    step.dihedrals_g = &twist;
    Real z = 0;
    auto replay = [&](int trials, int first, int last){
        std::array<Real,12> xyz = {-2,-5,z, -1,0,z, 1,0,z, 2,5,z};
        auto original = xyz;
        Real angle = 0, old_angle = 0;
        FlexPose pose{}, old{};
        pose.coords = xyz.data(); old.coords = original.data();
        pose.center[2] = old.center[2] = z;
        pose.dihedrals = &angle; old.dihedrals = &old_angle;
        int votes[LINE_SEARCH_STEPS], resets[LINE_SEARCH_STEPS];
        box_trials_gpu(pose,topo,step,false,votes,trials,resets);
        for (int i=0; i<trials; ++i) REQUIRE(votes[i] == TILE_SIZE);
        REQUIRE(resets[0] == first);
        REQUIRE(resets[trials-1] == last);
        // Instrumenting the pose update must leave the legacy midpoint move intact.
        pose_step_gpu(old,topo,step,std::ldexp(Real(1),1-trials));
        REQUIRE(xyz == original);
        REQUIRE(angle == old_angle);
        for (int i=0; i<3; ++i){
            REQUIRE(pose.center[i] == old.center[i]);
            REQUIRE(pose.rot_vec[i] == old.rot_vec[i]);
        }
    };

    SECTION("A genuine translation to the midpoint is not a reset"){
        step.center_g[0] = 1; step.center_g[1] = 1; step.center_g[2] = -1;
        replay(1,0,0);
    }
    SECTION("A reset on any axis clears at the next feasible trial"){
        const Real faces[3][2] = {{-2,4},{-4,6},{-3,1}};
        step.orientation_g[1] = 0.25f;
        for (int i=0; i<3; ++i){
            for (Real face : faces[i]){
                CAPTURE(i,face);
                step.center_g[i] = face;
                replay(2,0,0);
                step.center_g[i] = std::nextafter(face,2*face);
                replay(1,1,1);
                replay(2,1,0);
                step.center_g[i] = 0;
            }
        }
    }
    SECTION("Torsion alone can trigger or clear a reset on the retained trial"){
        topo.ntorsion = 1;
        twist = Real(1.5707963267948966);
        replay(1,1,1);
        replay(2,1,0);
        // z(alpha) = 0.999 + 1.25 sin(pi * alpha). The full step fits, but
        // the final step at 1/512 exceeds the upper face at 1 Angstrom.
        z = 0.999f;
        twist = Real(3.141592653589793);
        replay(LINE_SEARCH_STEPS,0,1);
    }
}
