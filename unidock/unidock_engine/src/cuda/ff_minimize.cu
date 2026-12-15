#include "ff_minimize.h"

#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <numeric>
#include <type_traits>
#include <spdlog/spdlog.h>
#include "bfgs.cuh"
#include "cpu/common_cpu.h"
#include "score/ff_geometry.h"
#include "score/gaff2.h"

namespace {
constexpr int threads = 256;

// Offsets keep the packed, read-only ligand topologies relocatable.
template <class T> struct Slice {
    size_t offset;
    int count;
    __device__ const T* at(const unsigned char* data) const {
        return reinterpret_cast<const T*>(data + offset);
    }
};
struct Packing {
    std::vector<unsigned char> bytes;
    template <class T> Slice<T> add(const std::vector<T>& v) {
        size_t start = (bytes.size() + alignof(T) - 1) / alignof(T) * alignof(T);
        bytes.resize(start + v.size() * sizeof(T));
        if (!v.empty())
            std::memcpy(bytes.data() + start, v.data(), v.size() * sizeof(T));
        return {start, static_cast<int>(v.size())};
    }
};

template <class T> class DeviceArray {
  public:
    T* data = nullptr;
    explicit DeviceArray(size_t n) {
        if (n)
            checkCUDA(cudaMalloc(&data, n * sizeof(T)));
    }
    explicit DeviceArray(const std::vector<T>& host) : DeviceArray(host.size()) {
        if (!host.empty())
            checkCUDA(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void read(std::vector<T>& host) const {
        if (!host.empty())
            checkCUDA(cudaMemcpy(host.data(), data, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
    ~DeviceArray() {
        if (data)
            cudaFree(data);
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

struct Atom {
    Real sigma, epsilon, charge;
};
struct ReceptorAtom {
    Real xyz[3];
    Atom param;
};
struct Cells {
    Real origin[3], width, box_penalty_slope;
    int shape[3];
    Slice<int> starts;
    Slice<ReceptorAtom> atoms;
};

Cells pack_receptor(Packing& pack, const FFAtomParams& r) {
    Cells c{};
    c.width = FF_CUTOFF;
    // The preceding Vina refinement changes the device penalty slope. The FF
    // stage uses the same box potential as its independent CPU evaluator.
    c.box_penalty_slope = g_cpu_constants.PENALTY_SLOPE;
    Real hi[3]{};
    const std::vector<Real>* xyz[]{&r.x, &r.y, &r.z};
    for (int k = 0; k < 3 && r.natom; k++) {
        if (!std::all_of(xyz[k]->begin(), xyz[k]->end(), [](Real x) { return std::isfinite(x); }))
            throw std::invalid_argument("Nonfinite receptor coordinate in FF cell list");
        auto mm = std::minmax_element(xyz[k]->begin(), xyz[k]->end());
        c.origin[k] = *mm.first;
        hi[k] = *mm.second;
    }
    // Coarsen a very sparse bounding box instead of allocating its empty volume.
    for (;;) {
        double cells = 1;
        for (int k = 0; k < 3; k++)
            cells *= floor((double(hi[k]) - c.origin[k]) / c.width) + 1;
        if (cells <= 8.0 * r.natom + 1024)
            break;
        c.width *= 2;
    }
    for (int k = 0; k < 3; k++)
        c.shape[k] = int(floor((double(hi[k]) - c.origin[k]) / c.width)) + 1;
    std::vector<int> starts(size_t(c.shape[0]) * c.shape[1] * c.shape[2] + 1), cell(r.natom);
    for (int i = 0; i < r.natom; i++) {
        for (int k = 0; k < 3; k++)
            cell[i] = cell[i] * c.shape[k] + int(floor((double((*xyz[k])[i]) - c.origin[k]) / c.width));
        starts[cell[i] + 1]++;
    }
    std::partial_sum(starts.begin(), starts.end(), starts.begin());
    std::vector<int> cursor = starts;
    std::vector<ReceptorAtom> sorted(r.natom);
    for (int i = 0; i < r.natom; i++)
        sorted[cursor[cell[i]]++] = {{r.x[i], r.y[i], r.z[i]}, {r.sigma[i], r.epsilon[i], r.charge[i]}};
    c.starts = pack.add(starts);
    c.atoms = pack.add(sorted);
    return c;
}

enum TermKind { Pair14, Stretch, Bend, Dihedral };
struct Term {
    TermKind kind;
    int atom[4];
    Real param[8];
};
struct TermValue {
    Real gradient[4][3];
};
struct Ligand {
    Slice<Atom> atoms;
    Slice<uint8_t> pairs, frozen;
    Slice<Term> terms;
    Slice<int> incidence, starts, axis, ranges, rotated, rotated_inds;
};

Ligand pack_ligand(Packing& pack, const FFCudaLigand& in) {
    const auto& ff = *in.ff;
    const int n = ff.lig_atoms.natom;
    if (n != in.molecule->natom || n <= 0 || in.molecule->torsions.size() != in.molecule->dihedrals.size() ||
        in.molecule->ff_only_torsions.size() != in.molecule->ff_only_dihedrals.size() ||
        ff.pair_type.size() != size_t(n) * (n - 1) / 2)
        throw std::invalid_argument("Inconsistent ligand atom, pair or torsion counts in FF minimization");
    std::vector<Atom> atoms(n);
    for (int i = 0; i < n; i++)
        atoms[i] = {ff.lig_atoms.sigma[i], ff.lig_atoms.epsilon[i], ff.lig_atoms.charge[i]};
    std::vector<uint8_t> frozen(n);
    for (int i : in.frozen_atoms)
        frozen.at(i) = 1;
    std::vector<Term> terms;
    std::vector<std::vector<int>> by_atom(n);
    auto add = [&](const Term& t, int count) {
        for (int j = 0; j < count; j++)
            by_atom.at(t.atom[j]).push_back(int(terms.size()) * 4 + j);
        terms.push_back(t);
    };
    for (const auto& p : ff.lig_pairs_14)
        add({Pair14, {p.i, p.j}, {p.aij, p.bij, p.qij}}, 2);
    for (const auto& b : ff.lig_bonds)
        add({Stretch, {b.i, b.j}, {b.r0, b.fc}}, 2);
    for (const auto& a : ff.lig_angles)
        add({Bend, {a.i, a.j, a.k}, {a.theta0, a.fc}}, 3);
    for (const auto& t : ff.lig_torsions) {
        Term term{Dihedral, {t.p0, t.p1, t.p2, t.p3}, {t.phi0}};
        std::copy_n(t.fc, 7, term.param + 1);
        add(term, 4);
    }
    std::vector<int> starts{0}, incidence;
    for (const auto& list : by_atom) {
        incidence.insert(incidence.end(), list.begin(), list.end());
        starts.push_back(incidence.size());
    }
    std::vector<int> axis, rotated, inds;
    auto add_axes = [&](const std::vector<UDTorsion>& torsions) {
        for (const auto& t : torsions) {
            axis.insert(axis.end(), {t.axis[0], t.axis[1]});
            inds.push_back(rotated.size());
            rotated.insert(rotated.end(), t.rotated_atoms.begin(), t.rotated_atoms.end());
            inds.push_back(int(rotated.size()) - 1);
        }
    };
    add_axes(in.molecule->torsions);
    add_axes(in.molecule->ff_only_torsions);
    return {pack.add(atoms),     pack.add(ff.pair_type),
            pack.add(frozen),    pack.add(terms),
            pack.add(incidence), pack.add(starts),
            pack.add(axis),      pack.add(std::vector<int>(axis.size(), 0)),
            pack.add(rotated),   pack.add(inds)};
}

template <bool Cartesian, class T>
__device__ T evaluate_term(const Term& t, const Real* xyz, TermValue& result) {
    result = {};
    const Real* a = xyz + 3 * t.atom[0];
    const Real* b = xyz + 3 * t.atom[1];
    T ab[3] = {T(b[0]) - a[0], T(b[1]) - a[1], T(b[2]) - a[2]}, deriv;
    if (t.kind == Stretch || t.kind == Pair14) {
        T r = sqrt(ff_dot3(ab, ab));
        if (t.kind == Stretch && r < EPSILON_FF)
            return 0;
        if (t.kind == Pair14)
            r = fmax(r, T(FF_MIN_DIST));
        T e = t.kind == Stretch ? ff_bond(r, t.param[0], t.param[1], &deriv)
                                   : ff_pair14(r, t.param[0], t.param[1], t.param[2], &deriv);
        if (Cartesian && t.kind == Pair14 && dot_product(ab, ab) < FF_MIN_DIST * FF_MIN_DIST)
            deriv = 0;
        for (int k = 0; k < 3; k++) {
            result.gradient[0][k] = -deriv / r * ab[k];
            result.gradient[1][k] = -result.gradient[0][k];
        }
        return e;
    }
    const Real* c = xyz + 3 * t.atom[2];
    auto& g = result.gradient;
    if (t.kind == Bend)
        return ff_angle_term<T>(a, b, c, t.param[0], t.param[1], g[0], g[1], g[2]);
    const Real* d = xyz + 3 * t.atom[3];
    T e = ff_torsion(compute_dihedral_angle<T>(a, b, c, d), t.param[0], t.param + 1, &deriv);
    distribute_dihedral_forces(a, b, c, d, deriv, g[0], g[1], g[2], g[3]);
    return e;
}

template <bool Cartesian, class T>
__device__ T pair_energy(const Real* x, const Real* y, const Atom& a, const Atom& b, bool receptor,
                            Real* gradient) {
    T delta[3] = {T(y[0]) - x[0], T(y[1]) - x[1], T(y[2]) - x[2]};
    T r2 = ff_dot3(delta, delta);
    if (receptor && r2 >= FF_CUTOFF_SQ)
        return 0;
    T r = fmax(sqrt(r2), T(FF_MIN_DIST)), dl, dc;
    T e = ff_lj(r, (a.sigma + b.sigma) * Real(.5), sqrt(a.epsilon * b.epsilon), &dl);
    e += ff_coulomb(r, a.charge, b.charge, &dc);
    T deriv = dl + dc;
    if (Cartesian && receptor) {
        auto sw = ff_receptor_switch(r);
        deriv = sw.weight * deriv + sw.derivative * e;
        e *= sw.weight;
    }
    if (Cartesian && r2 < FF_MIN_DIST * FF_MIN_DIST) deriv = 0;
    for (int k = 0; k < 3; k++)
        gradient[k] -= deriv / r * delta[k];
    return e;
}

template <class T, class Op> __device__ T reduce_block(T x, Op op) {
    using Reduction = cub::BlockReduce<T, threads>;
    __shared__ typename Reduction::TempStorage mem;
    __shared__ T result;
    T total = Reduction(mem).Reduce(x, op);
    if (!threadIdx.x)
        result = total;
    __syncthreads();
    total = result;
    __syncthreads();
    return total;
}

// Each warp owns an atom's Cartesian gradient. Bonded interactions are
// evaluated once and gathered in input order, avoiding shared force atomics.
template <bool Cartesian> using Energy = std::conditional_t<Cartesian, double, Real>;

template <bool Cartesian, class T = Real>
__device__ Energy<Cartesian> evaluate(const unsigned char* data, const Ligand& l, const Cells& cells, const Real* xyz,
                         Real* gradient, TermValue* term_values) {
    cg::thread_block_tile<32> tile = cg::tiled_partition<32>(cg::this_thread_block());
    Energy<Cartesian> e = 0;
    for (int j = threadIdx.x; j < l.terms.count; j += threads)
        e += evaluate_term<Cartesian, T>(l.terms.at(data)[j], xyz, term_values[j]);
    __syncthreads();
    const int lane = tile.thread_rank();
    for (int i = threadIdx.x / 32; i < l.atoms.count; i += threads / 32) {
        const Real* p = xyz + 3 * i;
        const Atom atom = l.atoms.at(data)[i];
        Real g[3] = {};
        for (int j = lane; j < l.atoms.count; j += 32) {
            if (j == i)
                continue;
            int hi = max(j, i), lo = min(j, i);
            if (l.pairs.at(data)[size_t(hi) * (hi - 1) / 2 + lo] != FF_PAIR_NORMAL)
                continue;
            T pair = pair_energy<Cartesian, T>(p, xyz + 3 * j, atom, l.atoms.at(data)[j], false, g);
            if (j > i)
                e += pair;
        }
        int cell[3];
        for (int k = 0; k < 3; k++) {
            double raw = floor((double(p[k]) - cells.origin[k]) / cells.width);
            cell[k] = int(fmin(double(cells.shape[k] + 1), fmax(-2., raw)));
        }
        const int* start = cells.starts.at(data);
        // Contiguous z cells share a single span in the sorted receptor.
        for (int x = max(0, cell[0] - 1); x <= min(cells.shape[0] - 1, cell[0] + 1); x++)
            for (int y = max(0, cell[1] - 1); y <= min(cells.shape[1] - 1, cell[1] + 1); y++) {
                int z0 = max(0, cell[2] - 1), z1 = min(cells.shape[2] - 1, cell[2] + 1);
                if (z0 > z1)
                    continue;
                int base = (x * cells.shape[1] + y) * cells.shape[2];
                for (int j = start[base + z0] + lane; j < start[base + z1 + 1]; j += 32) {
                    const auto& rec = cells.atoms.at(data)[j];
                    e += pair_energy<Cartesian, T>(p, rec.xyz, atom, rec.param, true, g);
                }
            }
        for (int k = 0; k < 3; k++)
            g[k] = cg::reduce(tile, g[k], cg::plus<Real>());
        if (!lane) {
            Real x = p[0], y = p[1], z = p[2];
            Real box_grad[3] = {};
            e += cal_box_penalty_clamp_coord(&x, &y, &z, box_grad, cells.box_penalty_slope);
            for (int k = 0; k < 3; k++)
                g[k] += box_grad[k];
            for (int j = l.starts.at(data)[i]; j < l.starts.at(data)[i + 1]; j++) {
                int id = l.incidence.at(data)[j];
                for (int k = 0; k < 3; k++)
                    g[k] += term_values[id / 4].gradient[id % 4][k];
            }
            for (int k = 0; k < 3; k++)
                gradient[3 * i + k] = g[k];
        }
    }
    return reduce_block(e, cg::plus<Energy<Cartesian>>());
}

struct Job {
    int ligand;
    size_t input, work, term_offset;
    FlexPose original, current, trial;
    Real initial_energy;
    CartesianStop stop;
    int accepted;
    Real gradient_norm;
    // Cartesian continuation reuses the device-side pose, Hessian and budget.
    int resume_step = -1;
    Real resume_scale;
    bool resume_restart;
};

__device__ FFBoxAxis ff_box_axis(int axis, Real slope) {
    if (axis == 0)
        return {BOX_X_LO, BOX_X_HI, slope};
    if (axis == 1)
        return {BOX_Y_LO, BOX_Y_HI, slope};
    return {BOX_Z_LO, BOX_Z_HI, slope};
}

template <bool Cartesian>
__device__ void project(const Ligand& l, const unsigned char* data, const FlexTopo& topo,
                        const FlexPose& pose, const Real* f, Real* g, Real slope) {
    if constexpr (Cartesian) {
        for (int k = threadIdx.x; k < 3 * topo.natom; k += threads)
            g[k * STRIDE_G] = l.frozen.at(data)[k / 3] ? 0 : ff_box_axis(k % 3, slope).gradient(pose.coords[k], f[k]);
    } else {
        cg::thread_block_tile<32> tile = cg::tiled_partition<32>(cg::this_thread_block());
        if (threadIdx.x < 32)
            cal_grad_warp(tile, f, topo, &pose, g);
    }
    __syncthreads();
}

__device__ bool bond_drift(const Ligand& l, const unsigned char* data, const Real* xyz) {
    bool bad = false;
    for (int j = threadIdx.x; j < l.terms.count; j += threads) {
        const Term& t = l.terms.at(data)[j];
        if (t.kind != Stretch || t.param[0] <= 1e-6f ||
            (l.frozen.at(data)[t.atom[0]] && l.frozen.at(data)[t.atom[1]]))
            continue;
        Real v[3];
        for (int k = 0; k < 3; k++)
            v[k] = xyz[3 * t.atom[0] + k] - xyz[3 * t.atom[1] + k];
        bad |= fabs(cal_norm(v) - t.param[0]) > Real(.2) * t.param[0];
    }
    return __syncthreads_or(bad);
}

template <bool Cartesian, bool Precise = false>
__global__ void minimize_kernel(const unsigned char* data, Cells cells, const Ligand* ligands, Job* jobs,
                                Real* io, Real* workspace, TermValue* terms, int steps, Real* initial_grad) {
    Job& j = jobs[blockIdx.x];
    if (Precise && j.resume_step < 0) return;
    using Scalar = std::conditional_t<Precise, double, Real>;
    const Ligand& l = ligands[j.ligand];
    FlexTopo topo{};
    topo.natom = l.atoms.count;
    topo.ntorsion = l.axis.count / 2;
    // These kinematic helpers only read the torsion tree.
    topo.axis_atoms = const_cast<int*>(l.axis.at(data));
    topo.range_inds = const_cast<int*>(l.ranges.at(data));
    topo.range_list = io; // valid base for empty ranges (FF never clamps to the torsion library)
    topo.rotated_inds = const_cast<int*>(l.rotated_inds.at(data));
    topo.rotated_atoms = const_cast<int*>(l.rotated.at(data));
    const int n = topo.natom, nt = topo.ntorsion, xyz = 3 * n, len = xyz + nt;
    const int dim = Cartesian ? xyz : dof_g + nt;
    const size_t nh = size_t(dim) * (dim + 1) / 2;
    cg::thread_block_tile<32> tile = cg::tiled_partition<32>(cg::this_thread_block());
    Real* w = workspace + j.work;
    Real* f = w + 2 * len;
    Real* h = f + xyz;
    Real* v = h + nh;
    Real* g = v + BV_G;
    Real* gn = v + BV_G_NEW;
    Real* p = v + BV_P;
    Real* y = v + BV_Y;
    Real* tmp = v + BV_MHY;
    FlexPose& cur = j.current;
    FlexPose& trial = j.trial;
    if constexpr (!Precise) {
        if (!threadIdx.x) {
            j.original.coords = io + j.input;
            j.original.dihedrals = j.original.coords + xyz;
            cur = j.original;
            cur.coords = w;
            cur.dihedrals = w + xyz;
            trial = j.original;
            trial.coords = w + len;
            trial.dihedrals = w + len + xyz;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < len; i += threads)
            w[i] = io[j.input + i];
        for (size_t i = threadIdx.x; i < size_t(STRIDE_G) * dim; i += threads)
            v[i] = 0;
        __syncthreads();
    }

    Energy<Cartesian> e = evaluate<Cartesian, Scalar>(data, l, cells, cur.coords, f, terms + j.term_offset);
    const auto original_e = e;
    if constexpr (!Precise) {
        if (!threadIdx.x) j.initial_energy = e;
        if (initial_grad)
            for (int i = threadIdx.x; i < xyz; i += threads)
                initial_grad[j.input + i] = f[i];
    }
    project<Cartesian>(l, data, topo, cur, f, g, cells.box_penalty_slope);
    __shared__ Real pg, gg, scale;
    if constexpr (Precise) {
        if (!threadIdx.x) scale = j.resume_scale;
        __syncthreads();
    } else {
        if (threadIdx.x < 32) {
            Real norm = g_dot_product_warp(tile, g, g, dim);
            if (!threadIdx.x)
                scale = Cartesian ? Real(.05) / fmax(sqrt(norm / xyz), Real(1e-6)) : Real(1);
        }
        for (size_t k = threadIdx.x; k < nh; k += threads)
            h[k] = 0;
        __syncthreads();
        for (int k = threadIdx.x; k < dim; k += threads)
            h[tri_mat_index(k, k)] = scale;
        __syncthreads();
    }

    bool restore = false;
    const bool project_bonds = Cartesian && !bond_drift(l, data, j.original.coords);
    int accepted = Precise ? j.accepted : 0;
    bool restarted = Precise && j.resume_restart;
    CartesianStop stop = CartesianStop::step_limit;
    for (int step = Precise ? j.resume_step : 0; step < steps; step++) {
        if (threadIdx.x < 32) {
            minus_mat_vec_product_warp(tile, p, h, g, dim);
            Real prod = g_dot_product_warp(tile, p, g, dim);
            Real norm = g_dot_product_warp(tile, g, g, dim);
            if (!threadIdx.x) {
                pg = prod;
                gg = norm;
            }
        }
        __syncthreads();
        Real alpha = 1;
        bool steepest = step == 0;
        if constexpr (Cartesian) {
            // Keep double arithmetic out of the main kernel's register footprint.
            // Resume this same iteration with a new energy and gradient in double.
            if (!Precise && gg < FF_CONVERGED_GRAD_SQ && isfinite(e)) {
                if (!threadIdx.x) {
                    j.resume_step = step;
                    j.resume_scale = scale;
                    j.resume_restart = restarted;
                    j.accepted = accepted;
                }
                return;
            }
            if (!isfinite(gg) || !isfinite(e)) {
                stop = CartesianStop::nonfinite;
                break;
            }
            if (gg < FF_CONVERGED_GRAD_SQ) {
                stop = CartesianStop::gradient;
                break;
            }
            // A severe initial clash can make the diagonal scale orders of magnitude
            // too small once it relaxes. Reinitialize after a hundredfold gradient drop.
            const bool clash_relaxed = scale < Real(1e-4) && scale * sqrt(gg / dim) < Real(.0005);
            if (restarted || clash_relaxed || !isfinite(pg) || pg >= 0) {
                // Retry from the last accepted point with a scaled identity inverse Hessian.
                steepest = true;
                const Real diag = Real(.05) / sqrt(gg / dim);
                for (size_t k = threadIdx.x; k < nh; k += threads)
                    h[k] = 0;
                __syncthreads();
                for (int k = threadIdx.x; k < dim; k += threads) {
                    h[tri_mat_index(k, k)] = diag;
                    p[k * STRIDE_G] = -diag * g[k * STRIDE_G];
                }
                if (!threadIdx.x) {
                    scale = diag;
                    pg = -diag * gg;
                }
                __syncthreads();
            }
            Real largest = 0;
            for (int k = threadIdx.x; k < dim; k += threads)
                largest = fmax(largest, fabs(p[k * STRIDE_G]));
            largest = reduce_block(largest, cg::greater<Real>());
            if (largest > Real(.1))
                alpha = Real(.1) / largest;
        }
        auto next = e;
        bool valid_step = false;
        bool found_feasible = false;
        constexpr int trials = Cartesian ? FF_CARTESIAN_LINE_SEARCH_TRIALS : 10;
        for (int attempt = 0; attempt < trials; attempt++) {
            if constexpr (Cartesian) {
                bool moved = false;
                for (int k = threadIdx.x; k < xyz; k += threads) {
                    const Real x = cur.coords[k];
                    const auto box = ff_box_axis(k % 3, cells.box_penalty_slope);
                    trial.coords[k] = l.frozen.at(data)[k / 3] ? x :
                        box.trial(x, x + alpha * p[k * STRIDE_G], g[k * STRIDE_G]);
                    moved |= trial.coords[k] != cur.coords[k];
                }
                if (!__syncthreads_or(moved)) {
                    found_feasible |= project_bonds;
                    break;
                }
            } else if (threadIdx.x < 32) {
                duplicate_pose_warp(tile, &trial, &cur, dof_x + nt, n);
                apply_grad_update_pose_warp<false, true>(tile, &trial, p, topo, alpha, tmp);
            }
            if constexpr (!Cartesian)
                __syncthreads();
            Real predicted = alpha * pg;
            if constexpr (Cartesian) {
                bool drift = bond_drift(l, data, trial.coords);
                if (drift) {
                    for (int sweep = 0; project_bonds && drift && sweep < 4; sweep++) {
                        if (!threadIdx.x) {
                            for (int k = 0; k < l.terms.count; k++) {
                                const Term& t = l.terms.at(data)[k];
                                if (t.kind != Stretch)
                                    continue;
                                int a = t.atom[0], b = t.atom[1];
                                project_ff_trial_bond(trial.coords + 3 * a, trial.coords + 3 * b, t.param[0],
                                                      l.frozen.at(data)[a], l.frozen.at(data)[b]);
                            }
                        }
                        __syncthreads();
                        drift = bond_drift(l, data, trial.coords);
                    }
                    if (drift) {
                        alpha *= Real(.5);
                        continue;
                    }
                }
                // Armijo and the secant update use the same rounded, projected step.
                Real dot = 0;
                for (int k = threadIdx.x; k < xyz; k += threads)
                    dot += (trial.coords[k] - cur.coords[k]) * g[k * STRIDE_G];
                predicted = reduce_block(dot, cg::plus<Real>());
                found_feasible = true;
                if (!(predicted < 0)) {
                    alpha *= Real(.5);
                    continue;
                }
            }
            next = evaluate<Cartesian, Scalar>(data, l, cells, trial.coords, f, terms + j.term_offset);
            if ((!Cartesian || isfinite(next)) && next - e < Real(.0001) * predicted) {
                if constexpr (Cartesian) {
                    bool invalid = false;
                    for (int k = threadIdx.x; k < xyz; k += threads)
                        invalid |= !l.frozen.at(data)[k / 3] && !isfinite(f[k]);
                    if (__syncthreads_or(invalid)) {
                        alpha *= Real(.5);
                        continue;
                    }
                }
                valid_step = true;
                break;
            }
            alpha *= Real(.5);
        }
        if constexpr (Cartesian) {
            if (!valid_step) {
                if (!Precise && ff_retry_precise(gg, steepest, found_feasible)) {
                    // All representable trials failed in float. Retry the same
                    // iteration in double before reporting a line-search stall.
                    if (!threadIdx.x) {
                        j.resume_step = step;
                        j.resume_scale = scale;
                        j.resume_restart = steepest;
                        j.accepted = accepted;
                    }
                    return;
                }
                if (steepest) {
                    stop = found_feasible ? CartesianStop::line_search : CartesianStop::bond_limit;
                    break;
                }
                restarted = true;
                continue;
            }
            accepted++;
            restarted = false;
        } else if (!isfinite(next)) {
            restore = true;
            break;
        }
        project<Cartesian>(l, data, topo, trial, f, gn, cells.box_penalty_slope);
        if constexpr (Cartesian) {
            // The secant update must use the actual step, including bond projection.
            for (int k = threadIdx.x; k < xyz; k += threads) {
                p[k * STRIDE_G] = trial.coords[k] - cur.coords[k];
                cur.coords[k] = trial.coords[k];
            }
            alpha = 1;
        } else if (threadIdx.x < 32) {
            duplicate_pose_warp(tile, &cur, &trial, dof_x + nt, n);
        }
        e = next;
        __syncthreads();
        if (!Cartesian && sqrt(gg) < Real(.1))
            break;
        for (int k = threadIdx.x; k < dim; k += threads)
            y[k * STRIDE_G] = gn[k * STRIDE_G] - g[k * STRIDE_G];
        __syncthreads();
        if (threadIdx.x < 32) {
            if (!Cartesian && step == 0) {
                Real yy = g_dot_product_warp(tile, y, y, dim);
                Real yp = g_dot_product_warp(tile, y, p, dim);
                if (fabs(yy) > EPSILON_cu)
                    for (int k = tile.thread_rank(); k < dim; k += 32)
                        h[tri_mat_index(k, k)] = alpha * yp / yy;
                tile.sync();
            }
            bfgs_update_hessian_warp(tile, h, dim, p, y, tmp, alpha);
            duplicate_grad_warp(tile, g, gn, dim);
        }
        __syncthreads();
    }
    if constexpr (Cartesian) {
        if (threadIdx.x < 32) {
            Real norm = sqrt(g_dot_product_warp(tile, g, g, dim));
            if (!threadIdx.x) {
                j.gradient_norm = norm;
                j.accepted = accepted;
                if (!isfinite(e) || !isfinite(norm)) stop = CartesianStop::nonfinite;
                else if (norm < Real(.1))
                    stop = (project_bonds || accepted) ? CartesianStop::gradient : CartesianStop::bond_limit;
                j.stop = stop;
            }
        }
    }
    // Commit atomically at pose level. The input also serves as the rollback snapshot.
    // original_e is the energy at the start of this pass, in its own precision.
    if (!restore && isfinite(e) && e <= original_e) {
        if (threadIdx.x < 32)
            duplicate_pose_warp(tile, &j.original, &cur, dof_x + nt, n);
    } else
        e = original_e;
    __syncthreads();
    if (!threadIdx.x)
        j.original.energy = e;
}

} // namespace

void minimize_ff_cuda(const std::vector<FFCudaLigand>& ligands, std::vector<FFCudaPose>& poses,
                      FFMinimizeMode mode, int steps, std::vector<std::vector<Real>>* initial_gradients) {
    if (poses.empty())
        return;
    Packing pack;
    Cells cells = pack_receptor(pack, ligands.at(poses.front().ligand).ff->rec_atoms);
    std::vector<Ligand> layouts;
    for (const auto& in : ligands)
        layouts.push_back(pack_ligand(pack, in));
    DeviceArray<unsigned char> data(pack.bytes);
    DeviceArray<Ligand> gpu_ligands(layouts);
    if (initial_gradients)
        initial_gradients->resize(poses.size());
    size_t free_bytes, total_bytes;
    checkCUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    const size_t budget = std::min<size_t>(256u << 20, free_bytes / 2);
    // DockTask catches stage failures and continues to rescoring. Stage every result
    // before committing so a later allocation or launch failure cannot mix refined
    // and unrefined poses in the same ranking.
    struct CompletedChunk {
        std::vector<Job> jobs;
        std::vector<Real> coords;
        std::vector<Real> gradients;
    };
    std::vector<CompletedChunk> completed;
    for (size_t first = 0; first < poses.size();) {
        std::vector<Job> jobs;
        std::vector<Real> input;
        size_t nwork = 0, nterms = 0;
        for (size_t i = first; i < poses.size(); i++) {
            const auto& source = poses[i];
            const auto& l = layouts.at(source.ligand);
            const auto& m = *ligands[source.ligand].molecule;
            size_t xyz = 3 * size_t(l.atoms.count), nt = l.axis.count / 2;
            size_t dim = mode == FFMIN_CARTESIAN ? xyz : dof_g + nt;
            if (dim * (dim + 1) > size_t(INT_MAX))
                throw std::length_error("FF CUDA Hessian exceeds the optimizer index range");
            size_t reals = 2 * (xyz + nt) + xyz + dim * (dim + 1) / 2 + STRIDE_G * dim;
            size_t bytes = (nwork + reals + input.size() + xyz + nt) * sizeof(Real) +
                           (nterms + l.terms.count) * sizeof(TermValue);
            if (!jobs.empty() && bytes > budget)
                break;
            Job j{};
            j.ligand = source.ligand;
            j.input = input.size();
            j.work = nwork;
            j.term_offset = nterms;
            j.original = *source.pose;
            jobs.push_back(j);
            input.insert(input.end(), source.pose->coords, source.pose->coords + xyz);
            if (!m.dihedrals.empty())
                input.insert(input.end(), source.pose->dihedrals,
                             source.pose->dihedrals + m.dihedrals.size());
            input.insert(input.end(), m.ff_only_dihedrals.begin(), m.ff_only_dihedrals.end());
            nwork += reals;
            nterms += l.terms.count;
        }
        DeviceArray<Real> io(input), work(nwork), grad(initial_gradients ? input.size() : 0);
        DeviceArray<TermValue> terms(std::max<size_t>(1, nterms));
        DeviceArray<Job> device_jobs(jobs);
        if (mode == FFMIN_CARTESIAN) {
            minimize_kernel<true><<<jobs.size(), threads>>>(data.data, cells, gpu_ligands.data,
                                                            device_jobs.data, io.data, work.data, terms.data,
                                                            steps, grad.data);
            checkCUDA(cudaGetLastError());
            if (steps > 0)
                minimize_kernel<true, true><<<jobs.size(), threads>>>(data.data, cells, gpu_ligands.data,
                    device_jobs.data, io.data, work.data, terms.data, steps, nullptr);
        } else
            minimize_kernel<false><<<jobs.size(), threads>>>(data.data, cells, gpu_ligands.data,
                                                             device_jobs.data, io.data, work.data, terms.data,
                                                             steps, grad.data);
        checkCUDA(cudaGetLastError());
        io.read(input);
        device_jobs.read(jobs);
        std::vector<Real> gradients(initial_gradients ? input.size() : 0);
        grad.read(gradients);
        first += jobs.size();
        completed.push_back({std::move(jobs), std::move(input), std::move(gradients)});
    }
    size_t index = 0;
    for (const auto& chunk : completed) {
        const auto& input = chunk.coords;
        const auto& gradients = chunk.gradients;
        for (const Job& j : chunk.jobs) {
            auto& dest = poses[index];
            const int xyz = 3 * layouts[j.ligand].atoms.count;
            Real sq = 0;
            for (int k = 0; k < xyz; k++)
                sq += square(input[j.input + k] - dest.pose->coords[k]);
            dest.rmsd = std::sqrt(sq / (xyz / 3));
            std::copy_n(input.data() + j.input, xyz, dest.pose->coords);
            if (mode != FFMIN_CARTESIAN) {
                std::copy_n(j.original.center, 3, dest.pose->center);
                std::copy_n(j.original.rot_vec, 4, dest.pose->rot_vec);
                const auto nt = ligands[j.ligand].molecule->dihedrals.size();
                if (nt)
                    std::copy_n(input.data() + j.input + xyz, nt, dest.pose->dihedrals);
            }
            if (mode == FFMIN_CARTESIAN) {
                dest.result = {j.stop, j.accepted, j.gradient_norm};
                spdlog::info("Cartesian FF pose {}: {} accepted steps, |grad|={:.4g}, stop={}",
                             index, j.accepted, j.gradient_norm, dest.result.status());
            }
            dest.initial_energy = j.initial_energy;
            dest.pose->energy = j.original.energy;
            if (initial_gradients)
                (*initial_gradients)[index].assign(gradients.begin() + j.input,
                                                   gradients.begin() + j.input + xyz);
            index++;
        }
    }
}
