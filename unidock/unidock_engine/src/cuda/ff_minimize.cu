#include "ff_minimize.h"

#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <numeric>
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

__device__ Real evaluate_term(const Term& t, const Real* xyz, TermValue& result) {
    result = {};
    const Real* a = xyz + 3 * t.atom[0];
    const Real* b = xyz + 3 * t.atom[1];
    Real ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, deriv;
    if (t.kind == Stretch || t.kind == Pair14) {
        Real r = cal_norm(ab);
        if (t.kind == Stretch && r < EPSILON_FF)
            return 0;
        if (t.kind == Pair14)
            r = fmax(r, FF_MIN_DIST);
        Real e = t.kind == Stretch ? ff_bond(r, t.param[0], t.param[1], &deriv)
                                   : ff_pair14(r, t.param[0], t.param[1], t.param[2], &deriv);
        for (int k = 0; k < 3; k++) {
            result.gradient[0][k] = -deriv / r * ab[k];
            result.gradient[1][k] = -result.gradient[0][k];
        }
        return e;
    }
    const Real* c = xyz + 3 * t.atom[2];
    auto& g = result.gradient;
    if (t.kind == Bend) {
        Real bc[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]};
        Real la = cal_norm(ab), lc = cal_norm(bc);
        if (la < EPSILON_FF || lc < EPSILON_FF)
            return 0;
        Real cosine = -dot_product(ab, bc) / (la * lc);
        Real e = ff_angle(acos(fmax(Real(-1), fmin(Real(1), cosine))), t.param[0], t.param[1], &deriv);
        distribute_angle_forces(a, b, c, deriv, g[0], g[1], g[2]);
        return e;
    }
    const Real* d = xyz + 3 * t.atom[3];
    Real e = ff_torsion(compute_dihedral_angle(a, b, c, d), t.param[0], t.param + 1, &deriv);
    distribute_dihedral_forces(a, b, c, d, deriv, g[0], g[1], g[2], g[3]);
    return e;
}

__device__ Real pair_energy(const Real* x, const Real* y, const Atom& a, const Atom& b, bool receptor,
                            Real* gradient) {
    Real delta[3] = {y[0] - x[0], y[1] - x[1], y[2] - x[2]};
    Real r2 = dot_product(delta, delta);
    if (receptor && r2 >= FF_CUTOFF_SQ)
        return 0;
    Real r = fmax(sqrt(r2), FF_MIN_DIST), dl, dc;
    Real e = ff_lj(r, (a.sigma + b.sigma) * Real(.5), sqrt(a.epsilon * b.epsilon), &dl);
    e += ff_coulomb(r, a.charge, b.charge, &dc);
    for (int k = 0; k < 3; k++)
        gradient[k] -= (dl + dc) / r * delta[k];
    return e;
}

template <class Op> __device__ Real reduce_block(Real x, Op op) {
    using Reduction = cub::BlockReduce<Real, threads>;
    __shared__ typename Reduction::TempStorage mem;
    __shared__ Real result;
    Real total = Reduction(mem).Reduce(x, op);
    if (!threadIdx.x)
        result = total;
    __syncthreads();
    total = result;
    __syncthreads();
    return total;
}

// Each warp owns an atom's Cartesian gradient. Bonded interactions are
// evaluated once and gathered in input order, avoiding shared force atomics.
__device__ Real evaluate(const unsigned char* data, const Ligand& l, const Cells& cells, const Real* xyz,
                         Real* gradient, TermValue* term_values) {
    cg::thread_block_tile<32> tile = cg::tiled_partition<32>(cg::this_thread_block());
    Real e = 0;
    for (int j = threadIdx.x; j < l.terms.count; j += threads)
        e += evaluate_term(l.terms.at(data)[j], xyz, term_values[j]);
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
            Real pair = pair_energy(p, xyz + 3 * j, atom, l.atoms.at(data)[j], false, g);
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
                    e += pair_energy(p, rec.xyz, atom, rec.param, true, g);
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
    return reduce_block(e, cg::plus<Real>());
}

struct Job {
    int ligand;
    size_t input, work, term_offset;
    FlexPose original, current, trial;
    Real initial_energy;
};

template <bool Cartesian>
__device__ void project(const Ligand& l, const unsigned char* data, const FlexTopo& topo,
                        const FlexPose& pose, const Real* f, Real* g) {
    if constexpr (Cartesian) {
        for (int k = threadIdx.x; k < 3 * topo.natom; k += threads)
            g[k * STRIDE_G] = l.frozen.at(data)[k / 3] ? 0 : f[k];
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
        if (t.kind != Stretch || t.param[0] <= 1e-6f)
            continue;
        Real v[3];
        for (int k = 0; k < 3; k++)
            v[k] = xyz[3 * t.atom[0] + k] - xyz[3 * t.atom[1] + k];
        bad |= fabs(cal_norm(v) - t.param[0]) > Real(.2) * t.param[0];
    }
    return __syncthreads_or(bad);
}

template <bool Cartesian>
__global__ void minimize_kernel(const unsigned char* data, Cells cells, const Ligand* ligands, Job* jobs,
                                Real* io, Real* workspace, TermValue* terms, int steps, Real* initial_grad) {
    Job& j = jobs[blockIdx.x];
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

    Real e = evaluate(data, l, cells, cur.coords, f, terms + j.term_offset);
    const Real original_e = e;
    if (!threadIdx.x)
        j.initial_energy = e;
    if (initial_grad)
        for (int i = threadIdx.x; i < xyz; i += threads)
            initial_grad[j.input + i] = f[i];
    project<Cartesian>(l, data, topo, cur, f, g);
    __shared__ Real pg, gg, scale;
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

    bool restore = false;
    int rejects = 0;
    for (int step = 0; step < steps; step++) {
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
        if constexpr (Cartesian) {
            Real largest = 0;
            bool invalid = false;
            for (int k = threadIdx.x; k < dim; k += threads) {
                largest = fmax(largest, fabs(p[k * STRIDE_G]));
                invalid |= !isfinite(g[k * STRIDE_G]) || fabs(g[k * STRIDE_G]) > 1e6f;
            }
            if (__syncthreads_or(invalid)) {
                restore = true;
                break;
            }
            largest = reduce_block(largest, cg::greater<Real>());
            if (largest > 1e-6f)
                alpha = fmin(Real(1), Real(.1) / largest);
        }
        Real next = e;
        for (int attempt = 0; attempt < 10; attempt++) {
            if constexpr (Cartesian) {
                for (int k = threadIdx.x; k < xyz; k += threads)
                    trial.coords[k] =
                        l.frozen.at(data)[k / 3] ? cur.coords[k] : cur.coords[k] + alpha * p[k * STRIDE_G];
            } else if (threadIdx.x < 32) {
                duplicate_pose_warp(tile, &trial, &cur, dof_x + nt, n);
                apply_grad_update_pose_warp<false, true>(tile, &trial, p, topo, alpha, tmp);
            }
            __syncthreads();
            next = evaluate(data, l, cells, trial.coords, f, terms + j.term_offset);
            if (next - e < Real(.0001) * alpha * pg)
                break;
            alpha *= Real(.5);
        }
        if (!isfinite(next)) {
            restore = true;
            break;
        }
        if constexpr (Cartesian) {
            if (next >= e - Real(1e-6)) {
                if (++rejects >= 2)
                    break;
                for (int k = threadIdx.x; k < dim; k += threads)
                    h[tri_mat_index(k, k)] *= Real(.5);
                __syncthreads();
                continue;
            }
            rejects = 0;
            if (bond_drift(l, data, trial.coords)) {
                restore = true;
                break;
            }
        }
        project<Cartesian>(l, data, topo, trial, f, gn);
        if constexpr (Cartesian) {
            for (int k = threadIdx.x; k < xyz; k += threads)
                cur.coords[k] = trial.coords[k];
        } else if (threadIdx.x < 32) {
            duplicate_pose_warp(tile, &cur, &trial, dof_x + nt, n);
        }
        e = next;
        __syncthreads();
        if (sqrt(gg) < Real(.1))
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
    // Commit atomically at pose level. The input also serves as the rollback snapshot.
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
        if (mode == FFMIN_CARTESIAN)
            minimize_kernel<true><<<jobs.size(), threads>>>(data.data, cells, gpu_ligands.data,
                                                            device_jobs.data, io.data, work.data, terms.data,
                                                            steps, grad.data);
        else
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
            dest.initial_energy = j.initial_energy;
            dest.pose->energy = j.original.energy;
            if (initial_gradients)
                (*initial_gradients)[index].assign(gradients.begin() + j.input,
                                                   gradients.begin() + j.input + xyz);
            index++;
        }
    }
}
