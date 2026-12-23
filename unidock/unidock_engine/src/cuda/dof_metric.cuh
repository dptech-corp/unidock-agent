#pragma once
// Optional metrics for the first local step of each unconstrained grid MC proposal.
// All atom coordinates (including hydrogens) and translation are in angstroms.
#ifndef UD2_MC_DOF_SCALE
#define UD2_MC_DOF_SCALE 0
#endif
#ifndef UD2_MC_CURVATURE_GUARD
#define UD2_MC_CURVATURE_GUARD 0
#endif
#ifndef UD2_MC_STEP_ANGSTROM
#define UD2_MC_STEP_ANGSTROM 0
#endif
static_assert(UD2_MC_STEP_ANGSTROM >= 0, "Expected a non-negative step target");

namespace dof_metric {

__device__ __forceinline__ void axis(const FlexPose* x, const FlexTopo& t, int j, Real* u){
    const Real* from = x->coords + 3*t.axis_atoms[2*j];
    const Real* to = x->coords + 3*t.axis_atoms[2*j+1];
    for (int d=0; d<3; ++d) u[d] = to[d] - from[d];
    const Real len = sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
    if (len <= EPSILON_cu){
        // Same convention as rotate_torsion_warp.
        u[0]=1; u[1]=0; u[2]=0;
    } else {
        for (int d=0; d<3; ++d) u[d] /= len;
    }
}

__device__ __forceinline__ void velocity(const Real* w, const Real* pos, const Real* origin, Real* v){
    const Real x = pos[0]-origin[0], y = pos[1]-origin[1], z = pos[2]-origin[2];
    v[0] = w[1]*z-w[2]*y;
    v[1] = w[2]*x-w[0]*z;
    v[2] = w[0]*y-w[1]*x;
}

// D_jj = 1 / max(1, sum_i |J_ij|^2 / N). The floor prevents amplifying
// short or nearly inactive rotors. Translation keeps unit weight.
template<class Tile>
__device__ __forceinline__ void initialize(const Tile& tile, const FlexPose* x, const FlexTopo& t, Real* h){
    Real moment[3]={};
    for (int i=tile.thread_rank(); i<t.natom; i+=tile.num_threads()){
        for (int d=0; d<3; ++d){
            const Real r=x->coords[3*i+d]-x->center[d];
            moment[d] += r*r;
        }
    }
    for (int d=0; d<3; ++d)
        moment[d]=cg::reduce(cg_tile(tile),moment[d],cg::plus<Real>());
    for (int d=tile.thread_rank(); d<3; d+=tile.num_threads()){
        const Real g=(moment[(d+1)%3]+moment[(d+2)%3])/t.natom;
        h[tri_mat_index(3+d,3+d)] = g>1 ? 1/g : 1;
    }
    for (int j=tile.thread_rank(); j<t.ntorsion; j+=tile.num_threads()){
        Real u[3], sum=0;
        axis(x,t,j,u);
        const Real* pivot=x->coords + 3*t.axis_atoms[2*j+1];
        for (int k=t.rotated_inds[2*j]; k<=t.rotated_inds[2*j+1]; ++k){
            Real v[3];
            velocity(u,x->coords+3*t.rotated_atoms[k],pivot,v);
            sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
        }
        const Real g=sum/t.natom;
        h[tri_mat_index(dof_g+j,dof_g+j)] = g>1 ? 1/g : 1;
    }
    tile.sync();
}

// The first secant pair rescales D by (s^T y)/(y^T D y) before the
// usual BFGS update. Keep the positive diagonal if scaling is invalid.
template<class Tile>
__device__ __forceinline__ void rescale(const Tile& tile, Real* h, const Real* y, int dim, Real sy){
    Real denom=0;
    for (int j=tile.thread_rank(); j<dim; j+=tile.num_threads()){
        const Real q=y[j*STRIDE_G];
        denom += h[tri_mat_index(j,j)]*q*q;
    }
    denom=cg::reduce(cg_tile(tile),denom,cg::plus<Real>());
    if (sy>=EPSILON_cu && denom>EPSILON_cu){
        const Real gamma=sy/denom;
        if (isfinite(gamma) && gamma>0){
            for (int j=tile.thread_rank(); j<dim; j+=tile.num_threads())
                h[tri_mat_index(j,j)] *= gamma;
        }
    }
    tile.sync();
}

// Estimate the largest first-order motion using the full Jp, including
// cancellation. The next line-search trial overwrites all 3*N scratch values.
template<class Tile>
__device__ __forceinline__ Real initial_step(const Tile& tile, const FlexPose* x,
                                             const FlexTopo& t, const Real* p, Real* scratch, Real target){
    const Real w[3]={p[3*STRIDE_G],p[4*STRIDE_G],p[5*STRIDE_G]};
    for (int i=tile.thread_rank(); i<t.natom; i+=tile.num_threads()){
        Real v[3];
        velocity(w,x->coords+3*i,x->center,v);
        for (int d=0; d<3; ++d) scratch[3*i+d]=p[d*STRIDE_G]+v[d];
    }
    tile.sync();
    // Torsion sets can overlap. Accumulate their contributions in order.
    for (int j=0; j<t.ntorsion; ++j){
        Real u[3];
        axis(x,t,j,u);
        const Real* pivot=x->coords + 3*t.axis_atoms[2*j+1];
        for (int k=t.rotated_inds[2*j]+tile.thread_rank(); k<=t.rotated_inds[2*j+1]; k+=tile.num_threads()){
            const int i=t.rotated_atoms[k];
            Real v[3];
            velocity(u,x->coords+3*i,pivot,v);
            for (int d=0; d<3; ++d) scratch[3*i+d]+=p[(dof_g+j)*STRIDE_G]*v[d];
        }
        tile.sync();
    }
    Real largest=0;
    for (int i=tile.thread_rank(); i<t.natom; i+=tile.num_threads()){
        const Real* v=scratch+3*i;
        const Real r2=v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
        if (r2>largest) largest=r2;
    }
    largest=cg::reduce(cg_tile(tile),largest,cg::greater<Real>());
    return target>0 && isfinite(largest) && largest>target*target ? target/sqrt(largest) : Real(1);
}

} // namespace dof_metric
