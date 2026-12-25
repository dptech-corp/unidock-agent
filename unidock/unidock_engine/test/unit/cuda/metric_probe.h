#pragma once

#include <vector>
#include "model/model.h"

// Snapshots of a single BFGS iteration. Matrices use the engine's packed upper triangle.
struct MetricProbe {
    int valid_lanes;
    std::vector<Real> initial, scaled, updated, direction, next_direction;
};

MetricProbe probe_metric_gpu(const FlexPose& pose, const FlexTopo& topo, int mode, Real lambda,
                             int state_flags, const std::vector<Real>& gradient,
                             const std::vector<Real>& delta, Real alpha);
