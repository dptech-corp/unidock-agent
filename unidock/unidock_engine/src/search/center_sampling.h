#pragma once

#include <cmath>
#include <climits>
#include "myutils/mymath.h"

namespace center_sampling {

struct Interval {
    Real lo, hi;
};

// The radius is a starting-position heuristic. Keep the existing wall penalty
// and center just the affected axis if shrinking it leaves no interior.
SCOPE_INLINE Interval interval(Real lo, Real hi, Real radius) {
    const Real left = lo + radius, right = hi - radius;
    if (left < right && hi - lo > 2 * radius) return {left, right};
    const Real midpoint = lo * Real(0.5) + hi * Real(0.5);
    return {midpoint, midpoint};
}

SCOPE_INLINE Real draw(unsigned int word, Real lo, Real hi, Real radius, Real precision) {
    const Interval bounds = interval(lo, hi, radius);
    if (bounds.lo == bounds.hi) return bounds.lo;
    // Preserve the original order of operations on ordinary boxes.
    const auto bins = ceil((hi - lo - 2 * radius) / precision) + 1;
    if (!(bins >= 1 && static_cast<double>(bins) <= INT_MAX))
        return lo * Real(0.5) + hi * Real(0.5);
    return get_real_within_by_int(word, bounds.lo, bounds.hi, static_cast<int>(bins));
}

} // namespace center_sampling
