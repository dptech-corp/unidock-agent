#pragma once

#include <cmath>
#include <climits>
#include "myutils/mymath.h"

namespace center_sampling {

struct Interval {
    Real lo, hi;
};

// A sampled face can round outside when the translated coordinates are
// averaged again. Leave a few ULPs of clearance, even on a narrow axis.
SCOPE_INLINE Real inner_target(Real target, Real lo, Real hi) {
    const Real scale = fmax(Real(1), fmax(fabs(lo), fabs(hi)));
    const Real margin = fmin((hi - lo) * Real(0.5), Real(8) * EPSILON * scale);
    return clamp_by_range(target, hi - margin, lo + margin);
}

// Both position and torsion draws ultimately take a remainder by a signed int.
// Check before conversion, including the float value just above INT_MAX.
SCOPE_INLINE int bin_count(Real span, Real precision) {
    if (!(span > 0 && precision > 0)) return 0;
    const auto bins = ceil(span / precision) + 1;
    if (!(bins >= 1 && static_cast<double>(bins) <= INT_MAX)) return 0;
    return static_cast<int>(bins);
}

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
    const int bins = bin_count(hi - lo - 2 * radius, precision);
    if (!bins) return lo * Real(0.5) + hi * Real(0.5);
    return get_real_within_by_int(word, bounds.lo, bounds.hi, bins);
}

} // namespace center_sampling
