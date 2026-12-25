#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cudadem {
constexpr int64_t no_output_step = std::numeric_limits<int64_t>::max();
inline int64_t next_requested_output_step(const int64_t* steps, int count, int64_t completed) {
    if (count <= 0) return no_output_step;
    const auto next = std::upper_bound(steps, steps + count, completed);
    return next == steps + count ? no_output_step : *next;
}
inline bool requested_output_step(const int64_t* steps, int count, int64_t completed) {
    return count > 0 && std::binary_search(steps, steps + count, completed);
}
// Never open a RESPA macro over a requested closed integration step.
inline int cap_steps_at_output(int capacity, int64_t current, int64_t next) {
    if (next == no_output_step || next <= current) return capacity;
    return static_cast<int>(std::min<int64_t>(capacity, next - current));
}


// Preserve the configured fixed timestep except for the last step before a
// finite time limit. The shortened step makes force sampling and the stored
// terminating state land on the requested endpoint instead of overshooting it.
inline double terminal_limited_step_dt(
    double current_time,
    double nominal_dt,
    double stop_time) {
    if (!(nominal_dt > 0.0) || !std::isfinite(nominal_dt)) return nominal_dt;
    const double remaining = stop_time - current_time;
    if (remaining > 0.0 && remaining < nominal_dt) return remaining;
    return nominal_dt;
}

// A RESPA macro-step uses symmetric outer kicks. When its last inner step is
// shortened, both outer half-kicks must be based on the actual accumulated
// inner-step span rather than inner_count * nominal_dt.
inline double terminal_limited_respa_span(
    double current_time,
    double nominal_dt,
    int inner_count,
    double stop_time) {
    const double nominal_span =
        static_cast<double>(std::max(inner_count, 0)) * nominal_dt;
    if (!(nominal_span > 0.0) || !std::isfinite(nominal_span)) {
        return nominal_span;
    }
    const double remaining = stop_time - current_time;
    if (remaining > 0.0 && remaining < nominal_span) return remaining;
    return nominal_span;
}

}  // namespace cudadem
