#include <plan_manager/trajectory_overlap.h>
#include <cassert>
#include <cmath>
#include <iostream>

using Points = std::vector<Eigen::Vector2d>;

bool oldOverlap(const Points& points) {
    for (std::size_t i = 0; i < points.size(); ++i)
        for (std::size_t j = i+3; j < points.size(); ++j)
            if ((points[i]-points[j]).norm() < .03) return true;
    return false;
}

int main() {
    // The observed failure: endpoint braking is slow, but progresses forward.
    Points braking = {{0., 0.}, {.1, 0.}, {.2, 0.}, {.21, 0.}, {.22, 0.}, {.227, 0.}};
    assert(oldOverlap(braking));
    assert(!uneven_planner::findTrajectoryOverlap(braking, .03).found);
    std::cout << "PASS endpoint braking is not overlap\n";

    Points stationary = {{0., 0.}, {.1, 0.}, {.1, 0.}, {.1, 0.}, {.1, 0.}, {.1, 0.}};
    assert(oldOverlap(stationary));
    assert(!uneven_planner::findTrajectoryOverlap(stationary, .03).found);
    std::cout << "PASS stationary endpoint has no division by zero or false overlap\n";

    // Endpoints are far apart: point-only comparisons miss this crossing.
    Points crossing = {{-1., -1.}, {1., 1.}, {-1., 1.}, {1., -1.}};
    assert(!oldOverlap(crossing));
    const auto hit = uneven_planner::findTrajectoryOverlap(crossing, .03);
    assert(hit.found && hit.distance < 1e-12);
    assert(std::fabs(hit.first_fraction-.5) < 1e-12);
    std::cout << "PASS between-sample crossing retained\n";

    Points near_return = {{0., 0.}, {1., 0.}, {1., 1.}, {0., 1.}, {0., .02}, {1., .02}};
    assert(uneven_planner::findTrajectoryOverlap(near_return, .03).found);
    std::cout << "PASS nonlocal near-return within original 3cm rejected\n";

    Points clear_return = {{0., 0.}, {1., 0.}, {1., 1.}, {0., 1.}, {0., .05}, {.8, .05}};
    assert(!uneven_planner::findTrajectoryOverlap(clear_return, .03).found);
    std::cout << "PASS nonlocal path outside original 3cm retained\n";

    Points retracing = {{0., 0.}, {.5, 0.}, {1., 0.}, {.5, 0.}, {0., 0.}};
    assert(uneven_planner::findTrajectoryOverlap(retracing, .03).found);
    Points small_crossing = {{0., 0.}, {.01, .01}, {0., .01}, {.01, 0.}};
    assert(uneven_planner::findTrajectoryOverlap(small_crossing, .03).found);
    std::cout << "PASS true retracing and small crossing not hidden by local-arc exclusion\n";

    Points refined;
    for (std::size_t i = 0; i+1 < braking.size(); ++i)
        for (int k = 0; k < 10; ++k)
            refined.push_back(braking[i]+(braking[i+1]-braking[i])*(double(k)/10.));
    refined.push_back(braking.back());
    assert(!uneven_planner::findTrajectoryOverlap(refined, .03).found);
    assert(!uneven_planner::findTrajectoryOverlap({}, .03).found);
    assert(!uneven_planner::findTrajectoryOverlap({{0., 0.}}, .03).found);
    std::cout << "PASS endpoint sampling refinement and short inputs\n";
}
