#include <plan_manager/fixed_endpoint_constraints.h>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

using namespace uneven_planner;

int main() {
    const FixedEndpointLimits limits{.5, 5., 10., 1.6, .8, .05};
    const std::vector<double> flat{1., 0., 1., 0., 1., 1., .02};
    assert(checkFixedEndpointConstraints(flat,.05,9.81,limits).feasible);
    auto terrain = flat;
    terrain[6] = .08327887472735255;
    auto result = checkFixedEndpointConstraints(terrain,.05,9.81,limits);
    assert(!result.feasible && result.rejections[0] == "roughness");
    assert(std::fabs(result.residuals[5]-.03327887472735255) < 1e-14);
    terrain = flat;
    terrain[1] = std::sqrt(27.3805438355743114)/9.81;
    result = checkFixedEndpointConstraints(terrain,.05,9.81,limits);
    assert(!result.feasible && result.rejections[0] == "long_acc");
    assert(std::fabs(result.residuals[1]-2.3805438355743114) < 1e-12);
    terrain = flat; terrain[4] = .79;
    result = checkFixedEndpointConstraints(terrain,.05,9.81,limits);
    assert(!result.feasible && result.rejections[0] == "attitude");
    terrain = flat; terrain[3] = 1.1;
    result = checkFixedEndpointConstraints(terrain,.05,9.81,limits);
    assert(!result.feasible && result.rejections[0] == "lat_acc");
    result = checkFixedEndpointConstraints(flat,.6,9.81,limits);
    assert(!result.feasible && result.rejections[0] == "speed");
    terrain = flat; terrain[6] = .05;
    assert(checkFixedEndpointConstraints(terrain,.05,9.81,limits).feasible);
    terrain[6] += .00001;
    assert(!checkFixedEndpointConstraints(terrain,.05,9.81,limits).feasible);
    terrain = flat; terrain[0] = std::numeric_limits<double>::infinity();
    result = checkFixedEndpointConstraints(terrain,.05,9.81,limits);
    assert(!result.feasible && result.rejections[0] == "invalid_terrain");
    std::cout << "PASS flat and nominal boundary; roughness, gravity, attitude, lateral acceleration, speed, non-finite terrain\n";
}
