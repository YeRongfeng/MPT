// Read-only, deterministic probe of the actual frontend on an all-free plane.
#include <front_end/kino_astar.h>
#include <fstream>
#include <cassert>

int main(int argc, char** argv) {
    ros::init(argc, argv, "scout_frontend_probe");
    ros::NodeHandle nh;
    auto map = std::make_shared<uneven_planner::UnevenMap>();
    map->init(nh);
    uneven_planner::KinoAstar planner;
    planner.init(nh);
    planner.setEnvironment(map);
    const Eigen::Vector3d start(6.657142202205108, .11978420621484709, -3.113904867278353);
    const Eigen::Vector3d goal(-3.8555955965173903, -5.131743175181644, 3.097232702820958);
    for (double steering : {-.3718, -.1859, 0., .1859, .3718}) {
        Eigen::Vector3d stationary;
        planner.stateTransit(start, stationary, Eigen::Vector2d(0., steering), 6.);
        assert(stationary.allFinite());
        assert((stationary-start).norm() < 1e-12);
    }
    const auto path = planner.plan(start, goal);
    if (path.empty()) return 3;
    double length = 0;
    for (size_t i = 0; i < path.size(); ++i) {
        assert(path[i].allFinite());
        if (i) length += (path[i]-path[i-1]).head(2).norm();
    }
    // Same formerly 50m all-free task. A near-direct forward path exists.
    assert(length < (goal-start).head(2).norm()+2.0);
    std::ofstream output(argv[1]);
    output.precision(17);
    for (const auto& pose : path) output << pose.transpose() << '\n';
    return 0;
}
