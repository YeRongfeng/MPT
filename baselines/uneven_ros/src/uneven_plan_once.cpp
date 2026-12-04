#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <memory>
#include <vector>

#include <ros/ros.h>

#include "back_end/alm_traj_opt.h"
#include "front_end/kino_astar.h"
#include "uneven_map/uneven_map.h"

namespace {

void smooth_yaw(std::vector<Eigen::Vector3d>& path) {
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    double dyaw = path[i + 1].z() - path[i].z();
    while (dyaw >= M_PI / 2.0) {
      path[i + 1].z() -= 2.0 * M_PI;
      dyaw = path[i + 1].z() - path[i].z();
    }
    while (dyaw <= -M_PI / 2.0) {
      path[i + 1].z() += 2.0 * M_PI;
      dyaw = path[i + 1].z() - path[i].z();
    }
  }
}

bool build_initial_conditions(
    const std::vector<Eigen::Vector3d>& init_path,
    double piece_len,
    double yaw_piece_times,
    double init_sig_vel,
    double mean_vel,
    double init_time_times,
    Eigen::Matrix<double, 2, 3>& init_xy,
    Eigen::Matrix<double, 2, 3>& end_xy,
    Eigen::Vector3d& init_yaw,
    Eigen::Vector3d& end_yaw,
    Eigen::MatrixXd& inner_xy,
    Eigen::VectorXd& inner_yaw,
    double& total_time) {
  if (init_path.size() < 2) {
    return false;
  }

  init_xy << init_path.front().x(), 0.0, 0.0,
             init_path.front().y(), 0.0, 0.0;
  end_xy << init_path.back().x(), 0.0, 0.0,
            init_path.back().y(), 0.0, 0.0;
  init_yaw << init_path.front().z(), 0.0, 0.0;
  end_yaw << init_path.back().z(), 0.0, 0.0;
  init_xy.col(1) << init_sig_vel * std::cos(init_yaw(0)),
                    init_sig_vel * std::sin(init_yaw(0));
  end_xy.col(1) << init_sig_vel * std::cos(end_yaw(0)),
                   init_sig_vel * std::sin(end_yaw(0));

  double temp_len_yaw = 0.0;
  double temp_len_pos = 0.0;
  double total_len = 0.0;
  const double piece_len_yaw = piece_len / yaw_piece_times;
  std::vector<Eigen::Vector2d> inner_xy_nodes;
  std::vector<double> inner_yaw_nodes;

  for (std::size_t k = 0; k + 1 < init_path.size(); ++k) {
    const Eigen::Vector3d delta = init_path[k + 1] - init_path[k];
    const double segment_len = delta.head(2).norm();
    if (segment_len < 1.0e-9) {
      continue;
    }
    temp_len_yaw += segment_len;
    temp_len_pos += segment_len;
    total_len += segment_len;
    while (temp_len_yaw > piece_len_yaw) {
      const double alpha = 1.0 - (temp_len_yaw - piece_len_yaw) / segment_len;
      inner_yaw_nodes.push_back(init_path[k].z() + alpha * delta.z());
      temp_len_yaw -= piece_len_yaw;
    }
    while (temp_len_pos > piece_len) {
      const double alpha = 1.0 - (temp_len_pos - piece_len) / segment_len;
      inner_xy_nodes.push_back((init_path[k] + alpha * delta).head(2));
      temp_len_pos -= piece_len;
    }
  }

  inner_xy.resize(2, static_cast<int>(inner_xy_nodes.size()));
  inner_yaw.resize(static_cast<int>(inner_yaw_nodes.size()));
  for (std::size_t i = 0; i < inner_xy_nodes.size(); ++i) {
    inner_xy.col(static_cast<int>(i)) = inner_xy_nodes[i];
  }
  for (std::size_t i = 0; i < inner_yaw_nodes.size(); ++i) {
    inner_yaw(static_cast<int>(i)) = inner_yaw_nodes[i];
  }
  total_time = total_len / mean_vel * init_time_times;
  return total_time > 1.0e-6;
}

}  // namespace

int main(int argc, char** argv) {
  ros::init(argc, argv, "uneven_plan_once");
  ros::NodeHandle nh("~");

  double start_x, start_y, start_yaw;
  double goal_x, goal_y, goal_yaw;
  int samples;
  nh.param("start_x", start_x, 0.0);
  nh.param("start_y", start_y, 0.0);
  nh.param("start_yaw", start_yaw, 0.0);
  nh.param("goal_x", goal_x, 1.0);
  nh.param("goal_y", goal_y, 0.0);
  nh.param("goal_yaw", goal_yaw, 0.0);
  nh.param("samples", samples, 200);
  samples = std::max(samples, 2);

  using SteadyClock = std::chrono::steady_clock;
  const auto map_started = SteadyClock::now();
  auto environment = std::make_shared<uneven_planner::UnevenMap>();
  environment->init(nh);
  const double map_setup_s =
      std::chrono::duration<double>(SteadyClock::now() - map_started).count();
  std::cerr << "MAP_SETUP_S " << map_setup_s << '\n';

  auto frontend = std::make_shared<uneven_planner::KinoAstar>();
  frontend->init(nh);
  frontend->setEnvironment(environment);

  uneven_planner::ALMTrajOpt optimizer;
  optimizer.init(nh);
  optimizer.setFrontend(frontend);
  optimizer.setEnvironment(environment);

  const Eigen::Vector3d start(start_x, start_y, start_yaw);
  const Eigen::Vector3d goal(goal_x, goal_y, goal_yaw);
  const auto planner_started = SteadyClock::now();
  std::vector<Eigen::Vector3d> initial_path = frontend->plan(start, goal);
  if (initial_path.empty()) {
    const double planner_compute_s = std::chrono::duration<double>(
        SteadyClock::now() - planner_started).count();
    std::cerr << "TIMING map_setup_s=" << map_setup_s
              << " planner_compute_s=" << planner_compute_s << "\n";
    std::cerr << "FAILURE no_frontend_path\n";
    return 2;
  }
  smooth_yaw(initial_path);

  double piece_len = 0.3;
  double mean_vel = 0.5;
  double init_time_times = 1.2;
  double yaw_piece_times = 2.0;
  double init_sig_vel = 0.05;
  nh.param("manager/piece_len", piece_len, piece_len);
  nh.param("manager/mean_vel", mean_vel, mean_vel);
  nh.param("manager/init_time_times", init_time_times, init_time_times);
  nh.param("manager/yaw_piece_times", yaw_piece_times, yaw_piece_times);
  nh.param("manager/init_sig_vel", init_sig_vel, init_sig_vel);

  Eigen::Matrix<double, 2, 3> init_xy, end_xy;
  Eigen::Vector3d init_yaw, end_yaw;
  Eigen::MatrixXd inner_xy;
  Eigen::VectorXd inner_yaw;
  double total_time = 0.0;
  if (!build_initial_conditions(
          initial_path, piece_len, yaw_piece_times, init_sig_vel, mean_vel,
          init_time_times, init_xy, end_xy, init_yaw, end_yaw, inner_xy,
          inner_yaw, total_time)) {
    const double planner_compute_s = std::chrono::duration<double>(
        SteadyClock::now() - planner_started).count();
    std::cerr << "TIMING map_setup_s=" << map_setup_s
              << " planner_compute_s=" << planner_compute_s << "\n";
    std::cerr << "FAILURE invalid_frontend_path\n";
    return 3;
  }

  const int opt_status = optimizer.optimizeSE2Traj(
      init_xy, end_xy, inner_xy, init_yaw, end_yaw, inner_yaw, total_time);
  const uneven_planner::SE2Trajectory trajectory = optimizer.getTraj();
  const double duration = trajectory.getTotalDuration();
  const double planner_compute_s = std::chrono::duration<double>(
      SteadyClock::now() - planner_started).count();
  std::cerr << "TIMING map_setup_s=" << map_setup_s
            << " planner_compute_s=" << planner_compute_s << "\n";
  if (opt_status < 0 || duration <= 1.0e-6) {
    std::cerr << "FAILURE optimizer_status=" << opt_status << " duration="
              << duration << "\n";
    return 4;
  }

  std::cerr << "INFO frontend_points=" << initial_path.size()
            << " duration=" << duration << " optimizer_status=" << opt_status
            << "\n";
  auto curvature = [&](double t) {
    const auto velocity = trajectory.getVel(t);
    const auto acceleration = trajectory.getAcc(t);
    return (velocity.x() * acceleration.y() - velocity.y() * acceleration.x()) /
           std::pow(std::max(velocity.squaredNorm(), 1.0e-12), 1.5);
  };
  std::cout << std::setprecision(12);
  for (int i = 0; i < samples; ++i) {
    const double t = duration * i / (samples - 1);
    const Eigen::Vector3d point = trajectory.getNormSE2Pos(t);
    std::cout << "PATH " << point.x() << ' ' << point.y() << ' ' << point.z()
              << '\n';
    std::cout << "CURVATURE " << curvature(t) << '\n';
  }
  for (int i = 0; i <= 1000; ++i) {
    std::cout << "CURVATURE_AUDIT " << curvature(duration * i / 1000) << '\n';
  }
  const auto v0 = trajectory.getVel(0);
  const auto goal_velocity = trajectory.getVel(duration);
  std::cout << "ENDPOINT_TANGENT " << std::atan2(v0.y(), v0.x()) << ' '
            << std::atan2(goal_velocity.y(), goal_velocity.x()) << '\n';
  return 0;
}
