#include <string>
#include <vector>

#include <costmap_2d/costmap_2d_ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <nav_core/base_global_planner.h>
#include <nav_msgs/GetPlan.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>

namespace mpt_path_planner {

class PathMeanFlowGlobalPlanner : public nav_core::BaseGlobalPlanner {
 public:
  void initialize(std::string name, costmap_2d::Costmap2DROS* costmap) override {
    if (initialized_) return;
    ros::NodeHandle node("~/" + name);
    std::string service;
    node.param<std::string>("service", service, "/path_meanflow/make_plan");
    frame_ = costmap->getGlobalFrameID();
    client_ = node.serviceClient<nav_msgs::GetPlan>(service);
    initialized_ = true;
  }

  bool makePlan(const geometry_msgs::PoseStamped& start,
                const geometry_msgs::PoseStamped& goal,
                std::vector<geometry_msgs::PoseStamped>& plan) override {
    plan.clear();
    if (!initialized_ || start.header.frame_id != frame_ ||
        goal.header.frame_id != frame_) return false;
    nav_msgs::GetPlan request;
    request.request.start = start;
    request.request.goal = goal;
    if (!client_.call(request)) {
      ROS_WARN("Path MeanFlow inference service failed");
      return false;
    }
    const auto& path = request.response.plan;
    if (path.header.frame_id != frame_ || path.poses.size() < 2) return false;
    plan = path.poses;
    return true;
  }

 private:
  bool initialized_ = false;
  std::string frame_;
  ros::ServiceClient client_;
};

}  // namespace mpt_path_planner

PLUGINLIB_EXPORT_CLASS(mpt_path_planner::PathMeanFlowGlobalPlanner,
                       nav_core::BaseGlobalPlanner)
