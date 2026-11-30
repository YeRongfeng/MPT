"""UGV-side ROS1 terrain receiver and local GridMap publisher."""

import threading

import rospy
from grid_map_msgs.msg import GridMap
from std_msgs.msg import String
from std_srvs.srv import Trigger, TriggerResponse

from deployment.maps import terrain_from_grid_map, terrain_to_grid_map
from deployment.terrain_updates import TerrainMapAccumulator


class TerrainReceiverNode:
    def __init__(self):
        self.accumulator = TerrainMapAccumulator()
        self.lock = threading.Lock()
        self.published_revision = -1
        update_topic = rospy.get_param("~update_topic", "/uav/terrain_updates")
        map_topic = rospy.get_param("~map_topic", "/full_grid_map")
        if rospy.resolve_name(update_topic) == rospy.resolve_name(map_topic):
            raise ValueError("Update and merged-map topics must differ")
        rate = float(rospy.get_param("~publish_rate", 2.0))
        if rate <= 0:
            raise ValueError("publish_rate must be positive")
        self.publisher = rospy.Publisher(map_topic, GridMap, queue_size=1, latch=True)
        self.status = rospy.Publisher("~status", String, queue_size=1, latch=True)
        self.reset_service = rospy.Service("~reset", Trigger, self.reset)
        self.subscriber = rospy.Subscriber(update_topic, GridMap, self.update, queue_size=50,
                                          buff_size=16 * 1024 * 1024)
        self.timer = rospy.Timer(rospy.Duration(1.0 / rate), self.publish)
        self.status.publish("waiting for georeferenced terrain updates")

    def update(self, message):
        try:
            patch = terrain_from_grid_map(message)
            with self.lock:
                count = self.accumulator.merge(patch)
            self.status.publish(f"merged {count} cells; measurement stamp {patch.stamp:.6f}")
        except ValueError as error:
            self.status.publish("update rejected: " + str(error))
            rospy.logerr_throttle(5, "Terrain update rejected: %s", error)

    def publish(self, event):
        # Serialize publication and reset, so an in-flight snapshot cannot restore
        # the pre-reset latched map after reset has returned.
        with self.lock:
            if self.accumulator.terrain is None or self.accumulator.revision == self.published_revision:
                return
            self.publisher.publish(terrain_to_grid_map(self.accumulator.terrain))
            self.published_revision = self.accumulator.revision

    def reset(self, request):
        with self.lock:
            self.accumulator.reset()
            self.publisher.publish(GridMap())
            self.published_revision = self.accumulator.revision
        self.status.publish("map cleared; waiting for a full snapshot in the new map frame")
        return TriggerResponse(success=True, message="Map cleared; send the current complete map before continuing")


def main():
    rospy.init_node("terrain_receiver")
    TerrainReceiverNode()
    rospy.spin()


if __name__ == "__main__":
    main()
