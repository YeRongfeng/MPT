#include <sys/prctl.h>

/* Gazebo can crash during ROS teardown. Keep Apport off the root partition. */
__attribute__((constructor))
static void disable_gazebo_core_dump(void)
{
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
}
