"""Run the standalone actual-C++ frontend regression on a private ROS master."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time
import xmlrpc.client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    env = dict(os.environ, ROS_MASTER_URI='http://127.0.0.1:11592', ROS_IP='127.0.0.1')
    launch = Path(__file__).resolve().parent/'diagnostics/scout_generation_integration_20261019/frontend_probe.launch'
    server = xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
    job = subprocess.Popen(['roslaunch', '-p', '11592', str(launch)], env=env)
    try:
        deadline = time.monotonic()+20
        while True:
            try:
                if server.getParam('/frontend_probe_driver', '/kino_astar/max_nodes')[0] == 1:
                    break
            except OSError:
                pass
            if job.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('Private regression master did not become ready')
            time.sleep(.1)
        subprocess.run([str(args.binary), str(args.output)], env=env, check=True, timeout=60)
    finally:
        job.send_signal(signal.SIGINT)
        job.wait(timeout=20)


if __name__ == '__main__':
    main()
