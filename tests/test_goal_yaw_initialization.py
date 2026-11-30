"""Compile the actual planner initialization block, not a Python reimplementation."""
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest


PLANNER = Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager/src/only_planner.cpp')
TRACE = Path(__file__).resolve().parents[1]/'simulation/diagnostics/scout_endpoint_field_trace_20261020_v2'


class GoalYawInitializationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = PLANNER.read_text()
        begin = source.index('        // 精确终点必须参与')
        end = source.index('        // 初始化轨迹边界条件',begin)
        cls.temporary = tempfile.TemporaryDirectory(prefix='mpt-goal-yaw-')
        folder = Path(cls.temporary.name)
        program = folder/'test.cpp'
        program.write_text('''
#include <Eigen/Core>
#include <vector>
#include <cmath>
#include <iostream>
#include <iomanip>
int main() {
    int count;
    std::cin >> count;
    std::vector<Eigen::Vector3d> init_path(count);
    for (auto& point : init_path) std::cin >> point.x() >> point.y() >> point.z();
    Eigen::Vector3d end_state;
    std::cin >> end_state.x() >> end_state.y() >> end_state.z();
''' + source[begin:end] + '''
    std::cout << std::setprecision(17);
    for (const auto& point : init_path)
        std::cout << point.x() << " " << point.y() << " " << point.z() << "\\n";
}
''')
        cls.binary = folder/'test'
        subprocess.run(['g++','-std=c++14','-I/usr/include/eigen3',str(program),'-o',str(cls.binary)],
                       check=True,capture_output=True,text=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def initialize(self,path,goal):
        data = str(len(path))+'\n'+'\n'.join(' '.join(map(str,p)) for p in path+[goal])+'\n'
        result = subprocess.run([str(self.binary)],input=data,text=True,capture_output=True,check=True)
        points = [list(map(float,line.split())) for line in result.stdout.splitlines()]
        self.assertEqual(len(points),len(path)+1)
        for before,after in zip(path+[goal],points):
            self.assertEqual(before[:2],after[:2])
            self.assertAlmostEqual(math.remainder(after[2]-before[2],2*math.pi),0.,places=12)
        self.assertLess(max(abs(b[2]-a[2]) for a,b in zip(points,points[1:])),math.pi/2)
        return points

    def test_both_branch_cut_directions(self):
        self.initialize([[0.,0.,3.1]],[.05,0.,-3.1])
        self.initialize([[0.,0.,-3.1]],[.05,0.,3.1])

    def test_nonwrapping_case_unchanged(self):
        path,goal = [[0.,0.,.1],[1.,0.,.3]],[1.05,0.,.4]
        self.assertEqual(self.initialize(path,goal),path+[goal])

    def test_all_recorded_initializations(self):
        cases = []
        for name in ('sim_raw_crop_000','sim_raw_crop_001'):
            rows = [json.loads(line) for line in (TRACE/name/'optimizer_trace.jsonl').read_text().splitlines()]
            cases.extend(r for r in rows if r['kind']=='initial_path')
        self.assertEqual(len(cases),9)
        self.assertEqual(sum(abs(r['final_yaw_jump'])>math.pi for r in cases),3)
        for record in cases:
            with self.subTest(solve=record['solve'],goal=record['poses'][-1]):
                self.initialize(record['poses'][:-1],record['poses'][-1])


if __name__ == '__main__':
    unittest.main()
