"""Production heading contract, including the actual generator and CAP source."""
import ast
import ctypes
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from path_meanflow.physics.stability_map import compute_map_yaw_bins,compute_world_map_yaw_bins
from path_meanflow.config import SAFETY_COST_CONFIG,STABILITY_MAP_FILENAME

GENERATOR=Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager/scripts/terrain_dataset_generator.py')
CAP=Path('/home/sdu/yrf/src/teb_local_planner-noetic-devel')
YAW=-np.pi+np.arange(720)*2*np.pi/720

def normal(slope,azimuth):
    p,a=np.deg2rad([slope,azimuth])
    return np.array([np.sin(p)*np.cos(a),np.sin(p)*np.sin(a),np.cos(p)])

def expected(n,yaw,h,a,b):
    """Independent vertical gravity ray, legacy forward=b / lateral=a."""
    n=np.asarray(n);n=n*(-1 if n[2]<0 else 1);n=n/np.linalg.norm(n)
    f=np.stack([np.cos(yaw),np.sin(yaw),-(n[0]*np.cos(yaw)+n[1]*np.sin(yaw))/n[2]],-1)
    f/=np.linalg.norm(f,axis=-1,keepdims=True)
    left=np.cross(n,f)
    com=h*n;foot=com-(com@n)/n[2]*np.array([0,0,1])
    return (np.abs(f@foot)<b)&(np.abs(left@foot)<a)

def cpp_function(text,signature):
    start=text.index(signature);i=text.index('{',start);depth=1;j=i+1
    while depth:
        depth+=(text[j]=='{')-(text[j]=='}');j+=1
    return text[start:j]

class HeadingContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        node=next(n for n in ast.parse(GENERATOR.read_text()).body
                  if isinstance(n,ast.FunctionDef) and n.name=='compute_map_yaw_bins')
        ns=dict(torch=torch,np=np)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(GENERATOR),'exec'),ns)
        cls.generator=staticmethod(ns['compute_map_yaw_bins'])

    def test_raw_saved_and_generator_share_physical_yaw(self):
        hab=[SAFETY_COST_CONFIG.stability_h_meters,SAFETY_COST_CONFIG.stability_a_meters,SAFETY_COST_CONFIG.stability_b_meters]
        for slope in [0,15,35,45]:
            for azimuth in [-179.87,-.13,44.87,179.87]:
                with self.subTest(slope=slope,azimuth=azimuth):
                    n=normal(slope,azimuth)
                    world=compute_world_map_yaw_bins(*[np.array([[v]]) for v in n],yaw_bins=720)[0,0].numpy().astype(bool)
                    saved=compute_map_yaw_bins(*[np.array([[v]]) for v in n*[-1,-1,1]],yaw_bins=720)[0,0].numpy().astype(bool)
                    generated=self.generator(*[np.array([[v]]) for v in n],yaw_bins=720)[0,0].numpy().astype(bool)
                    self.assertTrue(np.array_equal(world,expected(n,YAW,*hab)))
                    self.assertTrue(np.array_equal(world,saved))
                    self.assertTrue(np.array_equal(world,generated))

    def test_full_normal_reversal_and_joint_rotation(self):
        for angle in [-179.87,-.13,44.87,179.87]:
            n=normal(35,angle);rotated=normal(35,angle+45)
            f=lambda v:compute_world_map_yaw_bins(*[np.array([[x]]) for x in v],yaw_bins=720)[0,0].numpy()
            a=f(n)
            self.assertTrue(np.array_equal(a,f(-n)))
            self.assertTrue(np.array_equal(a,np.roll(f(rotated),-90)))
            self.assertTrue(np.array_equal(a,np.roll(a,360)))

    def test_new_cache_generation_does_not_overwrite_legacy_cache(self):
        import pickle
        from apps.data_tools.generate_stability_maps import parse_args,process_one_env
        from path_meanflow.physics.stability_map import STABILITY_MAP_SEMANTIC_VERSION
        from unittest.mock import patch
        self.assertEqual(STABILITY_MAP_FILENAME,'stability_map_yaw_v5.npz')
        with patch('sys.argv',['generate_stability_maps.py']):
            self.assertEqual(parse_args().output_name,STABILITY_MAP_FILENAME)
        with tempfile.TemporaryDirectory() as directory:
            env=Path(directory);tensor=np.zeros((100,100,4),np.float32);tensor[...,3]=1
            (env/'map.p').write_bytes(pickle.dumps(dict(tensor=tensor,bounds=(-10,10,-10,10),resolution=.2)))
            legacy=env/'stability_map.npz';legacy.write_bytes(b'preserved historical cache')
            status,dest=process_one_env(env,STABILITY_MAP_FILENAME,36,1.4)
            self.assertEqual(status,'ok');self.assertNotEqual(dest,legacy)
            self.assertEqual(legacy.read_bytes(),b'preserved historical cache')
            with np.load(dest) as z:self.assertEqual(str(z['semantic_version'].item()),STABILITY_MAP_SEMANTIC_VERSION)

    def test_offline_loader_uses_only_the_declared_heading_cache(self):
        import pickle
        from baselines.common import load_environment
        from path_meanflow.physics.stability_map import STABILITY_MAP_SEMANTIC_VERSION
        with tempfile.TemporaryDirectory() as directory:
            env=Path(directory);tensor=np.zeros((100,100,4),np.float32);tensor[...,3]=1
            (env/'map.p').write_bytes(pickle.dumps(dict(tensor=tensor)))
            np.savez(env/'stability_map.npz',cost_map=np.zeros((100,100,36)))
            self.assertIsNone(load_environment(env)['cost_map'])
            np.savez(env/STABILITY_MAP_FILENAME,cost_map=np.ones((100,100,36)),semantic_version='v4')
            with self.assertRaisesRegex(ValueError,'v5 heading'):
                load_environment(env)
            np.savez(env/STABILITY_MAP_FILENAME,cost_map=np.ones((100,100,36)),semantic_version=STABILITY_MAP_SEMANTIC_VERSION)
            self.assertTrue(np.all(load_environment(env)['cost_map']==1))


class CapHeadingContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=tempfile.TemporaryDirectory(prefix='cap-heading-production-')
        p=Path(cls.directory.name)
        method=cpp_function((CAP/'include/teb_local_planner/g2o_types/edge_angle.h').read_text(),'float calculate(')
        method=method.replace('error=penaltyBoundToInterval(theta,','probe_violation=error=penaltyBoundToInterval(theta,')
        method=method.replace('error_ += theta*theta;','{probe_violation=0;error_ += theta*theta;}')
        method=method.replace('error_+=3.14*3.14*3.14*weight*2;','probe_violation=1;error_+=3.14*3.14*3.14*weight*2;')
        penalty=cpp_function((CAP/'include/teb_local_planner/g2o_types/penalties.h').read_text(),
            'inline double penaltyBoundToInterval(const double& var,const double& a, const double& b, const double& epsilon)')
        norm=cpp_function(Path('/usr/local/include/g2o/stuff/misc.h').read_text(),'inline double normalize_theta(double theta)')
        code=r'''
#include <cmath>
using namespace std;
#define Pi 3.141592653589793
#define weight 1.0
#define ROS_WARN(...) ((void)0)
namespace g2o{NORMALIZE}
PENALTY
namespace grid_map{struct Position{float a,b;Position(float x,float y):a(x),b(y){}float operator()(int i)const{return i?b:a;}};}
struct V{float x()const{return 2;}float y()const{return 2;}float operator()(int)const{return 0;}};
struct G{V getLength()const{return V();}V getPosition()const{return V();}}subgrid_map;
struct M{float v;float operator()(int,int)const{return v;}}normalXData,normalYData,normalZData;
struct C{struct{double robot_min_edge=9,robot_max_edge=12;}robot;struct{double penalty_epsilon=0;}optim;}cfg;
double probe_violation=0;struct Probe{C*cfg_=&cfg;METHOD};
extern "C" double eval(float nx,float ny,float nz,float yaw,double*violation){
normalXData.v=nx;normalYData.v=ny;normalZData.v=nz;probe_violation=0;Probe p;double e=p.calculate(0,0,yaw);*violation=probe_violation;return e;}
'''.replace('NORMALIZE',norm).replace('PENALTY',penalty).replace('METHOD',method)
        (p/'probe.cpp').write_text(code)
        subprocess.run(['g++','-shared','-O2','-fPIC',str(p/'probe.cpp'),'-o',str(p/'probe.so')],check=True)
        cls.lib=ctypes.CDLL(str(p/'probe.so'));cls.lib.eval.argtypes=[ctypes.c_float]*4+[ctypes.POINTER(ctypes.c_double)];cls.lib.eval.restype=ctypes.c_double

    @classmethod
    def tearDownClass(cls):cls.directory.cleanup()

    def values(self,n,yaws):
        e=[];v=[]
        for y in yaws:
            x=ctypes.c_double();e.append(self.lib.eval(*n,y,ctypes.byref(x)));v.append(x.value)
        return np.array(e),np.array(v)

    def test_real_cap_source_rotation_normal_and_physical_interval(self):
        for azimuth in [-179.87,-.13,44.87,179.87]:
            n=normal(20,azimuth);_,v=self.values(n,YAW)
            self.assertTrue(np.array_equal(v<1e-6,expected(n,YAW,35,9,12)))
            _,negative=self.values(-n,YAW);_,rotated=self.values(normal(20,azimuth+45),YAW+np.pi/4)
            self.assertTrue(np.array_equal(v<1e-6,negative<1e-6))
            self.assertTrue(np.array_equal(v<1e-6,rotated<1e-6))

    def test_cap_continuity_across_pi(self):
        e,_=self.values(normal(20,135.13),[np.pi-1e-5,-np.pi+1e-5])
        self.assertLess(abs(e[0]-e[1]),1e-3)
