"""Derive physical dimensions and a robust effective rectangle; no fitted labels.

The dynamic profiles are design conditions, not claims that TEB's soft limits
are enforced. All contacts lie in one rigid plane; roll/pitch transients and
skid-steer kinematic loss are outside this contact-wrench feasibility model.
"""
import json
import math
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from geometry.scout import SCOUT_GEOMETRY

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'simulation/diagnostics/hab_theory_20261029'
URDF=OUT/'robot.urdf'


def model_properties():
    robot=ET.parse(URDF).getroot()
    transforms={'base_link':np.eye(4)}
    for _ in robot.findall('joint'):
        for joint in robot.findall('joint'):
            parent=joint.find('parent').get('link');child=joint.find('child').get('link')
            if parent not in transforms or child in transforms:
                continue
            origin=joint.find('origin');attr={} if origin is None else origin.attrib
            local=np.eye(4)
            local[:3,3]=np.fromstring(attr.get('xyz','0 0 0'),sep=' ')
            local[:3,:3]=Rotation.from_euler('xyz',np.fromstring(attr.get('rpy','0 0 0'),sep=' ')).as_matrix()
            transforms[child]=transforms[parent]@local
    pieces=[]
    for link in robot.findall('link'):
        inertial=link.find('inertial')
        if inertial is None:
            continue
        mass=float(inertial.find('mass').get('value'))
        origin=inertial.find('origin');attr={} if origin is None else origin.attrib
        xyz=np.fromstring(attr.get('xyz','0 0 0'),sep=' ')
        rotation=transforms[link.get('name')][:3,:3]@Rotation.from_euler('xyz',np.fromstring(attr.get('rpy','0 0 0'),sep=' ')).as_matrix()
        i=inertial.find('inertia')
        tensor=np.array([[float(i.get('ixx')),float(i.get('ixy')),float(i.get('ixz'))],
                         [float(i.get('ixy')),float(i.get('iyy')),float(i.get('iyz'))],
                         [float(i.get('ixz')),float(i.get('iyz')),float(i.get('izz'))]])
        pieces.append((mass,(transforms[link.get('name')]@np.r_[xyz,1])[:3],rotation@tensor@rotation.T))
    mass=sum(m for m,_,_ in pieces)
    com=sum(m*p for m,p,_ in pieces)/mass
    tensor=np.zeros((3,3))
    for m,p,i in pieces:
        d=p-com
        tensor+=i+m*(d@d*np.eye(3)-np.outer(d,d))
    centers=np.array([transforms[f'{where}_wheel_link'][:3,3] for where in ['front_left','front_right','rear_left','rear_right']])
    radius=float(robot.find("link[@name='front_left_wheel_link']/collision/geometry/cylinder").get('radius'))
    height=float(com[2]-centers[:,2].mean()+radius)
    a=float(abs(centers[:,0]).max());b=float(abs(centers[:,1]).max())
    assert np.allclose([height,a,b],[SCOUT_GEOMETRY.com_height_flat_ground_m,.249,.29153],atol=1e-10,rtol=0)
    spin_inertias=[float(robot.find(f"link[@name='{where}_wheel_link']/inertial/inertia").get('iyy'))
                   for where in ['front_left','front_right','rear_left','rear_right']]
    return dict(mass_kg=mass,com_base_xyz_m=com.tolist(),inertia_com_kg_m2=tensor.tolist(),
                h_m=height,a_physical_m=a,b_physical_m=b,wheel_radius_m=radius,
                summed_wheel_spin_inertia_kg_m2=sum(spin_inertias))


def friction_properties():
    schema=ET.parse('/usr/share/sdformat9/1.7/surface.sdf').getroot()
    defaults={name:float(next(e for e in schema.iter('element') if e.get('name')==name).get('default'))
              for name in ['mu','mu2']}
    robot=ET.parse(OUT/'robot.sdf').getroot();world=ET.parse(OUT/'world.sdf').getroot()
    coefficients={}
    for link in robot.findall('.//link'):
        if 'wheel_link' not in link.get('name',''):
            continue
        collision=link.find('collision')
        coefficients[link.get('name')]={name:float(collision.findtext(f'surface/friction/ode/{name}',str(defaults[name])))
                                      for name in defaults}
    collision=world.find("world/model[@name='map_my']/link/collision")
    ground={name:float(collision.findtext(f'surface/friction/ode/{name}',str(defaults[name]))) for name in defaults}
    effective=min([v for pair in coefficients.values() for v in pair.values()]+list(ground.values()))
    gravity=abs(float(world.findtext('world/gravity').split()[2]))
    return dict(wheel_collision_coefficients=coefficients,ground_collision_coefficients=ground,
        effective_inscribed_circle_mu=effective,gravity_mps2=gravity,
        friction_model='default ODE pyramid; circular cone is its conservative orientation-independent subset',
        ignored_tags='wheel mu10 on joint reference; map huge mu on link-level surface outside collision')


def solve_rectangle(model,friction,ax,lat_coefficient,lift_xy_curvature,moments=None):
    h=model['h_m'];d=abs(model['com_base_xyz_m'][0]);mass=model['mass_kg']
    a0=model['a_physical_m'];b0=model['b_physical_m']
    g=friction['gravity_mps2'];mu=friction['effective_inscribed_circle_mu']
    tx,ty,tz=(0.,0.,0.) if moments is None else moments
    normal_min=mass*g/math.sqrt(1+mu**2)
    radial_bound=np.linalg.norm(model['com_base_xyz_m'][:2])+h*mu+math.hypot(tx,ty)/normal_min
    contact_radius=math.hypot(a0,b0)
    reserve=(tz+mu*math.hypot(tx,ty))/(normal_min*(contact_radius-radial_bound))
    available_mu=mu-reserve
    assert available_mu>0 and radial_bound<contact_radius

    def constraints(x):
        a,b=x;u=(a+d)/h;v=b/h;s=math.sqrt(1+u*u+v*v)
        ay=lat_coefficient*(s if lift_xy_curvature else 1.)
        rx=u+ax/g*s;ry=v+ay/g*s
        px=a+(h*ax+ty/mass)/g*s
        py=b+(h*ay+tx/mass)/g*s
        return np.array([available_mu-math.hypot(rx,ry),a0-px,b0-py])

    solution=minimize(lambda x:-np.log(x).sum(),[.13,.13],jac=lambda x:-1/x,
        method='SLSQP',bounds=[(1e-8,a0),(1e-8,b0)],constraints=[dict(type='ineq',fun=constraints)],
        options=dict(ftol=1e-10,maxiter=500))
    assert solution.success and constraints(solution.x).min()>-1e-9,solution.message
    a,b=solution.x
    # KKT stationarity checks the active friction boundary. Because all three
    # feasible functions are convex sublevel constraints and -log(ab) is
    # strictly convex, a valid KKT point is the unique global solution here.
    eps=1e-7
    gradient=np.array([(constraints(solution.x+eps*np.eye(2)[i])[0]-constraints(solution.x-eps*np.eye(2)[i])[0])/(2*eps) for i in range(2)])
    objective_gradient=-1/solution.x
    multiplier=float(objective_gradient@gradient/(gradient@gradient))
    residual=float(np.linalg.norm(objective_gradient-multiplier*gradient))
    assert multiplier>0 and residual<1e-3 and constraints(solution.x)[1:].min()>0
    return dict(h_m=h,a_effective_m=float(a),b_effective_m=float(b),
        equivalent_h15=dict(h=15.,a=15*a/h,b=15*b/h),effective_area_m2=4*a*b,
        friction_reserve_for_yaw_moment=reserve,available_translation_mu=available_mu,
        torque_bounds_nm=dict(x=tx,y=ty,z=tz),normal_force_lower_bound_n=normal_min,
        max_com_projection_radius_bound_m=radial_bound,
        constraints_slack=constraints(solution.x).tolist(),kkt_stationarity_residual=residual,
        all_heading_geometric_slope_deg=math.degrees(math.atan(min(a-d,b)/h)),
        largest_corner_slope_deg=math.degrees(math.atan(math.hypot(a+d,b)/h)),
        assumptions=dict(max_longitudinal_accel_mps2=ax,lateral_accel_coefficient_mps2=lat_coefficient,
                         xy_curvature_lift=lift_xy_curvature,normal_acceleration_mps2=0.))


def verify_contact_forces(model,friction,solution):
    """Detect force/moment sign or reserve errors by constructing contact forces."""
    h=model['h_m'];a0=model['a_physical_m'];b0=model['b_physical_m'];mass=model['mass_kg']
    cx,cy=model['com_base_xyz_m'][:2];g=friction['gravity_mps2'];mu=friction['effective_inscribed_circle_mu']
    profile=solution['assumptions'];tx,ty,tz=[solution['torque_bounds_nm'][k] for k in ['x','y','z']]
    contacts=np.array([[sx*a0,sy*b0,0.] for sx,sy in product([-1,1],repeat=2)])
    maximum_ratio=0.;maximum_error=0.;minimum_normal=math.inf;count=0
    for sx,sy,sa,sb,smx,smy,smz in product([-1,1],repeat=7):
        pg=np.array([sx*solution['a_effective_m'],sy*solution['b_effective_m']])
        q=(pg-np.array([cx,cy]))/h;s=math.sqrt(1+q@q);nz=1/s
        ay=profile['lateral_accel_coefficient_mps2']*(s if profile['xy_curvature_lift'] else 1.)
        acceleration=np.array([sa*profile['max_longitudinal_accel_mps2'],sb*ay])
        force=np.r_[mass*(acceleration-g*nz*q),mass*g*nz]
        moment=np.array([smx*tx,smy*ty,smz*tz])
        p=np.array([cx-(h*force[0]+moment[1])/force[2],cy+(moment[0]-h*force[1])/force[2]])
        normals=force[2]*(1+contacts[:,0]*p[0]/a0**2)*(1+contacts[:,1]*p[1]/b0**2)/4
        forces=np.c_[normals[:,None]*force[:2]/force[2],normals]
        base_moment=np.cross(contacts-np.array([cx,cy,h]),forces).sum(0)
        delta=contacts[:,:2]-p
        inertia=float((normals*(delta*delta).sum(1)).sum())
        k=(moment[2]-base_moment[2])/inertia
        forces[:,:2]+=k*normals[:,None]*np.c_[-delta[:,1],delta[:,0]]
        error=max(np.linalg.norm(forces.sum(0)-force),np.linalg.norm(np.cross(contacts-np.array([cx,cy,h]),forces).sum(0)-moment))
        ratio=float((np.linalg.norm(forces[:,:2],axis=1)/normals).max())
        maximum_ratio=max(maximum_ratio,ratio);maximum_error=max(maximum_error,float(error));minimum_normal=min(minimum_normal,float(normals.min()));count+=1
    assert minimum_normal>0 and maximum_ratio<=mu+1e-8 and maximum_error<1e-8
    return dict(corner_wrench_cases=count,max_contact_friction_ratio=maximum_ratio,
                min_normal_force_n=minimum_normal,max_force_or_moment_residual=maximum_error)


def main():
    model=model_properties();friction=friction_properties()
    config=yaml.safe_load((ROOT/'simulation/ros_ws/runtime/upstream_teb20_20261029/native_config/teb_local_planner_params.yaml').read_text())['TebLocalPlannerROS']
    from map_config import SAFETY_COST_CONFIG
    speed=float(config['max_vel_x']);ax=float(config['acc_lim_x']);alpha=float(config['acc_lim_theta'])
    curvature=float(SAFETY_COST_CONFIG.curvature_limit)
    mu=friction['effective_inscribed_circle_mu'];h=model['h_m'];d=abs(model['com_base_xyz_m'][0])
    tensor=np.array(model['inertia_com_kg_m2'])
    omega=speed*curvature*math.sqrt(1+mu**2)
    spin=model['summed_wheel_spin_inertia_kg_m2']
    # The COM and wheelbase origin have a small horizontal offset. Convert
    # its longitudinal acceleration bound before bounding wheel spin change.
    spin_ax=ax+omega**2*abs(model['com_base_xyz_m'][0])+alpha*abs(model['com_base_xyz_m'][1])
    tx=abs(tensor[0,2])*alpha+abs(tensor[1,2])*omega**2+spin*speed/model['wheel_radius_m']*omega
    ty=abs(tensor[1,2])*alpha+abs(tensor[0,2])*omega**2+spin*spin_ax/model['wheel_radius_m']
    tz=float(tensor[2,2])*alpha
    static=solve_rectangle(model,friction,0.,0.,False)
    radius=h*mu;A=(d+math.sqrt(d*d+8*radius*radius))/4
    assert np.allclose([static['a_effective_m'],static['b_effective_m']],
        [A-d,math.sqrt(radius*radius-A*A)],atol=1e-7,rtol=0)
    translation=solve_rectangle(model,friction,ax,speed*speed*curvature,False)
    lifted=solve_rectangle(model,friction,ax,speed*speed*curvature,True)
    wrench=solve_rectangle(model,friction,ax,speed*speed*curvature,True,(tx,ty,tz))
    verification=verify_contact_forces(model,friction,wrench)
    rounded=dict(wrench)
    rounded['a_effective_m']=math.floor(wrench['a_effective_m']*1000)/1000
    rounded['b_effective_m']=math.floor(wrench['b_effective_m']*1000)/1000
    rounded_verification=verify_contact_forces(model,friction,rounded)
    result=dict(evidence_label='theoretical_rigid_planar_contact_model_not_empirical_calibration',
        physical_model=model,friction_model=friction,
        operating_design_conditions=dict(max_tangent_speed_mps=speed,max_longitudinal_accel_mps2=ax,
            max_xy_curvature_m_inv=curvature,max_surface_yaw_accel_rps2=alpha,
            derived_surface_yaw_rate_bound_rps=omega,
            derived_wheelbase_longitudinal_accel_bound_mps2=spin_ax,
            note='Speed/acceleration values are configured design targets; TEB penalties do not enforce hard physical bounds.'),
        static_tipping_angles_deg=dict(front=math.degrees(math.atan((model['a_physical_m']-d)/h)),
            rear=math.degrees(math.atan((model['a_physical_m']+d)/h)),
            lateral=math.degrees(math.atan(model['b_physical_m']/h))),
        static_orientation_independent_adhesion_limit_deg=math.degrees(math.atan(mu)),
        static_max_area_effective_rectangle=static,
        tangent_curvature_translation_profile=translation,
        xy_curvature_lifted_translation_profile=lifted,
        xy_curvature_lifted_wrench_profile=wrench,contact_force_verification=verification,
        rounded_effective_working_point=dict(h_m=h,a_effective_m=rounded['a_effective_m'],b_effective_m=rounded['b_effective_m'],
            equivalent_h15=dict(h=15.,a=15*rounded['a_effective_m']/h,b=15*rounded['b_effective_m']/h),
            rounding='effective half-spans rounded downward to millimetres; actual dimensions unchanged'),
        rounded_contact_force_verification=rounded_verification,
        production_parameters_changed=False,new_simulation_or_training=False,
        limits=['Four coplanar point contacts and rigid body; no wheel lift, bump impact or normal acceleration.',
                'Wrench feasibility is necessary for rolling execution; it does not solve skid-steer slip kinematics or guarantee tracking.',
                'Yaw acceleration is an explicit operating design bound, not inferred as a physical hard limit from TEB.',
                'Axis definitions and physical margin must be used; the old min_edge/max_edge formula is not interchangeable.'])
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
