// Diagnostic-only Gazebo model plugin. Samples contacts and wheel motion at
// WorldUpdateEnd, before any ROS transport can aggregate different time steps.
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/common/Events.hh>
#include <ignition/math/Vector3.hh>
#include <array>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

namespace gazebo {
class HabSlipNativeLogger : public ModelPlugin {
  physics::ModelPtr model;
  event::ConnectionPtr update;
  std::ofstream file;
  ignition::math::Vector3d normal;
  double started=0., last=0., last_sample=-1., energy=0., slip_path=0.;
  std::array<std::string,4> names={"front_left","front_right","rear_left","rear_right"};
  struct Point {ignition::math::Vector3d position,force,slip;double load,power;};
  static void Vec(std::ostream &s,const ignition::math::Vector3d &v) {
    s<<'['<<v.X()<<','<<v.Y()<<','<<v.Z()<<']';
  }
 public:
  void Load(physics::ModelPtr m,sdf::ElementPtr cfg) override {
    model=m;normal=cfg->Get<ignition::math::Vector3d>("normal_world");normal.Normalize();
    file.open(cfg->Get<std::string>("output_file"));file<<std::setprecision(15);
    if(!file)gzthrow("Cannot open HAB contact diagnostic file");
    started=last=model->GetWorld()->SimTime().Double();
    model->GetWorld()->Physics()->GetContactManager()->SetNeverDropContacts(true);
    update=event::Events::ConnectWorldUpdateEnd(std::bind(&HabSlipNativeLogger::Sample,this));
  }
  void Sample() {
    double time=model->GetWorld()->SimTime().Double();
    if(!file.is_open())return;
    if(time-started>12. || model->WorldPose().Pos().Z()<10.) {file.close();return;}
    auto manager=model->GetWorld()->Physics()->GetContactManager();
    std::array<std::vector<Point>,4> points;
    double power=0.,weighted=0.,load_sum=0.;
    for(unsigned int k=0;k<manager->GetContactCount();++k) {
      auto contact=manager->GetContact(k);
      for(int j=0;j<4;++j) {
        auto wheel=model->GetLink(names[j]+"_wheel_link");
        bool one=contact->collision1->GetLink()==wheel;
        bool two=contact->collision2->GetLink()==wheel;
        if(!one&&!two)continue;
        auto rotation=wheel->WorldPose().Rot();
        for(int c=0;c<contact->count;++c) {
          // Gazebo ODE converts each contact body wrench to that body's link
          // frame. Convert the selected wheel wrench back to world explicitly.
          auto force=rotation.RotateVector(one?contact->wrench[c].body1Force:contact->wrench[c].body2Force);
          auto lever=contact->positions[c]-wheel->WorldPose().Pos();
          auto velocity=wheel->WorldLinearVel()+wheel->WorldAngularVel().Cross(lever);
          auto slip=velocity-normal*velocity.Dot(normal);
          double n=force.Dot(normal);auto tangent=force-normal*n;
          double dissipation=-tangent.Dot(slip);
          points[j].push_back({contact->positions[c],force,slip,n,dissipation});
          power+=dissipation;load_sum+=std::max(0.,n);weighted+=std::max(0.,n)*slip.Length();
        }
      }
    }
    double dt=time-last;last=time;
    energy+=power*dt;if(load_sum>1e-9)slip_path+=weighted/load_sum*dt;
    if(time-last_sample<.019999)return;last_sample=time;
    auto base=model->GetLink("base_link");auto base_pose=base->WorldPose();
    file<<"{\"sim_time\":"<<time<<",\"base_position\":";Vec(file,base_pose.Pos());
    file<<",\"base_forward\":";Vec(file,base_pose.Rot().RotateVector(ignition::math::Vector3d::UnitX));
    file<<",\"base_up\":";Vec(file,base_pose.Rot().RotateVector(ignition::math::Vector3d::UnitZ));
    file<<",\"base_linear\":";Vec(file,base->WorldLinearVel());
    file<<",\"cumulative_slip_energy_j\":"<<energy<<",\"cumulative_weighted_slip_m\":"<<slip_path<<",\"wheels\":{";
    for(int j=0;j<4;++j) {
      if(j)file<<',';auto wheel=model->GetLink(names[j]+"_wheel_link");
      file<<'"'<<names[j]<<"\":{\"wheel_linear_world_mps\":";Vec(file,wheel->WorldLinearVel());
      file<<",\"wheel_angular_world_rps\":";Vec(file,wheel->WorldAngularVel());
      file<<",\"contacts\":[";
      for(size_t c=0;c<points[j].size();++c) {
        if(c)file<<',';auto &p=points[j][c];
        file<<"{\"position_world\":";Vec(file,p.position);
        file<<",\"force_on_wheel_world\":";Vec(file,p.force);
        file<<",\"slip_world_mps\":";Vec(file,p.slip);
        file<<",\"normal_load_n\":"<<p.load<<",\"slip_power_w\":"<<p.power<<'}';
      }
      file<<"]}";
    }
    file<<"}}\n";file.flush();
  }
};
GZ_REGISTER_MODEL_PLUGIN(HabSlipNativeLogger)
}
