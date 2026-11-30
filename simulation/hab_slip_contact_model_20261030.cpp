// Planar four-wheel Coulomb contact model with wheel spin and bounded motors.
// Reduction of the actual ODE pyramid configuration, not a Gazebo replacement.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
  double angle_deg, heading_deg, command_v, command_w, dt;
  int iterations;
  while (std::cin >> angle_deg >> heading_deg >> command_v >> command_w >> dt >> iterations) {
    const double pi=std::acos(-1.), mass=232.955, izz=8.627050868484691;
    const double inertia=0.1361, radius=0.16459, h=0.22624381082183254;
    const double half_x=0.249, half_y=0.29153, cx=0.000614281728230774;
    const double mu=1., torque=1000., plugin_separation=4., g=9.8;
    const double angle=angle_deg*pi/180., initial_yaw=heading_deg*pi/180.;
    const double total_normal=mass*g*std::cos(angle);
    const std::array<double,7> inverse_mass={1/mass,1/mass,1/izz,1/inertia,1/inertia,1/inertia,1/inertia};
    std::array<double,7> u{};
    double px=0.,py=0.,yaw=initial_yaw, copx=cx,copy=0.;
    double reference_x=0.,reference_y=0.;
    double settle_distance=0.,settle_speed=0.;
    double worst_kkt=0.,max_friction_excess=0.,max_motor_excess=0.;
    double max_support_excess=0.;
    const int settle_steps=std::lround(1.5/dt), total_steps=std::lround(5.5/dt);
    std::cout << std::setprecision(15) << "{\"samples\":[";
    bool first=true;
    for (int step=0;step<total_steps;++step) {
      double time=(step-settle_steps)*dt;
      const double velocity=time>=0. && time<3. ? command_v : 0.;
      const double omega=time>=0. && time<3. ? command_w : 0.;
      double c=std::cos(yaw),s=std::sin(yaw);
      std::array<std::array<double,7>,12> jac{};
      std::array<double,12> limit{},bias{},lambda{};
      const std::array<double,4> sx={1.,1.,-1.,-1.};
      const std::array<double,4> sy={1.,-1.,1.,-1.};
      // The normal-load transfer is a quasi-static closure; roll/pitch motion
      // and finite cylinder contact patches are intentionally not invented.
      max_support_excess=std::max(max_support_excess,std::max(std::abs(copx)-half_x,std::abs(copy)-half_y));
      copx=std::clamp(copx,-half_x,half_x);copy=std::clamp(copy,-half_y,half_y);
      for (int j=0;j<4;++j) {
        double x=sx[j]*half_x-cx, y=sy[j]*half_y;
        double lx=c*x-s*y,ly=s*x+c*y;
        double normal=total_normal*(1+sx[j]*copx/half_x)*(1+sy[j]*copy/half_y)/4;
        jac[2*j][0]=1.;jac[2*j][2]=-ly;jac[2*j][3+j]=-radius*c;
        jac[2*j+1][1]=1.;jac[2*j+1][2]=lx;jac[2*j+1][3+j]=-radius*s;
        limit[2*j]=limit[2*j+1]=mu*normal*dt;
        jac[8+j][3+j]=1.;limit[8+j]=torque*dt;
        bias[8+j]=-(velocity-sy[j]*omega*plugin_separation/2)/radius;
      }
      u[0]+=g*std::sin(angle)*dt;
      auto free=u;
      // Projected coordinate minimization of the convex impulse QP:
      // min 1/2 lambda^T J M^-1 J^T lambda+(J u_free-target)^T lambda.
      // Contact impulses are bounded by mu*N*dt; motor impulses by tau*dt.
      for (int it=0;it<iterations;++it) {
        for (int k=0;k<12;++k) {
          double slip=bias[k],diagonal=0.;
          for (int d=0;d<7;++d) {
            slip+=jac[k][d]*u[d];diagonal+=jac[k][d]*inverse_mass[d]*jac[k][d];
          }
          double updated=std::clamp(lambda[k]-slip/diagonal,-limit[k],limit[k]);
          double change=updated-lambda[k];lambda[k]=updated;
          for (int d=0;d<7;++d) u[d]+=inverse_mass[d]*jac[k][d]*change;
        }
      }
      double fx=0.,fy=0.;
      for (int j=0;j<4;++j) {fx+=lambda[2*j]/dt;fy+=lambda[2*j+1]/dt;}
      copx=cx-h*(c*fx+s*fy)/total_normal;
      copy=-h*(-s*fx+c*fy)/total_normal;
      double residual=0.;
      for (int k=0;k<12;++k) {
        double gradient=bias[k], diagonal=0.;
        for (int d=0;d<7;++d) {gradient+=jac[k][d]*u[d];diagonal+=jac[k][d]*inverse_mass[d]*jac[k][d];}
        double projected=std::clamp(lambda[k]-gradient/diagonal,-limit[k],limit[k]);
        residual=std::max(residual,std::abs(projected-lambda[k]));
        if (k<8) max_friction_excess=std::max(max_friction_excess,std::abs(lambda[k])-limit[k]);
        else max_motor_excess=std::max(max_motor_excess,std::abs(lambda[k])-limit[k]);
      }
      worst_kkt=std::max(worst_kkt,residual);
      px+=u[0]*dt;py+=u[1]*dt;yaw+=u[2]*dt;
      if (step+1==settle_steps) {
        reference_x=px;reference_y=py;
        settle_distance=std::hypot(px,py);settle_speed=std::hypot(u[0],u[1]);
      }
      if (step+1>=settle_steps && ((step+1-settle_steps)%std::lround(.05/dt)==0 || step+1==total_steps)) {
        if (!first) std::cout<<',';first=false;
        double dx=px-reference_x,dy=py-reference_y;
        std::cout<<"{\"t\":"<<(step+1-settle_steps)*dt<<",\"x\":"<<std::cos(initial_yaw)*dx+std::sin(initial_yaw)*dy
          <<",\"y\":"<<-std::sin(initial_yaw)*dx+std::cos(initial_yaw)*dy
          <<",\"yaw\":"<<yaw-initial_yaw<<",\"speed\":"<<std::hypot(u[0],u[1])<<",\"wheel_spin\":[";
        for (int j=0;j<4;++j) {if(j)std::cout<<',';std::cout<<u[3+j];}
        std::cout<<"],\"contact_slip_plane_xy\":[";
        for (int j=0;j<4;++j) {
          if(j)std::cout<<',';
          double slipx=0.,slipy=0.;
          for (int d=0;d<7;++d) {slipx+=jac[2*j][d]*u[d];slipy+=jac[2*j+1][d]*u[d];}
          std::cout<<'['<<slipx<<','<<slipy<<']';
        }
        std::cout<<"],\"projected_impulse_residual\":"<<residual<<'}';
      }
    }
    std::cout<<"],\"settle_drift_m\":"<<settle_distance<<",\"settle_speed_mps\":"<<settle_speed
      <<",\"worst_projected_impulse_residual\":"<<worst_kkt
      <<",\"friction_bound_violation\":"<<max_friction_excess
      <<",\"motor_bound_violation\":"<<max_motor_excess
      <<",\"max_support_excess_m\":"<<max_support_excess<<"}\n";
  }
}
