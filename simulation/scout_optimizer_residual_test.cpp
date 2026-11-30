// Regression: tiny SCALED residual must not pass a violated physical constraint.
#include <back_end/alm_traj_opt.h>
#include <cassert>

int main() {
    uneven_planner::ALMTrajOpt optimizer;
    optimizer.equal_num = 1;
    optimizer.non_equal_num = 6;
    optimizer.rho = 1.0;
    optimizer.use_scaling = true;
    optimizer.epsilon_con = .001;
    optimizer.hx = Eigen::VectorXd::Zero(1);
    optimizer.gx = Eigen::VectorXd::Zero(6);
    optimizer.mu = Eigen::VectorXd::Zero(6);
    optimizer.scale_cx = Eigen::VectorXd::Ones(7);
    optimizer.scale_cx(4) = .0001;
    optimizer.gx(3) = .0005;  // raw squared-curvature violation is 5, not .0005
    assert(!optimizer.judgeConvergence());
    optimizer.gx(3) = .00000005;
    assert(optimizer.judgeConvergence());
    optimizer.scale_cx(0) = .01;
    optimizer.hx(0) = .0001;  // raw nonholonomic residual .01
    assert(!optimizer.judgeConvergence());
    optimizer.hx(0) = 0;
    optimizer.use_scaling = false;
    optimizer.scale_cx.setOnes();
    optimizer.gx(3) = .005;  // cur_scale=10 -> .0005 raw
    assert(optimizer.judgeConvergence());
    return 0;
}
