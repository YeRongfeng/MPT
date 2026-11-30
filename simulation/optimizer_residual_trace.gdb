set pagination off
set confirm off
set breakpoint pending on
set print thread-events off
handle SIGINT nostop noprint pass
python
import gdb, json, math, os, struct
trace_file = os.path.join(os.path.dirname(os.environ['ROS_LOG_DIR']), 'optimizer_trace.jsonl')
solve_id = 0
outer_id = 0
last_inner = {}
optimizer_pointer = None

def emit(record):
    record.update(solve=solve_id)
    with open(trace_file, 'a') as stream:
        stream.write(json.dumps(record, allow_nan=False)+'\n')
    gdb.write('MPT_OPTIMIZER_TRACE '+json.dumps({k:v for k,v in record.items()
              if k not in ('constraints', 'nonholonomic', 'poses')})+'\n')

def frame_named(text):
    frame = gdb.newest_frame()
    while frame is not None:
        if text in (frame.name() or ''):
            return frame
        frame = frame.older()
    return None

def vector(value, count):
    pointer = value['m_storage']['m_data']
    return struct.unpack('<'+str(count)+'d', gdb.selected_inferior().read_memory(
        int(pointer), 8*count).tobytes())

def optional(frame, name, cast=float):
    try:
        return cast(frame.read_var(name))
    except Exception:
        return None

def sample_pose(obj, index):
    pieces = int(obj['piece_xy'])
    yaw_pieces = int(obj['piece_yaw'])
    K = int(obj['int_K'])
    piece, knot = divmod(index, K+1)
    trajectory = obj['minco_se2']
    times = vector(trajectory['pos_minco']['T1'], pieces)
    coefficients = vector(trajectory['pos_minco']['c'], 12*pieces)
    local = times[piece]*knot/K
    time = sum(times[:piece])+local
    xy = [sum(coefficients[column*6*pieces+6*piece+k]*local**k
              for k in range(6)) for column in range(2)]
    yaw_times = vector(trajectory['yaw_minco']['T1'], yaw_pieces)
    yaw_coefficients = vector(trajectory['yaw_minco']['c'], 6*yaw_pieces)
    yaw_piece, yaw_local = 0, time
    while yaw_piece+1 < yaw_pieces and yaw_local > yaw_times[yaw_piece]:
        yaw_local -= yaw_times[yaw_piece]
        yaw_piece += 1
    yaw = sum(yaw_coefficients[6*yaw_piece+k]*yaw_local**k for k in range(6))
    return {'xy':xy, 'yaw':yaw, 'time':time, 'sample':index}

class SolveStart(gdb.Breakpoint):
    def stop(self):
        global solve_id, outer_id, last_inner, optimizer_pointer
        try:
            frame = frame_named('ALMTrajOpt::optimizeSE2Traj')
            pointer = frame.read_var('this')
            if pointer.is_optimized_out:
                return False
            optimizer_pointer = gdb.Value(int(pointer)).cast(pointer.type)
            solve_id += 1
            outer_id = 0
            last_inner = {}
            obj = optimizer_pointer.dereference()
            emit({'kind':'solve_start', 'rho_initial':float(obj['rho']),
                  'outer_limit':float(obj['max_iter']), 'g_epsilon':float(obj['g_epsilon']),
                  'delta':float(obj['delta']), 'past':int(obj['past'])})
            caller = frame.older()
            path = caller.read_var('init_path')['_M_impl']
            begin, end = path['_M_start'], path['_M_finish']
            # Optimized Eigen DWARF can report a conflicting sizeof across TUs.
            # std::vector<Vector3d> stores three doubles per element here.
            stride = 3*8
            span = int(end)-int(begin)
            if span % stride:
                raise ValueError('Unexpected Vector3d storage span: '+str(span))
            count = span//stride
            data = gdb.selected_inferior().read_memory(int(begin), count*stride).tobytes()
            poses = [list(struct.unpack_from('<3d',data,i*stride)) for i in range(count)]
            emit({'kind':'initial_path', 'poses':poses,
                  'max_yaw_jump':max(abs(b[2]-a[2]) for a,b in zip(poses,poses[1:])),
                  'final_yaw_jump':poses[-1][2]-poses[-2][2]})
        except Exception as error:
            # PLT entry has no C++ this; the real-function breakpoint follows.
            if 'this' not in str(error) and 'optimized' not in str(error):
                emit({'kind':'entry_error','error':str(error)})
        return False

class InnerEnd(gdb.Breakpoint):
    def stop(self):
        global last_inner
        try:
            frame = frame_named('lbfgs_optimize')
            if frame is None:
                return False
            last_inner = {'return_code':optional(frame, 'ret', int),
                          'iterations':optional(frame, 'k', int),
                          'gradient_inf':optional(frame, 'gnorm_inf'),
                          'variables_inf':optional(frame, 'xnorm_inf'),
                          'delta_rate':optional(frame, 'rate'),
                          'cost':optional(frame, 'fx')}
            emit(dict(last_inner, kind='inner_stop', outer=outer_id))
        except Exception as error:
            emit({'kind':'inner_trace_error','error':str(error)})
        return False

class OuterResidual(gdb.Breakpoint):
    def stop(self):
        global outer_id
        try:
            frame = frame_named('ALMTrajOpt::optimizeSE2Traj')
            if frame is None or frame_named('lbfgs_optimize') is not None:
                return False
            obj = optimizer_pointer.dereference()
            n = int(obj['equal_num'])
            if n <= 0:
                return False
            hx = vector(obj['hx'],n)
            gx = vector(obj['gx'],6*n)
            mu = vector(obj['mu'],6*n)
            scales = vector(obj['scale_cx'],7*n)
            rho = float(obj['rho'])
            error = max(max(abs(v) for v in hx),
                        max(abs(max(g,-m/rho)) for g,m in zip(gx,mu)))
            names = ('speed_squared','long_acc_squared','lat_acc_squared',
                     'curvature_squared','attitude','roughness')
            constraints = {}
            for k, name in enumerate(names):
                scaling = [scales[7*i+1+k] for i in range(n)]
                if not bool(obj['use_scaling']) and k in (3,5):
                    scaling = [10.0 if k==3 else 1000.0]*n
                raw = [gx[6*i+k]/scaling[i] for i in range(n)]
                worst = max(range(n), key=lambda i: raw[i])
                constraints[name] = {
                    'raw_max_signed':raw[worst],
                    'raw_positive_count':sum(v > 0 for v in raw),
                    'scaled_max_positive':max(0.0,max(gx[k::6])),
                    'scaled_stop_error':max(abs(max(gx[6*i+k],-mu[6*i+k]/rho)) for i in range(n)),
                    'raw_kkt_error':max(abs(max(gx[6*i+k],-mu[6*i+k]/rho))/scaling[i] for i in range(n)),
                    'worst_pose':sample_pose(obj,worst)}
            raw_h = [abs(hx[i])/scales[7*i] for i in range(n)]
            worst = max(range(n),key=lambda i:raw_h[i])
            emit({'kind':'outer_residual','outer':outer_id,
                  'rho_after_dual_update':rho, 'samples':n,
                  'scaled_stop_error':error, 'tolerance':float(obj['epsilon_con']),
                  'passes_original_rule':error<float(obj['epsilon_con']),
                  'inner':dict(last_inner, outer_return_code=optional(frame,'result',int)),
                  'nonholonomic':{'raw_max_abs':raw_h[worst],
                      'scaled_max_abs':max(abs(v) for v in hx),
                      'worst_pose':sample_pose(obj,worst)},
                  'constraints':constraints})
            outer_id += 1
        except Exception as error:
            emit({'kind':'residual_trace_error','error':str(error)})
        return False

SolveStart('uneven_planner::ALMTrajOpt::optimizeSE2Traj')
InnerEnd('lbfgs.hpp:719')
OuterResidual('alm_traj_opt.cpp:265')
OuterResidual('alm_traj_opt.cpp:261')
end
run
