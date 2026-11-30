set pagination off
set confirm off
set breakpoint pending on
set print thread-events off
handle SIGINT nostop noprint pass
python
import gdb, json, os, math
trace_root = os.environ['MPT_FAILURE_TRACE']
plan_call = 0
planner_pointer = None

def planner_frame():
    frame = gdb.newest_frame()
    while frame is not None:
        if 'KinoAstar::plan' in (frame.name() or ''):
            return frame
        frame = frame.older()
    return gdb.selected_frame()

def eigen(value, count):
    data = value['m_storage']['m_data']
    try:
        data = data['array']
    except gdb.error:
        pass
    return [float(data[i]) for i in range(count)]

def scalar_vector(value, count):
    data = value['m_storage']['m_data']
    return [float(data[i]) for i in range(count)]

def emit(record):
    record['plan_call'] = plan_call
    with open(trace_root+'/trace.jsonl', 'a') as stream:
        stream.write(json.dumps(record)+'\n')
    gdb.write('MPT_DIAGNOSTIC '+json.dumps({k:v for k,v in record.items() if k not in ('nodes',)})+'\n')

class PlanStart(gdb.Breakpoint):
    def stop(self):
        global plan_call, planner_pointer
        plan_call += 1
        try:
            pointer = planner_frame().read_var('this')
            planner_pointer = gdb.Value(int(pointer)).cast(pointer.type)
        except Exception as error:
            emit({'kind':'entry_pointer_unavailable','error':str(error),
                  'frame':str(gdb.selected_frame().name())})
            pass
        return False

class SearchFailure(gdb.Breakpoint):
    def stop(self):
        try:
            frame = planner_frame()
            try:
                obj = frame.read_var('this').dereference()
            except Exception:
                obj = planner_pointer.dereference()
            container = obj['open_set']['c']['_M_impl']
            queue_size = int(container['_M_finish']-container['_M_start'])
            if queue_size:
                return False  # Optimized source-line location also covers success return.
            try:
                count = int(frame.read_var('use_node_num'))
            except Exception:
                count = int(obj['expanded_nodes']['data_']['_M_h']['_M_element_count'])
            start = obj['path_node_pool']['_M_impl']['_M_start']
            nodes = []
            for i in range(count):
                node = start[i].dereference()
                nodes.append({'state':eigen(node['state'],3), 'index':eigen(node['index'],3),
                              'g':float(node['g_score']), 'f':float(node['f_score']),
                              'status':int(node['node_state'])})
            terrain = obj['uneven_map']['_M_ptr'].dereference()
            occ = terrain['occ_buffer']['_M_impl']['_M_start']
            size = int(terrain['occ_buffer']['_M_impl']['_M_finish']-occ)
            with open(trace_root+'/actual_occ_call_'+str(plan_call)+'.bin','wb') as stream:
                stream.write(gdb.selected_inferior().read_memory(int(occ),size).tobytes())
            emit({'kind':'search_open_exhausted','used_nodes':count,'allocated_nodes':int(obj['allocate_num']),
                  'yaw_resolution':float(obj['yaw_resolution']),'nodes':nodes})
        except Exception as error:
            emit({'kind':'search_trace_error','error':str(error)})
        return False

class OptimizerFailure(gdb.Breakpoint):
    def stop(self):
        try:
            obj = gdb.selected_frame().read_var('this').dereference()
            n = int(obj['equal_num'])
            hx = scalar_vector(obj['hx'],n)
            gx = scalar_vector(obj['gx'],6*n)
            mu = scalar_vector(obj['mu'],6*n)
            scales = scalar_vector(obj['scale_cx'],7*n)
            rho = float(obj['rho'])
            residual = [max(g, -m/rho) for g,m in zip(gx,mu)]
            kinds = ('speed_squared','long_acc_squared','lat_acc_squared','curvature_squared','attitude','roughness')
            summary = {}
            for k,name in enumerate(kinds):
                scaling = [scales[7*i+1+k] for i in range(n)]
                values = [gx[6*i+k]/scaling[i] for i in range(n)]
                kkt = [abs(residual[6*i+k])/scaling[i] for i in range(n)]
                summary[name] = {'max_signed_violation':max(values),'max_abs_complementarity':max(kkt),
                                 'scale_min':min(scaling),'scale_max':max(scaling)}
            eq = max(abs(hx[i])/scales[7*i] for i in range(n))
            old_error = max(max(abs(v) for v in hx),max(abs(v) for v in residual))
            emit({'kind':'optimizer_max_iterations','samples':n,'outer_limit':int(obj['max_iter']),
                  'tolerance':float(obj['epsilon_con']),'physical_lateral_velocity_error':eq,
                  'old_scaled_stop_error':old_error,
                  'old_scaled_rule_would_accept':old_error<float(obj['epsilon_con']),
                  'constraint_errors':summary})
        except Exception as error:
            emit({'kind':'optimizer_trace_error','error':str(error)})
        return False

PlanStart('uneven_planner::KinoAstar::plan')
SearchFailure('kino_astar.cpp:250')
OptimizerFailure('alm_traj_opt.cpp:273')
end
run
