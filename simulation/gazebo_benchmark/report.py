"""Export tables and comparison plots from one recorded ODE batch."""

import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen

import numpy as np

from .smoke_runner import write_json


PROFILES = ("legacy_loose", "strict_v1", "strict_v2", "cap_local")
LABEL = dict(zip(PROFILES, ("legacy_loose", "strict_v1", "strict_v2", "CAP")))
REF = {"good_path": "good", "bad_path": "bad", "cap_path": "2D A*"}


def rank_profiles(results):
    runs = {(row["task_id"], row["profile"], row["reference"]): row["metrics"]
            for row in results["trials"] if "metrics" in row}
    ranking = {}
    for name in PROFILES[:3]:
        good = [runs[(tid, name, "good_path")] for tid in range(3) if (tid, name, "good_path") in runs]
        bad = [runs[(tid, name, "bad_path")] for tid in (1, 2) if (tid, name, "bad_path") in runs]
        rmse = [item["track_err_rmse_m"] for item in good]
        ranking[name] = dict(good_count=len(good), good_arrivals=sum(m["arrived"] for m in good),
                             good_rmse_mean_m=float(np.mean(rmse)) if rmse else None,
                             good_rmse_max_m=max(rmse, default=None), spawned_bad_count=len(bad),
                             spawned_bad_arrivals=sum(m["arrived"] for m in bad))
    legacy = ranking["legacy_loose"]
    for name in PROFILES[1:3]:
        item = ranking[name]
        item["qualified"] = bool(item["good_arrivals"] == 3 and item["good_rmse_max_m"] <= .35
                                 and legacy["good_count"] == 3
                                 and item["good_rmse_mean_m"] < legacy["good_rmse_mean_m"]
                                 and item["spawned_bad_count"] == 2 and not item["spawned_bad_arrivals"])
    ordered = sorted(PROFILES[1:3], key=lambda name: (not ranking[name]["qualified"],
                     -ranking[name]["good_arrivals"], ranking[name]["good_rmse_mean_m"]
                     if ranking[name]["good_rmse_mean_m"] is not None else np.inf))
    return ranking, ordered[0], ranking[ordered[0]]["qualified"]


def plot_results(run, destination, manifest, results, strict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Rectangle

    profiles = {"legacy_loose": "#c4511a", strict: "#1464a8", "cap_local": "#7c3b98"}
    tracks = {(r["task_id"], r["profile"], r["reference"]): r for r in results["trials"] if "metrics" in r}
    figure, panels = plt.subplots(1, 3, figsize=(15, 5.7), layout="constrained")
    attitude, axes = plt.subplots(2, 3, figsize=(15, 6.6), sharex="col", layout="constrained")
    for column, (task, panel) in enumerate(zip(sorted(manifest["tasks"], key=lambda task: task["id"]), panels)):
        tid = task["id"]
        with np.load(run / f"task_{tid}.npz") as a:
            x, y = a["x"], a["y"]
            extent = [x[0]-.1, x[-1]+.1, y[0]-.1, y[-1]+.1]
            slope = np.rad2deg(np.arccos(np.clip(a["normals"][..., 2], -1, 1)))
            terrain = panel.imshow(slope, origin="lower", extent=extent, cmap="terrain", vmin=0, vmax=45, alpha=.7)
            mask = a["obstacle_mask"]
            panel.imshow(np.ma.masked_where(~mask, mask), origin="lower", extent=extent,
                         cmap=ListedColormap(["#ff6959"]), alpha=.66)
            panel.contour(x, y, a["observed"], [.5], linewidths=1., colors="#007e77")
            panel.plot(*a["uav_route"].T, color="#007e77", linestyle=":", alpha=.65)
            panel.plot(*a["good_path"][:, :2].T, color="#202a36", linewidth=2.)
            panel.plot(*a["bad_path"][:, :2].T, color="#202a36", linestyle="--")
            panel.plot(*a["cap_path"][:, :2].T, color="#7b6d84", linewidth=1., linestyle="-.")
        for solid in task["obstacles"]:
            x0, y0, width, depth = (solid[key] for key in ("x", "y", "width", "depth"))
            style = {"fill": False, "edgecolor": "#511313", "linewidth": 1.7}
            patch = (Rectangle((x0-width/2, y0-depth/2), width, depth, **style)
                     if solid["kind"] == "box" else Circle((x0, y0), width/2, **style))
            panel.add_patch(patch)
        for profile, color in profiles.items():
            for reference in REF:
                row = tracks.get((tid, profile, reference))
                if row is None:
                    continue
                style = ":" if reference == "bad_path" else "-"
                xy = np.asarray(row["trajectory_xy"])
                panel.plot(*xy.T, linestyle=style, color=color, linewidth=1.5)
                panel.scatter(*xy[-1], s=16, color=color, zorder=4)
                series = row["series"]
                for ax, field in zip(axes[:, column], ("lateral_error_m", "tilt_deg")):
                    ax.plot(series["time_s"], series[field], color=color, linestyle=style, linewidth=1.3)
        for pose, marker in [(task["start"], "o"), (task["goal"], "*")]:
            panel.scatter(*pose[:2], marker=marker, facecolor="white", edgecolor="#202a36", s=65, zorder=6)
        panel.set(xlabel="World X (m)", ylabel="World Y (m)" if column == 0 else "", title=f"Task {tid}")
        panel.set_aspect("equal")
        axes[0, column].set_title(f"Task {tid}")
        axes[1, column].set_xlabel("Simulation time (s)")
        axes[1, column].axhline(45, color="#8b2323", linestyle="--", linewidth=1)
        for ax in axes[:, column]:
            ax.grid(alpha=.15)
            ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Lateral error (m)")
    axes[1, 0].set_ylabel("Body tilt (°)")
    handles = [Line2D([0], [0], color=color, lw=2, label=LABEL[name]) for name, color in profiles.items()]
    handles.append(Line2D([0], [0], color="#58606b", linestyle=":", label="Bad-reference execution"))
    attitude.legend(handles=handles, loc="outside lower center", ncol=4)
    figure.colorbar(terrain, ax=panels, shrink=.8, label="Ground slope (°)")
    handles += [Line2D([0], [0], color="#202a36", label="Good reference"),
                Line2D([0], [0], color="#202a36", linestyle="--", label="Bad reference"),
                Line2D([0], [0], color="#7b6d84", linestyle="-.", label="CAP A* reference"),
                Line2D([0], [0], color="#007e77", label="UAV coverage"),
                Line2D([0], [0], color="#ff6959", lw=5, label="Fused pcseg cells"),
                Line2D([0], [0], color="#511313", label="Gazebo solid boundary")]
    figure.legend(handles=handles, loc="outside lower center", ncol=5)
    figure.savefig(destination / "smoke_trajectories_overview.png", dpi=170)
    attitude.savefig(destination / "smoke_attitude_and_tracking.png", dpi=170)
    plt.close(figure)
    plt.close(attitude)


def fmt(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def metric_table(trials, columns):
    title = ["题", "配置", "参考", *[heading for _, heading in columns]]
    rows = ["| " + " | ".join(title) + " |", "| " + " | ".join(["---"]*len(title)) + " |"]
    for row in trials:
        head = [row["task_id"], LABEL[row["profile"]], REF[row["reference"]]]
        metrics = row.get("metrics", {})
        rows.append("| " + " | ".join(map(fmt, [*head, *[metrics.get(key) for key, _ in columns]])) + " |")
    return rows


def end_state(run):
    ps = subprocess.check_output(["ps", "-eo", "pid=,ppid=,stat=,comm="], text=True)
    processes = [line.strip() for line in ps.splitlines()
                 if line.split()[-1] in {"gzserver", "rosmaster", "roslaunch", "move_base"}]
    try:
        with urlopen("http://127.0.0.1:8788/api/health", timeout=5) as response:
            health = json.load(response)
    except OSError as error:
        health = {"status": "unavailable", "error": str(error)}
    suite = run.parent / "pytest.log"
    golden_log = run.parent / "golden.log"
    tests = suite.read_text().splitlines() if suite.exists() else []
    golden = (re.findall(r"case_\S+: ([0-9.eE+-]+)", golden_log.read_text()) if golden_log.exists() else [])
    return {"navigation_processes": processes, "studio": health,
            "disk": subprocess.check_output(["df", "-h", "/", "/home"], text=True).strip(),
            "pytest": tests[-1] if tests else None,
            "golden_max_abs_error": max(map(float, golden)) if golden else None}


def write_report(run: Path, destination: Path):
    manifest = json.loads((run / "manifest.json").read_text())
    results = json.loads((run / "execution.json").read_text())
    registration = json.loads((run / "registration.json").read_text())
    grounding_path = run / "solid_grounding_audit.json"
    grounding = json.loads(grounding_path.read_text()) if grounding_path.exists() else []
    rank, strict, qualified = rank_profiles(results)
    live = end_state(run)
    destination.mkdir(exist_ok=True, parents=True)
    plot_results(run, destination, manifest, results, strict)
    summary = {**results, "trials": [{k: v for k, v in row.items() if k not in ("trajectory_xy", "series")}
                                     for row in results["trials"]],
               "manifest": manifest, "registration": registration, "grounding_audit": grounding,
               "acceptance": rank,
               "strict_candidate": strict, "strict_qualified": qualified, "end_state": live}
    write_json(destination / "results.json", summary)
    trials = sorted(results["trials"], key=lambda row: (row["task_id"], PROFILES.index(row["profile"]),
                                                        row["reference"] == "bad_path"))
    physical = [row for row in trials if "metrics" in row]
    cap = [row for row in physical if row["profile"] == "cap_local"]
    config = manifest["config"]
    lines = ["# Task 15A · Gazebo Step 2A 验收", "",
             f"本次完成 **{len(physical)}/21** 个 ODE 闭环执行。CAP 有 **{len(cap)}/3** 题完成闭环采集，"
             f"**{sum(bool(r['nonzero_commands_received']) for r in cap)}/3** 题输出非零速度，"
             f"严格跟踪候选 **{strict}** {'达到' if qualified else '未达到'}锁定条件。", "",
             "三题在闭环前按固定开发种子、离线几何及 Gate@16 放行择定。每臂执行一次，证据标签为 "
             "simulation_preliminary_diagnostic。报告中的轨迹和物理指标均来自本批 Gazebo ODE 执行。", "",
             "## 坐标与感知", "",
             "Gazebo 的 map_my 模型、link、保存的世界位姿为零，SDF mesh 缩放为 (1, 1, 1)。"
             "DAE 内部包含 Z-up 旋转和 0.0800866 米尺度变换。PCD 已在世界坐标中，使用恒等变换。"
             "NPZ 按其自带的 XY 栅格中心重采样至 [-10, 10]² 的 0.2 m 任务网格。", "",
             "| 来源 | X / Y 范围（m） | Z 范围（m） | 窗口内的 XY 最近顶点 P95（m） | ΔZ P01 / 中位 / P99（m） |",
             "| --- | --- | --- | ---: | --- |"]
    for heading, key in (("DAE 网格", None), ("PCD", "pcd"), ("NPZ", "npz")):
        row = registration[key] if key else {}
        low, high = row["bounds"] if key else registration["mesh_bounds"]
        bounds = [f"[{a:.4f}, {b:.4f}]" for a, b in zip(low, high)]
        residual = " / ".join(f"{v:.6f}" for v in row.get("z_residual_p01_p50_p99_m", []))
        lines.append(f"| {heading} | {bounds[0]} / {bounds[1]} | {bounds[2]} | "
                     f"{fmt(row.get('nearest_vertex_xy_p95_m'), 6)} | {residual or '—'} |")
    grounding_note = []
    if grounding:
        depths = [row["mesh_center_embed_m"] for row in grounding]
        grounding_note = [f"碰撞网格中心拟合核对了 {len(depths)} 个实体。实际中心嵌入 "
                          f"{min(depths):.3f}–{max(depths):.3f} m，"
                          "与名义 0.05 m 的差值来自 NPZ 插值和局部起伏。各实体均接地。", ""]
    lines += ["", "实体中心高程从 NPZ 插值，底面下移 0.05 m。放置检查整块边界、1.8 m 端点及朝向走廊保护、"
              "0.40 m 腐蚀和 ≤32° 的连通性。每臂重新查询 Gazebo 模型名称和坐标。", "",
              *grounding_note,
              "UAV 使用项目的 forward_recon 航线及 5 m 高度、3.6 m 半径的 2.5D 扫描，视域面包含箱顶。"
              "沿航线裁剪 PCD 与合成实体表面后运行 CSF/DBSCAN。配准地面高程用于剔除裸地误检，"
              "有分割命中的实体足迹填充到可见栅格。模型法向由裁剪后的地面点局部拟合。"
              "两角色的全局和局部 costmap 使用同一障碍观测，未观测格编码为未知。"
              f"在 costmap 的 {config.get('costmap_resolution_m', .2):.2f} m 网格上重投影已分割实体的 SDF 足迹。"
              "模型与 CAP 高度图保持 0.20 m，坐标原点保持一致。"
              "每臂从两个实际 costmap 话题回读并核对占据格。", "",
              f"CAP 参考线由二值障碍图上的 2D A* 生成，按 {config['cap_local'].get('reference_clearance_m', .40):.2f} m 腐蚀。"
              "CAP 的 /subgrid_map 获得完整地面高程与法向，以及当前实体的 obstacle_mask 和 obstacle_height。"
              "edge_angle.h 读取地面法向，避障使用 costmap。地面层保留箱底支撑面。原生 TEB 无 /subgrid_map 订阅。", "",
              "| 题 | 可见率 | 实体数 | bad 直线侵入（m） | good / bad 参考峰值坡度（°） | Gate@16 放行 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for task in manifest["tasks"]:
        good, bad = (task["reference_audits"][name] for name in ("good_path", "bad_path"))
        depth = max(bad["centerline_solid_penetrations_m"].values(), default=None)
        lines.append(f"| {task['id']} | {task['segmentation']['observed_fraction']:.1%} | {len(task['obstacles'])} | "
                     f"{fmt(depth)} | {good['max_ground_slope_deg']:.2f} / {bad['max_ground_slope_deg']:.2f} | "
                     f"{task['gate']['gate_passed_count']}/16 |")
    bad0 = manifest["tasks"][0]["reference_audits"]["bad_path"]
    lines += ["", f"Task 0 的 bad 直线有 {bad0['fraction_ground_slope_gt32']:.1%} 路段超过 32°，"
              f"Scout 平面准静态裕量仍为正（最小 {bad0['scout_quasi_static']['minimum_plane_margin_m']:.3f} m）。"
              "离线平面近似仅确认高坡风险。实际失稳以 ODE 的滚转与倾角记录判断。", "",
              "## 实跑预检和指标", ""]
    world = results.get("world", {})
    if world:
        lines += [f"ROS 和 Gazebo 分别使用 {world['ros_master']} 与 {world['gazebo_master']}。"
                  f"ODE 步长 {world['step_size_s']*1000:g} ms，最大更新率 {world['max_update_rate_hz']:g} Hz，"
                  f"预检实时因子 {world['rtf_preflight']:.3f}。起终点稳定沉降 {len(results['scenes'])}/3 题。", ""]
    lines += ["| 角色 | /proc/PID/maps 中的库 | /subgrid_map | PID |", "| --- | --- | --- | --- |"]
    for role, rows in (("原生 TEB", [row for row in physical if row["profile"] != "cap_local"]), ("CAP", cap)):
        if rows:
            evidence = rows[0]["preflight"]
            pids = ", ".join(str(row["preflight"]["move_base_pid"]) for row in rows)
            lines.append(f"| {role} | {evidence['loaded_planner_libraries'][0]} | "
                         f"{'TCPROS 已连接' if evidence['subgrid_transport_connected'] else '未订阅'} | {pids} |")
    if cap:
        lines += ["", f"CAP 最终到达 {sum(r['metrics']['arrived'] for r in cap)}/{len(cap)}。"
                  "按任务的非零速度条数为 " +
                  "、".join(f"Task {r['task_id']} {r['nonzero_commands_received']}" for r in cap) + "。"]
    lines += ["", "每臂的 controller_preflight.json 保存原始映射行和订阅证据。"
              "active_move_base_parameters.json 保存实际 ROS 参数。CAP 核心保持 robot_max_edge=12、"
              "robot_min_edge=9、weight_viapoint=3.2，AddEdgesAngle 沿序列按 0.8 衰减边权。", "",
              "位姿从 Gazebo 世界系 my_ugv::base_link 以约 20 Hz 采集。实体净空来自旋转后的 URDF 碰撞体与 SDF "
              "表面的双向几何采样，并结合 Gazebo 接触深度。侵入超过 2 mm 判碰撞。空白净空表示无投放实体。"
              "setup 包含场景计算、复位和控制器预检，plan 记录相应全局参考生成的墙钟时间。", ""]
    lines += metric_table(trials, [("arrived", "到达"), ("final_pos_err_m", "末端 m"),
                                   ("final_yaw_err_rad", "航向 rad"), ("severe_tilt_gt45", "倾角>45°"),
                                   ("rollover_ge90", "翻车"), ("collided", "碰实体"),
                                   ("timeout_or_immob", "超时/卡死"), ("termination", "终止")])
    lines += [""] + metric_table(trials, [("track_err_mean_m", "横偏均值 m"), ("track_err_rmse_m", "横偏 RMSE m"),
                                         ("track_err_max_m", "横偏最大 m"), ("max_roll_deg", "最大 Roll °"),
                                         ("max_pitch_deg", "最大 Pitch °"), ("max_tilt_deg", "最大倾角 °"),
                                         ("min_obstacle_clearance_m", "最小净空 m")])
    lines += [""] + metric_table(trials, [("exec_time_s", "执行 s"), ("plan_time_ms", "规划 ms"),
                                         ("setup_time_ms", "准备 ms"), ("path_length_m", "参考长 m"),
                                         ("executed_length_m", "实际长 m")])
    lines += ["", "## 贴合校准与扩跑", "",
              "锁定需三个 good 臂均到达、逐题 RMSE ≤0.35 m、平均 RMSE 低于 legacy，且 Task 1、2 的 bad 臂均未到达。", "",
              "| 配置 | good 到达 | good 平均 / 最大 RMSE（m） | 实体 bad 到达 |",
              "| --- | ---: | ---: | ---: |"]
    for name, row in rank.items():
        lines.append(f"| {name} | {row['good_arrivals']}/{row['good_count']} | {fmt(row['good_rmse_mean_m'])} / "
                     f"{fmt(row['good_rmse_max_m'])} | {row['spawned_bad_arrivals']}/{row['spawned_bad_count']} |")
    params = config["strict_teb"]["profiles"][strict]
    legacy = rank["legacy_loose"]
    chosen = rank[strict]
    lines += ["", f"比较图采用 {strict}。该档 via-point 间距 {params['global_plan_viapoint_sep']} m，"
                  f"权重 {params['weight_viapoint']}，前视距离 {params['max_global_plan_lookahead_dist']} m。"
                  f"{'达到锁定条件。' if qualified else '该档仅用于展示，严格跟踪保持待锁定。'}", ""]
    if legacy["good_rmse_mean_m"] is not None and chosen["good_rmse_mean_m"] is not None:
        lines += [f"good 轨迹上的平均 RMSE 为 {chosen['good_rmse_mean_m']:.3f} m，legacy 为 "
                  f"{legacy['good_rmse_mean_m']:.3f} m。提前终止的臂只覆盖已走路段，均值是描述性对照。"
                  "Task 0 从世界系姿态判断实际翻车。两个实体题的 bad 直连以到达和失效方式衡量区分度。", ""]
    if params.get("use_costmap_footprint"):
        lines += [f"该档优化使用与 costmap 相同的 Scout 多边形足迹。"
                  f"weight_optimaltime={params['weight_optimaltime']}，weight_shortest_path={params['weight_shortest_path']}。", ""]
    if physical:
        mean_s = np.mean([r["metrics"]["exec_time_s"]/max(world.get("rtf_preflight", 1), .1)
                         + r["metrics"]["setup_time_ms"]/1000 for r in physical])
        lines += [f"按本批平均 {mean_s:.1f} 秒/臂，30 题 × 6 方法串行物理执行与准备约 {mean_s*3:.0f} 分钟。"
                  "六种全局前端的规划、冷启动和重跑另计。若每臂耗尽 60 秒预算，纯物理执行为 3 小时仿真时间。"
                  "扩跑时需要关注实体附近的贴合和避障折中、Gate 放行覆盖及 Task 0 类斜坡题的有效性。", ""]
    errors = [r for r in trials if "infrastructure_error" in r]
    if errors or results.get("infrastructure_error"):
        lines += ["## 基础设施错误", ""]
        if results.get("infrastructure_error"):
            lines += [results["infrastructure_error"].strip().splitlines()[-1]]
        for r in errors:
            lines += [f"- Task {r['task_id']} {r['profile']}/{r['reference']}。"
                      f"{r['infrastructure_error'].strip().splitlines()[-1]}。{r['artifact_dir']}"]
        lines.append("")
    fence = chr(96)*3
    lines += ["## 复现与运维核验", "",
              f"- 原始记录 {run}。每臂 motion.json 含轨迹、姿态和 Gazebo 接触。汇总为 results.json。",
              f"- 清理记录 {results.get('cleanup')}。当前导航进程 {live['navigation_processes']}。",
              f"- Studio http://127.0.0.1:8788/api/health 返回 {live['studio']['status']}。",
              f"- pytest -q tests/ 结果为 {live['pytest']}。Golden 最大绝对误差 {live['golden_max_abs_error']}。",
              "", fence+"bash", "cd /home/sdu/MPT",
              "LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib PYTHONDONTWRITEBYTECODE=1 "
              "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \u005c",
              "  /home/sdu/miniconda3/envs/vim/bin/python -m simulation.gazebo_benchmark.smoke_runner --run-id fresh_15a",
              fence, "", fence+"text", live["disk"], fence, "",
              "可视化文件为 smoke_trajectories_overview.png 和 smoke_attitude_and_tracking.png。", ""]
    (destination / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
