#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export TMPDIR=/home/sdu/tmp
export MPLCONFIGDIR=/home/sdu/tmp/matplotlib
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
export PYTHONDONTWRITEBYTECODE=1
python=/home/sdu/miniconda3/envs/vim/bin/python
pid_file="$TMPDIR/mpt_visualizer.pid"
log_file="$TMPDIR/mpt_visualizer.log"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"

running() {
    [[ -s "$pid_file" ]] || return 1
    read -r pid < "$pid_file"
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    [[ -r "/proc/$pid/cmdline" ]] || return 1
    local command
    command=$(tr '\0' ' ' < "/proc/$pid/cmdline")
    [[ "$command" == *"$python -u -m tools.visualizer.server "* ]]
}

stop() {
    if running; then
        kill "$pid"
        for ((attempt=0; attempt<50; attempt++)); do
            running || break
            sleep 0.1
        done
        if running; then
            echo "服务仍在退出，PID $pid" >&2
            return 1
        fi
    fi
    rm -f -- "$pid_file"
}

start() {
    if running; then
        echo "服务已运行，PID $pid · $log_file"
        return
    fi
    setsid --fork "$python" -u -c '
import os
import sys
with open(sys.argv[1], "w") as handle:
    print(os.getpid(), file=handle)
os.execv(sys.executable, [sys.executable, "-u", "-m", "tools.visualizer.server", *sys.argv[2:]])
' "$pid_file" "$@" </dev/null >"$log_file" 2>&1
    for ((attempt=0; attempt<100; attempt++)); do
        if running && grep -q '^Path MeanFlow Studio ·' "$log_file"; then
            echo "服务已就绪，PID $pid · $log_file"
            return
        fi
        sleep 0.2
    done
    echo "服务未就绪，请查看 $log_file" >&2
    return 1
}

action="${1:-start}"
if (( $# )); then shift; fi
case "$action" in
    start) start "$@" ;;
    restart) stop && start "$@" ;;
    stop) stop ;;
    status)
        if running; then
            echo "服务已运行，PID $pid · $log_file"
        else
            echo "服务未运行"
            exit 1
        fi ;;
    *) echo "用法：$0 {start|restart|status|stop} [--host HOST --port PORT --device DEVICE]" >&2
       exit 2 ;;
esac
