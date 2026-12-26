#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
mode="${1:-help}"
if (($#)); then shift; fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
python="${DUPLEX_PYTHON:-python3}"

usage() {
  cat <<'HELP'
DuplexRUA • A Real-Time Full-Duplex Inference Framework for Robot-Use Agents

./run.sh demo                             Interrupt a scripted action locally (CPU only)
./run.sh demo --compare                   Compare primitive and delta on one goal (CPU only)
./run.sh test [PYTEST_ARGS...]            Run offline tests
./run.sh assets                           Fetch and verify the Isaac Sim 4.5 robot models
./run.sh check                            Check the simulation environment without starting Kit
./run.sh rua [ARGS...]                    Launch DuplexRUA (--scene stack|conveyor, default port 8770)
./run.sh stack [ARGS...]                  Run RGB stacking (--demo for the scripted baseline)
./run.sh control [ARGS...]                Serve the EEF pose API and manual controls on port 8765
./run.sh llm [ARGS...]                    Run a tool-calling client against the EEF API
./run.sh isaac [ARGS...]                  Open the empty workcell or inspect it with --headless
./run.sh build DIR                        Generate Blender and USD scenes in a new directory
./run.sh verify [DIR]                     Check scene geometry and camera alignment in Blender
./run.sh blender [DIR]                    Open the editable scene

Use the active Python environment or set DUPLEX_PYTHON. For a standalone
Isaac Sim installation set ISAACSIM_PATH to the directory with setup_conda_env.sh.
HELP
}

scene_path() {
  [[ $# -le 1 ]] || { echo "Expected at most one build directory" >&2; exit 2; }
  if (($#)); then
    WORKCELL_USD_DIR="$(realpath -- "$1")"
    blend="$WORKCELL_USD_DIR/UR5-Empty.blend"
  else
    WORKCELL_USD_DIR="$root/isaac"
    blend="$root/blender/UR5-Empty.blend"
  fi
  export WORKCELL_USD_DIR
  [[ -s "$blend" ]] || {
    echo "Missing scene: $blend. Run ./run.sh build outputs/workcell and pass outputs/workcell." >&2
    exit 1
  }
}

require_robot() {
  "$python" scripts/robot_assets.py --check
}

case "$mode" in
  help|--help|-h) usage; exit 0 ;;
  demo) exec "$python" examples/interrupt.py "$@" ;;
  test) exec "$python" -m pytest -p no:cacheprovider -q tests "$@" ;;
  assets) exec "$python" scripts/robot_assets.py "$@" ;;
  llm) exec "$python" isaac/run_llm_stack.py "$@" ;;
  blender) scene_path "$@"; exec blender "$blend" ;;
  verify)
    scene_path "$@"
    exec blender --factory-startup -b "$blend" -t 8 --python-exit-code 1 --python blender/verify.py
    ;;
  build)
    [[ $# -eq 1 && -n "${1:-}" && ! -e "$1" ]] || { echo "Specify a new output directory" >&2; exit 2; }
    require_robot
    mkdir -p -- "$(dirname -- "$1")"
    mkdir -- "$1"
    WORKCELL_OUT="$(realpath -- "$1")"
    export WORKCELL_OUT USD_WRITE_NEW_USDC_FILES_AS_VERSION=0.8.0
    exec blender --factory-startup -b -t 8 --python-exit-code 1 \
      --python blender/extract.py --python blender/build.py
    ;;
  check) entry=scripts/check_setup.py ;;
  rua) entry=isaac/run_rua.py ;;
  isaac) entry=isaac/preview.py ;;
  stack) entry=isaac/run_rgb_stack.py ;;
  control) entry=isaac/run_eef_control.py ;;
  *) echo "Unknown command: $mode. Try ./run.sh help" >&2; exit 2 ;;
esac

if [[ "$mode" != check && " $* " != *" --help "* && " $* " != *" -h "* ]]; then
  require_robot
fi
if [[ " $* " == *" --headless "* ]]; then unset DISPLAY; fi
if [[ -n "${ISAACSIM_PATH:-}" ]]; then
  setup="$ISAACSIM_PATH/setup_conda_env.sh"
  [[ -f "$setup" ]] || { echo "Missing $setup. Check ISAACSIM_PATH." >&2; exit 1; }
  # The vendor script expands optional, unset shell variables.
  set +u
  # shellcheck disable=SC1090
  source "$setup"
  set -u
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec "$python" "$root/$entry" "$@"
