#!/bin/bash
# CARLA closed-loop evaluation of one model on one GPU (copy of run_closed_loop_v2.sh + traffic seed: TM_SEED env, default 0, 2026-10-31):
#   CARLA 0.9.10.1 server (headless) + model server (tfuse, Python 3.10) + leaderboard evaluator with BridgeAgent (carla37, Python 3.7)
# SERVER=model_server_adaptive.py (default model_server.py): adaptive time steps if CONF_DIR has adaptive.json, statistics in OUT.adaptive_stats.jsonl
# Usage: [RESUME=1] [SERVER=...] run_closed_loop_v2.sh CONF_DIR ROUTES_XML OUT_JSON GPU PORT_BASE [REPETITIONS]   (RESUME=1: continue OUT_JSON)
#   CONF_DIR: args.txt (+ ablation.json) + exactly one checkpoint *.pth
#   PORT_BASE: CARLA rpc = base (streaming base+1), traffic manager = base+10, model server = base+20 (all must be free)
CONF=$1; ROUTES=$2; OUT=$3; GPU=$4; BASE=$5; REPS=${6:-1}
W=${SPIKEFUSER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CARLA_ROOT=$W/carla
E37=${CARLA37_ENV:?set CARLA37_ENV to the Python 3.7 conda env with the CARLA 0.9.10.1 client}
PY310=${PY310:-python}
CARLA_PORT=$BASE; TM_PORT=$((BASE+10)); MODEL_PORT=$((BASE+20))
LOG=${OUT%.json}
mkdir -p $(dirname $OUT)

for p in $CARLA_PORT $((CARLA_PORT+1)) $((CARLA_PORT+2)) $TM_PORT $MODEL_PORT; do
  if ss -ltn | grep -q ":$p "; then echo "port $p is in use, choose another PORT_BASE"; exit 1; fi
done

cleanup() {
  [ -n "$MODEL_PID" ] && kill $MODEL_PID 2>/dev/null
  [ -n "$CARLA_PID" ] && kill $CARLA_PID 2>/dev/null
  sleep 5
  pkill -9 -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=$CARLA_PORT" 2>/dev/null
  [ -n "$MODEL_PID" ] && kill -9 $MODEL_PID 2>/dev/null
}
trap cleanup EXIT

echo "$(date) starting CARLA on GPU $GPU, port $CARLA_PORT"
cd $CARLA_ROOT
SDL_VIDEODRIVER=offscreen SDL_HINT_CUDA_DEVICE=$GPU DISPLAY= ./CarlaUE4.sh -opengl -carla-rpc-port=$CARLA_PORT -nosound > $LOG.carla.log 2>&1 &
CARLA_PID=$!

echo "$(date) starting the model server on GPU $GPU, port $MODEL_PORT"
cd $W/team_code_transfuser
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 ADAPTIVE_STATS=$LOG.adaptive_stats.jsonl $PY310 ${SERVER:-model_server.py} --port $MODEL_PORT > $LOG.model_server.log 2>&1 &
MODEL_PID=$!

# wait for CARLA (client connection) and the model server
export PYTHONPATH=$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg:$CARLA_ROOT/PythonAPI/carla:$CARLA_ROOT/PythonAPI:$W/scenario_runner:$W/leaderboard:$W/team_code_transfuser
export LD_LIBRARY_PATH=$E37/lib:$LD_LIBRARY_PATH
for i in $(seq 60); do
  $E37/bin/python -c "import carla; c = carla.Client('localhost', $CARLA_PORT); c.set_timeout(5.0); c.get_server_version()" 2>/dev/null && break
  sleep 5
done
for i in $(seq 60); do grep -q "listening" $LOG.model_server.log && break; sleep 2; done
echo "$(date) CARLA and model server ready"

export MODEL_SERVER_PORT=$MODEL_PORT
export CHALLENGE_TRACK_CODENAME=SENSORS DATAGEN=0
export SCENARIO_RUNNER_ROOT=$W/scenario_runner LEADERBOARD_ROOT=$W/leaderboard
cd $W
OMP_NUM_THREADS=4 $E37/bin/python -u $W/leaderboard/leaderboard/leaderboard_evaluator_local.py \
  --port=$CARLA_PORT --trafficManagerPort=$TM_PORT --timeout=600 \
  --scenarios=$W/leaderboard/data/longest6/eval_scenarios.json --routes=$ROUTES --repetitions=$REPS \
  --track=SENSORS --checkpoint=$OUT \
  --agent=$W/team_code_transfuser/submission_agent_bridge.py --agent-config=$CONF \
  --trafficManagerSeed=${TM_SEED:-0} --debug=0 $( [ "$RESUME" = "1" ] && echo --resume=1 ) >> $LOG.leaderboard.log 2>&1
rc=$?
echo "$(date) leaderboard finished with code $rc -> $OUT"
exit $rc
