# the patched launcher and the script for a stopped run, for real, in a folder of their own, with a network of width 96 on small training tasks: names, a control, a run begun from it, killed, going on, evaluated. chain.sh <GPU>
# The folder is deleted after use. To make it again: mkdir -p $B/external/mdl_work/repro_rearc/assets $B/runs; ln -s /data/minjun_dev/toy-NEO/arc/external/{mdlARC,venv_mdl211} $B/external/; rsync -a --exclude __pycache__ $F/tree/ $B/external/mdlARC_neo_argument_centred/; python3 $F/checks/small_data.py $B
F=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final; B=$F/work/sandbox; X=$B/external; R=$B/runs; L=$F/logs; G=$1; PY=$X/venv_mdl211/bin/python; now() { TZ=Asia/Seoul date +%H:%M:%S; }
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 BESIDE=1
for s in mdlarc_neo_program_run.sh mdlarc_neo_go_on.sh; do sed -e "s#/data/minjun_dev/toy-NEO/arc/external#$X#g; s#/data/minjun_dev/toy-NEO/runs_mdlarc#$R#g" $F/launcher/$s > $B/$s; done
# small network and a checkpoint an epoch; the settings are otherwise the real ones
 python3 - $B/mdlarc_neo_program_run.sh <<'P'
import sys; p = sys.argv[1]; t = open(p).read(); a = 'd["skip_evals"] = skip\n'; assert t.count(a) == 1
open(p, "w").write(t.replace(a, a + 'd["defaults"].update(d_model=96, n_heads=4, d_ff=192, num_workers=2, kept_checkpoint_every=2, rolling_checkpoint_every=1); d["validate_cuda"] = False\n'))
P
sed 's#^FREE=.*#echo ACCEPTED; exit 0#' $B/mdlarc_neo_program_run.sh > $B/names.sh
rm -rf $X/mdl_work/neo_on_arc* $R/*
go() { echo "== $(now) $*"; }
if [ -z "$SKIP_NAMES" ]; then
C=$R/some/pretrain; mkdir -p $C; touch $C/tiny.epoch100.pt $C/tiny.epoch50.pt $C/tiny.epoch010.pt; A="ARGUMENT=colour ARGUMENT_CARRY=1"; Q="SOURCE=mdlARC_neo_argument_centred"
try() { local want=$1 name=$2; shift 2; local got=$(env $Q "$@" bash $B/names.sh $name $G rearc codes 2>&1 | tail -1); [ "$got" = ACCEPTED ] && got=accepted || got="refused: ${got:0:150}"; echo "$([[ $got = $want* ]] && echo ok || echo WRONG) $name | $* | $got"; }
try accepted neo_on_arc_rearc_colour_carried_centred_from100_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_START=$C/tiny.epoch100.pt
try accepted neo_on_arc_rearc_colour_carried_centred_from50_s43 $A ARGUMENT_CENTRE=1 ARGUMENT_START=$C/tiny.epoch50.pt
try accepted neo_on_arc_rearc_colour_carried_centred_from10_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_START=$C/tiny.epoch010.pt
try accepted neo_on_arc_rearc_colour_recoloured_centred_from100_s42 $A ARGUMENT_WHOLE=1 ARGUMENT_CENTRE=1 ARGUMENT_START=$C/tiny.epoch100.pt
try accepted neo_on_arc_rearc_colour_carried_centred_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_PRICE=0
try accepted neo_on_arc_rearc_colour_carried_s42 $A
try accepted neo_on_arc_rearc_s42 X=1
try refused neo_on_arc_rearc_colour_carried_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_START=$C/tiny.epoch100.pt
try refused neo_on_arc_rearc_colour_carried_centred_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_START=$C/tiny.epoch100.pt
try refused neo_on_arc_rearc_colour_carried_from100_s42 $A ARGUMENT_START=$C/tiny.epoch100.pt
try refused neo_on_arc_rearc_colour_carried_centred_from100_s42 $A ARGUMENT_CENTRE=1
try refused neo_on_arc_rearc_colour_carried_centred_from100_s42 $A ARGUMENT_START=$C/tiny.epoch100.pt
try refused neo_on_arc_rearc_colour_carried_centred_from100_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_START=$C/tiny.epoch50.pt
try refused neo_on_arc_rearc_colour_carried_centred_from10_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_START=$C/tiny.epoch100.pt
try refused neo_on_arc_rearc_colour_carried_centred_from100_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_START=tiny.epoch100.pt
try refused neo_on_arc_rearc_colour_carried_centred_from100_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_START=$C/gone/tiny.epoch100.pt
try refused neo_on_arc_rearc_colour_carried_centred_s42 $A
try refused neo_on_arc_rearc_s42 ARGUMENT_CENTRE=1
Q="SOURCE=mdlARC_old"; mkdir -p $X/mdlARC_old/src; cp /data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_argument/src/common.py $X/mdlARC_old/src/
try refused neo_on_arc_rearc_colour_carried_centred_from100_s42 $A ARGUMENT_CENTRE=1 ARGUMENT_START=$C/tiny.epoch100.pt
rm -rf $R/some
fi
over() { for i in $(seq 400); do kill -0 $1 2>/dev/null || return 0; sleep 2; done; echo "still running"; }
run() { local name=$1; shift; env SOURCE=mdlARC_neo_argument_centred VIEWS=2 "$@" bash $B/mdlarc_neo_program_run.sh $name $G rearc codes 64 8 1 8 ${SKIP:-1} 4 2 ${SEED:-42} | tee $B/said | cut -c1-600; P=$(grep -o 'pid [0-9]*$' $B/said | cut -d' ' -f2); [ -n "$P" ] || { echo NOT STARTED; exit 1; }; }
go control; run neo_on_arc_rearc_s42 X=1; over $P; grep -h "^epoch=\|Saved\|Error" $R/neo_on_arc_rearc_s42.log | grep -v step= | cut -c1-160 | tail -12
CK=$R/neo-on-arc-rearc-s42-d384-e8/pretrain/tiny.epoch2.pt; [ -f $CK ] || CK=$(ls $R/neo-on-arc-rearc-s42-d384-e8/pretrain/tiny.epoch*2.pt); N=neo_on_arc_rearc_colour_carried_centred_from2_s42; T="ARGUMENT=colour ARGUMENT_CARRY=1 ARGUMENT_CENTRE=1 ARGUMENT_START=$CK"
go another seed; SEED=43 run neo_on_arc_rearc_colour_carried_centred_from2_s43 $T; over $P; grep -h "Error" $R/neo_on_arc_rearc_colour_carried_centred_from2_s43.log | cut -c1-250 | head -3
go begun; SKIP=0 run $N $T; D=$R/${N//_/-}-d384-e8/pretrain
for i in $(seq 300); do grep -q "^epoch=5 " $R/$N.log && [ -f $D/tiny.rolling.pt ] && break; sleep 0.5; done
go go on while it is alive; bash $B/mdlarc_neo_go_on.sh $N $G
KIDS=$(ps -o pid= --ppid $P); MORE=$(for k in $KIDS; do ps -o pid= --ppid $k; done); go stop my own $P $KIDS; kill $P $KIDS; sleep 4; for k in $P $KIDS $MORE; do kill -0 $k 2>/dev/null && { echo "still there $k"; kill -9 $k; }; done
ls -la $D | tail -n +4 | cut -c25-; tail -n 2 $R/$N.log | cut -c1-200
go go on; NEED=10 bash $B/mdlarc_neo_go_on.sh $N $G | tee $B/said; P=$(grep -o 'pid [0-9]*$' $B/said | cut -d' ' -f2); over $P
grep -h "ARGUMENT_START\|^Argument\|goes on from\|^epoch=\|^codebook\|Resuming\|Saved checkpoint\|Error\|score\|Score\|solved" $R/$N.log | grep -v "step=" | cut -c1-330
go go on when it is finished; NEED=10 bash $B/mdlarc_neo_go_on.sh $N $G
 $PY -B - $D/tiny.pt <<'P'
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False); print("the last checkpoint: epoch", c["epoch"], "argument", c["argument"], "begun", c["argument_started"], "usual", tuple(c["model_state"]["program.usual"].shape), "lean", tuple(c["model_state"]["program.lean"].shape))
P
go done
