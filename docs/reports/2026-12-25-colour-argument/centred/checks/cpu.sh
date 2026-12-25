# no GPU. 1. everything off: the final tree against the present one, outputs and gradients in full precision, then the data's fingerprint, start weights and random state.  2. CENTRE on, from nothing: against the tree the trials ran on
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python; OLD=/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_argument; TRIED=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/tree/mdlARC_neo_argument; NEW=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final/tree; A=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/argument/final; L=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final/logs; mkdir -p $L
pair() { local tag=$1 one=$2 run=$3 epoch=$4; shift 4; local o=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final/work/cpu_$tag.pt; rm -f $o; for t in $one $NEW; do env "$@" timeout 1700 $PY -B $A/work/cpu_grad.py $t/src $run $epoch $o 2>&1 | grep -v "^Depth\|^Loop" | tail -1 | cut -c1-400; done > $L/cpu_grad_$tag.log; rm -f $o; }
pair off_carried_0 $OLD neo_on_arc_rearc_colour_carried_s42 0 X=1 &
pair off_carried_120 $OLD neo_on_arc_rearc_colour_carried_s42 120 X=1 &
pair off_rearc $OLD neo_on_arc_rearc_s42 7 X=1 &
pair off_base $OLD neo_on_arc_base_s42 7 X=1 & wait
pair centre_0 $TRIED neo_on_arc_rearc_colour_carried_s42 0 MDLARC_NEO_ARGUMENT_CENTRE=1 &
pair centre_120 $TRIED neo_on_arc_rearc_colour_carried_s42 120 MDLARC_NEO_ARGUMENT_CENTRE=1 &
cd $A/review
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32
for a in off colour; do for t in $OLD $NEW; do (MDLARC_NEO_ARGUMENT=$a MDLARC_NEO_ARGUMENT_CARRY=$([ $a = off ] && echo 0 || echo 1) timeout 1700 $PY -B digest.py $t neo_on_arc_rearc_s42 3,120 20 2>&1 | tail -1 > $L/digest_${a}_$([ $t = $OLD ] && echo present || echo final).log) & done; done; wait
echo done
