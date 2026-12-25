# the launcher's checks with 14 names and switches, nothing started
cd "$(dirname "$0")"; B="SOURCE=mdlARC_neo_bank_beside PROGRAM_READ=all"; N=neo_on_arc_rearc_bank_all6_s42
t() { local name=$1 set=$2; shift 2; echo "$name $set | $* => $(env "$@" bash try.sh $name 3 $set codes 2>&1 | tail -n 1 | cut -c1-170)"; }
t $N rearc $B BANK=8 BANK_WEIGHT=0.5
t neo_on_arc_rearc_bank_weight025_all6_s42 rearc $B BANK=8 BANK_WEIGHT=0.25
t neo_on_arc_rearc_bank_all6_s43 rearc $B BANK=8 BANK_WEIGHT=0.5
t $N rearc $B BANK=8
t $N rearc $B BANK_WEIGHT=0.5
t $N rearc SOURCE=mdlARC_neo_bank_beside BANK=8 BANK_WEIGHT=0.5
t neo_on_arc_rearc_bank_s42 rearc $B BANK=8 BANK_WEIGHT=0.5
t neo_on_arc_rearc_all6_s44 rearc $B BANK=8 BANK_WEIGHT=0.5
t $N rearc $B BANK=8 BANK_WEIGHT=0.5 SPLICED=0.33 SPLICED_PLACE=off
t $N rearc SOURCE=mdlARC_neo_bank PROGRAM_READ=all BANK=8 BANK_WEIGHT=0.5
t neo_on_arc_base_spliced_off_bank_all6_s44 base SOURCE=mdlARC_neo_bank PROGRAM_READ=all BANK=12 SPLICED=0.33 SPLICED_PLACE=off
t neo_on_arc_rearc_all6_s43 rearc PROGRAM_READ=all SOURCE=mdlARC_neo_next
t neo_on_arc_rearc_colour_carried_s44 rearc SOURCE=mdlARC_neo_argument ARGUMENT=colour ARGUMENT_CARRY=1
t neo_on_arc_rearc_s44 rearc X=1
