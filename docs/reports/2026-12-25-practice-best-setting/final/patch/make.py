"""Puts BANK_WEIGHT into the launcher as the repository has it NOW and writes launcher.patch, run.sh (the whole new launcher) and try.sh (every check of it, nothing copied or started). Run again when the launcher has changed: it stops if a line it needs is gone."""
import difflib; from pathlib import Path
R, L, F = Path("/home/minjun_dev/toy-NEO"), "scripts/arc/external/mdlarc_neo_program_run.sh", Path(__file__).resolve().parents[1]; was = now = (R / L).read_text()


def put(old, new, times=1):
    global now
    assert now.count(old) == times, (now.count(old), old); now = now.replace(old, new)


put("# and with SOURCE=mdlARC_neo_parts, together with BANK:\n", """\
# and with SOURCE=mdlARC_neo_bank_beside:
#   BANK=8 BANK_WEIGHT=0.5              so many short questions about one operation beside every batch, 27 kinds of them, a kind more often the more of its questions are answered wrong. They have
#                                       a loss of their own, a token of theirs weighing BANK_WEIGHT; nothing of the ordinary sequences changes. The name has to contain _bank. In mdlARC_neo_bank,
#                                       which does not know BANK_WEIGHT, they count as ordinary ones, there with 22 kinds and all equally often
# and with SOURCE=mdlARC_neo_parts, together with BANK:
""")
put('else [ -z "$BANK" ] || { echo "BANK is set, but the name $1 does not say bank"; exit 1; }; fi\n', """\
else [ -z "$BANK$BANK_WEIGHT" ] || { echo "BANK or BANK_WEIGHT is set, but the name $1 does not say bank"; exit 1; }; fi
if [ "$3" = rearc ] && [ -n "$BANK" ] && [ -z "$PARTS" ]; then
  [ -n "$BANK_WEIGHT" ] && [ -z "$SPLICED" ] || { echo "BANK with rearc stands beside the ordinary sequences: it needs BANK_WEIGHT (SOURCE=mdlARC_neo_bank_beside) and no SPLICED"; exit 1; }
fi
if [[ $1 == *all6* ]]; then [ "$PROGRAM_READ" = all ] || { echo "$1 is named for reading all six codes in every iteration, but PROGRAM_READ is not all"; exit 1; }
else [ "$PROGRAM_READ" != all ] || [ -n "$PROGRAM_LENGTH" ] || { echo "PROGRAM_READ=all is set, but the name $1 does not say all6"; exit 1; }; fi
""")
put(" SPLICED_PLACE BANK ", " SPLICED_PLACE BANK BANK_WEIGHT ", 2)
put('[ -z "$PARTS" ] || NEED=', '[ -z "$BANK_WEIGHT" ] || NEED=$((NEED * 9 / 8))\n[ -z "$PARTS" ] || NEED=')
put("${BANK:+, bank $BANK}", "${BANK:+, bank $BANK${BANK_WEIGHT:+ beside the batch with weight $BANK_WEIGHT}}")
O = F / "patch"; (O / "run.sh").write_text(now); (O / "launcher.patch").write_text("".join(difflib.unified_diff(was.splitlines(True), now.splitlines(True), "a/" + L, "b/" + L)))
now = now[:now.index("rsync -a --exclude runs")] + 'echo "all checks passed, NEED=$NEED"\n'
put("C=$E/${SOURCE:-mdlARC_neo_program}", f'C=$E/${{SOURCE:-mdlARC_neo_program}}; [ "$SOURCE" != mdlARC_neo_bank_beside ] || C={F}/tree/mdlARC_neo_bank_beside'); put("$(pgrep -u", "$(false && pgrep -u"); put("FREE=$(($(nvidia-smi", "FREE=90; : $(($(nvidia-smi")
(O / "try.sh").write_text(now)
