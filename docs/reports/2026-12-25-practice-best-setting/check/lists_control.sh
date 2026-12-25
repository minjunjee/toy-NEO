cd "$(dirname "$0")"; R=neo_on_arc_rearc_all6_s42
timeout 900 nice tools/run.sh $R 1 library_bank.py --out $PWD/out > log/library-control.txt 2>&1; tail -n 1 log/library-control.txt
timeout 2400 nice tools/run.sh $R 1 write_lists.py hand 0 --out $PWD/out > log/lists-control.txt 2>&1; tail -n 1 log/lists-control.txt; echo end
