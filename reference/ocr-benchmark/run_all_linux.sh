#!/bin/bash
# Linux driver: one engine at a time, saves after every photo, resumes.
# Run inside tmux:  BENCH_ROOT=<folder> tmux new -d -s ocr 'bash run_all_linux.sh'
R=${BENCH_ROOT:-$HOME/medication-bag}; N=$R/notes/benchmark; V=$R/variants; D=$R/demo
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 BENCH_THREADS=6 PYTHONIOENCODING=utf-8
mkdir -p $N/logs
run() { # env cfg variants
  echo "### $(date '+%F %T') start $2 [$3]"
  BENCH_VARIANTS=$3 $R/envs/$1/bin/python -I $N/run_engine.py $2 $V $N/out >> $N/logs/$2.log 2>&1
  echo "### $(date '+%F %T') end $2 exit=$?"
}
run easy   easyocr_cht clean
run paddle paddle_v5_mobile blur,dim,skew
run rapid  rapidocr_default blur,dim,skew
run paddle paddle_v5_cht_team clean
echo "### $(date '+%F %T') scoring + report"
cd $N && $R/envs/rapid/bin/python -I score.py . $D > score_output.txt 2>&1
$R/envs/rapid/bin/python -I build_report.py . $V $D > logs/report.log 2>&1
echo "### $(date '+%F %T') ALLDONE"
