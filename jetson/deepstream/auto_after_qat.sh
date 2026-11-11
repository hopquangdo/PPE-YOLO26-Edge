#!/bin/bash
# Chờ hai lượt QAT (exp_qat4) xong rồi đo, tất cả ở chế độ giả lập Orin Nano, tuần tự để không tranh GPU:
#   1. trtexec batch 2 và 16: Prune-FT-PTQ và Prune-FT-QAT (đối chiếu: QAT phải ra khoảng 158,5 FPS ở batch 16)
#   2. DeepStream 1, 2, 4, 8 camera: Base-FP32, Base-FP16, Prune-FT-QAT (đối chiếu), Mô hình đề xuất
#   3. trtexec lần hai cho Prune-FT-QAT, để thấy máy không trôi trong lúc đo
# Kết quả: night/results/bench_b16_final*.txt, dsbench/out/ds_final.jsonl, dsbench/out/auto.log
D=/home/ubuntu/dqh/ds; N=$D/night; K=$D/dsbench; LOG=$K/out/auto.log
until grep -q QAT4_DONE $N/logs/sz.txt 2>/dev/null; do sleep 60; done
echo "$(date) QAT xong, bắt đầu đo" >> $LOG
sleep 30   # cho GPU nguội và giải phóng bộ nhớ
cd $D
E=/results/engines16
JET=1 TAG=final1 BENCH_LIST="$E/A_ft_ptqdet.engine:A_ft_ptqdet $E/A_ft_qatdet.engine:A_ft_qatdet" bash b16/go_b16.sh bench >> $LOG 2>&1
cd $K
JET=1 TAG=final REPEAT=3 SECONDS_EACH=20 CAMS="1 2 4 8" \
  ENGINES="$E/G_fp32.engine:Base-FP32:fp32 $E/G_fp16.engine:Base-FP16:fp16 $E/A_ft_qatdet.engine:Prune-FT-QAT:int8 $E/B_ds_qatdet.engine:Mo-hinh-de-xuat:int8" \
  bash sim_563.sh >> $LOG 2>&1
cd $D
JET=1 TAG=final2 BENCH_LIST="$E/A_ft_qatdet.engine:A_ft_qatdet" bash b16/go_b16.sh bench >> $LOG 2>&1
echo "$(date) AUTO_DONE" >> $LOG
