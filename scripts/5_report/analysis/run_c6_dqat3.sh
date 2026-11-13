#!/bin/bash
# Chạy lại phân tích Chương 6 với nhánh A là mô hình chưng cất (A: _c2/A-distill-p50-v2.pt và QAT sau chưng cất
# runs/exp16-ppe9-sho/distill/n-sho-dqat3-p50), nhánh B giữ tinh chỉnh và QAT2. Mã gốc không đổi: chỉ thay tên checkpoint
# và thư mục ra bằng sed khi chạy. Đầu ra ở /tmp/c6d3/{anal,c6fig,fail,qual,agree.json}.
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true
export PYTHONPATH=/home/ubuntu/dqh/pq-2.2.1:/home/ubuntu/dqh/pq-2.2.1/deps
S=_c6d3_src; R=/tmp/c6d3/run; mkdir -p /tmp/c6d3 $R
SUB='s#E + "/train/n-sho-finetune-p50/weights/best.pt"#"_c2/A-distill-p50-v2.pt"#; s#V + "/train/n-sho-qat-p50/weights/best.pt"#E + "/distill/n-sho-dqat3-p50/weights/best.pt"#; s#n-kdB-qat-p50#n-kdB-qat2-p50#g; s#/tmp/#/tmp/c6d3/#g'
for f in anal fail c6fig c6fig_qat; do sed "$SUB" $S/$f.py > $R/$f.py; done
for f in c6_agree c6_render_cells; do sed "$SUB" $S/$f.py > $R/$f.py; done
for f in anal c6fig c6fig_qat fail c6_agree c6_render_cells; do echo "== $f"; .venv/bin/python $R/$f.py 2>&1 | grep -v "it/s" | tail -2; done
echo C6DQAT3_FINISHED
