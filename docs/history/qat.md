1. Quy trình chẩn đoán của họ (chuẩn để theo)
Build ba engine từ cùng một mô hình: FP16, PTQ (--int8 --fp16, không Q/DQ) và QAT.
Dùng cờ --useCudaGraph --useSpinWait --noDataTransfers --exportLayerInfo --exportProfile --profilingVerbosity=detailed.
Vẽ đồ thị engine bằng trex rồi so đồ thị QAT với đồ thị PTQ. PTQ là chuẩn vàng vì TensorRT tự chọn fusion tốt nhất. Mục tiêu của họ là làm đồ thị QAT giống đồ thị PTQ.
Sửa vị trí Q/DQ, quay lại bước 1, lặp đến khi tốc độ QAT gần bằng PTQ.
Chỉ sau đó mới fine-tune để lấy lại độ chính xác. Họ tối ưu tốc độ trước, chưa quan tâm mAP.
Phải đo trên thiết bị đích, vì TensorRT chọn kernel khác nhau trên mỗi GPU.
Ba điều kiện họ đặt ra cho QAT nhanh:

Mọi lớp tính toán nặng phải chạy INT8.
Q/DQ không được phá fusion.
Không có chuyển đổi INT8↔FP không cần thiết.
2. Lỗi họ gặp và cách sửa
Concat
TensorRT gộp đầu vào và đầu ra của Concat thành một tensor. Nếu các Q/DQ quanh đó có scale khác nhau thì phát sinh chuyển đổi dư.
Cách sửa: mọi Conv đọc kết quả Concat dùng chung một _input_quantizer, và các Q của đầu vào Concat cũng dùng chung với nó.
MaxPool
DQ "đi xuyên" qua MaxPool theo luật commute, nên TensorRT coi MaxPool là INT8.
Cách sửa: quantizer sau MaxPool dùng chung với quantizer của các nhánh cùng đọc đầu vào của MaxPool.
Add (residual)
Hai đầu vào của phép cộng được lượng tử riêng. Họ thêm QuantAdd và cho cả hai đầu vào dùng chung quantizer của cv1 trong Bottleneck.
Lớp bỏ lượng tử
Đầu Detect cuối (model.105.m) bị bỏ qua bằng --ignore-policy, và họ có lệnh sensitive để tìm lớp nhạy cảm.
3. Mình khác họ ở đâu
Cách ràng buộc scale. Họ gán chung đối tượng quantizer (_input_quantizer = major) trước khi calibrate và fine-tune, nên mô hình học với scale chung. Mình lấy max của nhóm sau khi huấn luyện, không học lại. Cách của mình có thể làm mất mAP, và bù lại bằng QAT ngắn là hợp lý.
Add chưa được xử lý rõ. Rule của họ có Add với Bottleneck. Hàm tìm nhóm của mình chỉ theo dõi Concat, Split, MaxPool, Upsample, chưa có Add. Cần kiểm tra quant_ops_pruned_yolo26.py xem hai đầu vào Add có chung scale không. Đây là chỗ nhiều khả năng còn sót.
Họ tìm nhóm từ đồ thị ONNX, còn mình tìm từ trace PyTorch. Kết quả tương đương, nhưng cần so số nhóm của hai cách nếu muốn chắc.
4. Con số quan trọng nhất trong repo
YOLOv7 trên Orin: FP16 140 qps, QAT bản lỗi v1 180 qps, QAT tối ưu 207 qps, PTQ 206 qps. Bản lỗi của họ vẫn nhanh hơn FP16 khoảng 1.29x.
QAT của mình, dù đã vá, vẫn không nhanh hơn FP16. Nên vấn đề của mình không chỉ là ràng buộc scale. Các nghi vấn còn lại:
40 Conv còn ở FP16 (attention và head).
Mô hình quá nhỏ nên chi phí cố định áp đảo.
Cấu hình giới hạn xung và SM khác Orin.
PTQ implicit của họ rớt mAP50 từ 0.697 xuống 0.632, còn Q/DQ PTQ hiệu chuẩn bằng PyTorch giữ 0.696. Đây là lý do PTQ implicit của mình chỉ dùng để đo tốc độ.
Trong DeepStream, với 16 luồng, INT8 cho 264 fps khi post-process bằng CUDA nhưng chỉ 135 fps khi post-process bằng CPU, bằng đúng FP16 (135). Post-process CPU có thể xóa sạch lợi ích INT8. Parser Python của mình chạy NMS bằng cv2 trên CPU nên có nguy cơ này. Đây là một lý do khác khiến INT8 không thể hiện ra ở mức hệ thống, và nên đo riêng thời gian parser.
DeepStream không hỗ trợ CUDA graph, nên số trtexec của họ cao hơn số deepstream-app.