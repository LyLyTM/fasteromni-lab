# fasteromni-lab

Kiểm chứng số học chính xác (Fraction) các con số trong abstract
**FasterOmni: Training-Free Codec-Aware and Pipeline-Accelerated Inference
for Omnimodal Video Reasoning** (arXiv:2612.46762, Haodong Zhang, Rui Xu,
nộp 29/12/2026). Chỉ đọc abstract chính thức, không chạy hệ thống gốc.
Thư viện chuẩn thuần, 11 test, benchmark 6 bảng.

## Abstract in gì

Triển khai LLM đa phương thức 7B–9B trên một GPU workstation/edge server
(24–32 GB VRAM) với clip 30–180 s vẫn tốn kém: Qwen2.5-Omni-7B 32 khung
sinh ~11.520 token thị giác cộng audio, giữ 30,05 GiB VRAM và tốn 59,9%
wall time cho host decoding/chuẩn bị. Pruner token trong LLM vẫn decode và
encode đủ 32 khung (tăng tốc 1,05–1,08×), còn selector ngữ nghĩa theo từng
câu hỏi cộng chi phí chấm điểm nhiều giây (0,62×) và chặn tái dùng giữa các
câu hỏi. FasterOmni không huấn luyện, nhận biết codec: cổng cung I-frame
hai ngưỡng (N_min=4, N_floor=24) kiểm tra số keyframe trước khi decode, lùi
về lấy mẫu P/B-frame khi clip ít keyframe và ép sàn giữ lại trên video web
thưa; lấy mẫu I-frame đều không phụ thuộc câu hỏi đạt phủ thời gian
minimax tối ưu chứng minh được; decode seek-first có cổng cùng rút token
thị giác hiệu chuẩn KL (VTW19 ở lớp 19 trên Qwen) kết hợp tái dùng đầu
vào, prefetch CPU bất đồng bộ (PrefetchRingBuffer) và cache đặc trưng giữa
các câu hỏi (EncoderCache). Trên 1.322 câu hỏi/766 video (Video-MME,
NExT-QA, MVBench), FasterOmni-Full đạt tăng tốc đầu-cuối **3,32×** so với
Qwen 32 khung (**5,64×** ở câu follow-up tại 1,01 s/câu; FasterOmni-Core
từng câu **1,52×**; **3,61×** so với 1,08× của OmniZip trên 1.190 câu
audio), cắt bộ nhớ reserved đỉnh 18,2% (30,05 → 24,58 GiB), giữ độ chính
xác 76,85% so với 78,21% (p=0,063) với Core–Full ngang nhau tuyệt đối.
Chuyển giao zero-shot sang MiniCPM-o 4.5 (9B) với VTW22 hiệu chuẩn cho
2,16× (2,70× trên Video-MME, 2,95× follow-up) ở 77,00% so với 77,76%
(p=0,295). Abstract không in: độ trễ tuyệt đối từng cấu hình ngoài
1,01 s/câu follow-up, GPU cụ thể, phân bố độ dài clip/GOP/keyframe, tỉ lệ
fallback P/B, số câu từng dataset, khoảng tin cậy, bộ nhớ allocated (khác
reserved), hay tỉ lệ trúng cache.

## Phát hiện chính

1. **Ba con số speedup không cùng một phép đo, và headline nằm ở tái
   dùng.** Core từng câu chỉ 1,52×; Full 3,32× gấp 2,1842× Core;
   follow-up 5,64× gấp 3,7105× Core. Abstract nói Core–Full ngang nhau
   tuyệt đối về độ chính xác, nên phần chênh Full/Core là thuần hệ thống
   (prefetch + cache + tái dùng), không phải chất lượng mô hình. Ai dùng
   một câu hỏi duy nhất mỗi video nhận con số gần Core hơn Full.
2. **Hỗn hợp câu hỏi trong benchmark không tự sinh ra 3,32× từ Core +
   follow-up.** 1.322 câu/766 video = 1,7258 câu/video; nếu mỗi video một
   câu đầu thì follow-up chiếm 42,06%. Hỗn hợp điều hòa (đúng theo tổng
   thời gian) của 1,52× và 5,64× ở tỉ lệ đó chỉ là 2,1941×. Muốn chạm
   3,32× chỉ bằng hai lớp này cần 74,22% câu là follow-up; hoặc, giữ
   42,06%, speedup câu đầu *trong Full* phải là 2,5566× chứ không phải
   1,52× của Core — tức prefetch/cache cũng tăng tốc câu đầu, nhưng
   abstract không tách đóng góp từng thành phần nên không kiểm chứng
   được cách chia này.
3. **Trần Amdahl của host decoding là 2,4938×.** Host prep chiếm 59,9%
   wall time; xóa sạch nó mà phần còn lại không đổi tối đa được
   1/0,401 = 2,4938×. Core 1,52× nằm dưới trần (hợp lý cho cơ chế bỏ
   decode/encode thừa), nhưng Full 3,32× và follow-up 5,64× vượt trần —
   chúng buộc phải cắt cả tính toán mô hình (rút token VTW) và/hoặc khấu
   hao tái dùng qua nhiều câu hỏi. Headline vì thế không phải câu chuyện
   "bỏ decode" đơn thuần.
4. **24,58 GiB vẫn không vừa thẻ 24 GB.** Cắt 18,2030% (in 18,2%) là
   đúng số học, nhưng mức sau vẫn trên 24 GiB 0,58 GiB (2,42%), và đổi
   sang GB thập phân là 26,39 GB (trước: 32,27 GB). Thẻ "24 GB" chỉ có
   22,35 GiB, thẻ "32 GB" có 29,80 GiB — nên cấu hình sau vẫn cần thẻ
   32 GB, và baseline 30,05 GiB thậm chí vượt cả thẻ 32 GB danh nghĩa.
   Đây là bộ nhớ *reserved*, không phải allocated; abstract không in
   allocated nên không biết khoảng trống thật.
5. **Chênh độ chính xác là ~18 câu và chưa có ý nghĩa thống kê ở 5%.**
   76,85% so với 78,21% trên 1.322 câu là −1,36 điểm, tương ứng ~1.016
   so với ~1.034 câu đúng (suy ra từ % làm tròn), p=0,063. MiniCPM-o:
   −0,76 điểm, p=0,295 (số câu ~1.018 so với ~1.028 nếu cùng n=1.322 —
   abstract không khẳng định cùng mẫu số). "Giữ độ chính xác" đúng theo
   nghĩa không bác bỏ được giả thuyết bằng nhau, nhưng điểm ước lượng
   vẫn thấp hơn ở cả hai mô hình.
6. **Tập con audio chiếm 90,02% benchmark.** Phép so với OmniZip
   (3,61× so với 1,08×, tỉ lệ 3,3426×) chạy trên 1.190/1.322 câu audio;
   chỉ 132 câu không audio nằm ngoài phép so đó. Selector ngữ nghĩa
   0,62× nghĩa là thời gian gấp 1,6129× baseline — chậm hơn 61% — là
   điểm tựa so sánh yếu; pruner 1,05–1,08× cũng vậy. Baseline mạnh nhất
   trong abstract về tốc độ từng câu vẫn là chính Qwen 32 khung.
7. **Chuyển giao MiniCPM-o nhỏ hơn và không có Core để đối chiếu.**
   Tổng 2,16×, Video-MME 2,70×, follow-up 2,95×; với cùng hỗn hợp
   42,06% follow-up, speedup câu đầu suy ra là 1,8085×. Không có số
   Core của MiniCPM-o nên không tách được phần tái dùng như ở Qwen.

## Chạy

```bash
python3 -m unittest -v   # 11 test
python3 benchmark.py     # 6 bảng
```

## English summary

Exact-arithmetic (Fraction) audit of the FasterOmni abstract
(arXiv:2612.46762). The 3.32x end-to-end headline is 2.18x the 1.52x
per-query Core speedup, so most of it is systems reuse (prefetch/cache),
not per-query inference; with 1,322 questions over 766 videos (42.06%
follow-ups if one first question per video), a harmonic mix of Core and
the 5.64x follow-up rate gives only 2.19x — reaching 3.32x needs either
74.22% follow-ups or a 2.56x first-question speedup inside Full, which
the abstract does not decompose. Removing the 59.9% host-decoding share
caps speedup at 2.49x by Amdahl, so Full/follow-up must also cut model
compute and amortize reuse. Peak reserved memory falls 18.20% to
24.58 GiB, still above a 24 GB card (22.35 GiB). Accuracy drops 1.36
points (~18 of 1,322 questions, p=0.063).
