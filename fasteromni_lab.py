"""Kiểm chứng số học chính xác (Fraction) abstract arXiv:2612.46762.

FasterOmni: Training-Free Codec-Aware and Pipeline-Accelerated Inference
for Omnimodal Video Reasoning (Haodong Zhang, Rui Xu, nộp 29/12/2026).
Chỉ dùng số in trong abstract chính thức; không chạy hệ thống gốc.
"""
from fractions import Fraction as F

# --- Số in trong abstract ---
FRAMES = 32
VISUAL_TOKENS = 11520            # ~11.520 token thị giác, Qwen2.5-Omni-7B
HOST_SHARE = F(599, 1000)        # 59,9% wall time host decoding/preparation
PRUNER_LO, PRUNER_HI = F(105, 100), F(108, 100)   # in-LLM pruner 1,05-1,08x
SELECTOR = F(62, 100)            # per-query semantic selector 0,62x
N_MIN, N_FLOOR = 4, 24           # cổng I-frame hai ngưỡng
QUESTIONS, VIDEOS = 1322, 766
FULL, FOLLOW, CORE = F(332, 100), F(564, 100), F(152, 100)
FOLLOW_SECONDS = F(101, 100)     # 1,01 s/query ở follow-up
AUDIO_Q = 1190
AUDIO_FULL, OMNIZIP = F(361, 100), F(108, 100)
VRAM_BEFORE, VRAM_AFTER = F(3005, 100), F(2458, 100)   # GiB reserved
VRAM_CUT = F(182, 1000)          # 18,2%
ACC, ACC_BASE, P_ACC = F(7685, 100), F(7821, 100), F(63, 1000)
MINI, MINI_VMME, MINI_FOLLOW = F(216, 100), F(270, 100), F(295, 100)
MINI_ACC, MINI_BASE, MINI_P = F(7700, 100), F(7776, 100), F(295, 1000)
# Abstract không in: độ trễ tuyệt đối từng cấu hình (trừ 1,01 s follow-up),
# phần cứng GPU cụ thể, phân bố độ dài clip/GOP/keyframe, tỉ lệ fallback,
# số câu từng dataset, CI, allocated (vs reserved) memory, cache hit rate.


def tokens_per_frame():
    return F(VISUAL_TOKENS, FRAMES)


def amdahl_ceiling(share_removed):
    """Trần speedup khi xóa hoàn toàn một thành phần chiếm `share_removed`
    wall time và phần còn lại không đổi."""
    return 1 / (1 - share_removed)


def followup_fraction(questions=QUESTIONS, videos=VIDEOS):
    """Giả định mỗi video có đúng một câu đầu: tỉ lệ câu follow-up."""
    return F(questions - videos, questions)


def harmonic_mix(speedups_weights):
    """Speedup trung bình đúng (tổng thời gian) của hỗn hợp các lớp câu hỏi:
    1 / sum(w_i / s_i)."""
    return 1 / sum(w / s for s, w in speedups_weights)


def implied_first_speedup(overall, follow_speedup, follow_weight):
    """Speedup câu đầu suy ra nếu overall là hỗn hợp điều hòa của câu đầu
    (trọng số 1-w) và follow-up (trọng số w)."""
    inv_first = (1 / overall - follow_weight / follow_speedup) / (1 - follow_weight)
    return 1 / inv_first


def follow_weight_needed(overall, first_speedup, follow_speedup):
    """Tỉ lệ follow-up cần để hỗn hợp điều hòa đạt `overall`."""
    return (1 / first_speedup - 1 / overall) / (1 / first_speedup - 1 / follow_speedup)


def vram_cut_fraction():
    return (VRAM_BEFORE - VRAM_AFTER) / VRAM_BEFORE


def gib_to_gb(gib):
    """1 GiB = 2^30 byte; 1 GB = 10^9 byte."""
    return gib * F(2**30, 10**9)


def implied_correct(accuracy_pct, n=QUESTIONS):
    """Số câu đúng nguyên gần nhất khớp % in (2 chữ số thập phân)."""
    exact = accuracy_pct * n / 100
    return round(float(exact)), exact


def accuracy_gap_pp(acc=ACC, base=ACC_BASE):
    return base - acc
