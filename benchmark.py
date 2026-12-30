"""6 bảng kiểm chứng từ số trong abstract arXiv:2612.46762."""
from fractions import Fraction as F

import fasteromni_lab as L


def x(v):
    return f"{float(v):.4f}x"


print("== Bảng 1: ba speedup Qwen không cùng một phép đo ==")
print(f"Core/câu đơn {x(L.CORE)} | Full đầu-cuối {x(L.FULL)} "
      f"(gấp {x(L.FULL / L.CORE)} Core) | follow-up {x(L.FOLLOW)} "
      f"(gấp {x(L.FOLLOW / L.CORE)} Core) tại {float(L.FOLLOW_SECONDS)} s/câu")
print(f"baseline follow-up suy ra: {float(L.FOLLOW_SECONDS * L.FOLLOW):.4f} s/câu")

print("\n== Bảng 2: hỗn hợp câu đầu/follow-up (1.322 câu / 766 video) ==")
w = L.followup_fraction()
print(f"câu/video {float(F(L.QUESTIONS, L.VIDEOS)):.4f}; tỉ lệ follow-up "
      f"nếu 1 câu đầu/video: {float(w) * 100:.2f}%")
mix = L.harmonic_mix([(L.CORE, 1 - w), (L.FOLLOW, w)])
print(f"hỗn hợp điều hòa Core+follow-up: {x(mix)} (headline Full {x(L.FULL)})")
need = L.follow_weight_needed(L.FULL, L.CORE, L.FOLLOW)
print(f"tỉ lệ follow-up cần để Core+follow-up chạm {x(L.FULL)}: "
      f"{float(need) * 100:.2f}%")
first = L.implied_first_speedup(L.FULL, L.FOLLOW, w)
print(f"hoặc speedup câu đầu trong Full suy ra: {x(first)} (Core in {x(L.CORE)})")

print("\n== Bảng 3: trần Amdahl của host decoding 59,9% ==")
print(f"xóa sạch host prep, phần còn lại không đổi: tối đa "
      f"{x(L.amdahl_ceiling(L.HOST_SHARE))}; Core {x(L.CORE)} dưới trần, "
      f"Full {x(L.FULL)}/follow-up {x(L.FOLLOW)} trên trần "
      f"-> phải cắt cả tính toán mô hình và/hoặc tái dùng qua câu hỏi")
print(f"token thị giác/khung: {float(L.tokens_per_frame()):.0f}; "
      f"pruner {x(L.PRUNER_LO)}-{x(L.PRUNER_HI)}; selector {x(L.SELECTOR)} "
      f"= thời gian {x(1 / L.SELECTOR)} baseline")

print("\n== Bảng 4: VRAM reserved 30,05 -> 24,58 GiB ==")
print(f"cắt {float(L.vram_cut_fraction() * 100):.4f}% (in 18,2%); "
      f"24,58 GiB vẫn trên 24 GiB {float(L.VRAM_AFTER - 24):.2f} GiB "
      f"({float((L.VRAM_AFTER / 24 - 1) * 100):.2f}%)")
print(f"đổi GB thập phân: {float(L.gib_to_gb(L.VRAM_BEFORE)):.2f} -> "
      f"{float(L.gib_to_gb(L.VRAM_AFTER)):.2f} GB; thẻ 24 GB = "
      f"{float(F(24 * 10**9, 2**30)):.2f} GiB, thẻ 32 GB = "
      f"{float(F(32 * 10**9, 2**30)):.2f} GiB")

print("\n== Bảng 5: độ chính xác và số câu đúng suy ra (n=1.322) ==")
for name, acc, base, p in [("Qwen", L.ACC, L.ACC_BASE, L.P_ACC),
                           ("MiniCPM-o", L.MINI_ACC, L.MINI_BASE, L.MINI_P)]:
    n_acc, _ = L.implied_correct(acc)
    n_base, _ = L.implied_correct(base)
    print(f"{name}: {float(acc):.2f}% vs {float(base):.2f}% "
          f"(-{float(L.accuracy_gap_pp(acc, base)):.2f} điểm, "
          f"~{n_acc} vs ~{n_base} câu đúng, chênh ~{n_base - n_acc} câu, "
          f"p={float(p):.3f})")

print("\n== Bảng 6: tập con audio và chuyển giao MiniCPM-o ==")
print(f"câu audio {L.AUDIO_Q}/{L.QUESTIONS} = "
      f"{float(F(L.AUDIO_Q, L.QUESTIONS) * 100):.2f}%; Full {x(L.AUDIO_FULL)} "
      f"vs OmniZip {x(L.OMNIZIP)} = tỉ lệ {x(L.AUDIO_FULL / L.OMNIZIP)}")
mini_first = L.implied_first_speedup(L.MINI, L.MINI_FOLLOW, w)
print(f"MiniCPM-o tổng {x(L.MINI)}, Video-MME {x(L.MINI_VMME)}, "
      f"follow-up {x(L.MINI_FOLLOW)}; speedup câu đầu suy ra cùng hỗn hợp: "
      f"{x(mini_first)}")
