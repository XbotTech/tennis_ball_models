"""OnlineTracker 的静止候选抑制（网前躺着不动的球）。

候选流固定为两颗球：
  - 静止球 (150,100)，score 4.5（模拟现实中它偶尔 peak/mass 更高）
  - 活球从 (50,150) 每帧 +2px 向右移动，score 4.0
旧逻辑会一直选静止球；开启 static_suppress 后，约 18 帧（30 帧窗口内
命中 18 次）开始把它丢掉，改跟活球。

跑法（二选一）::

    PYTHONPATH=. .venv/Scripts/python.exe tests/test_tracker_static.py
    PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/test_tracker_static.py -v
"""
from ball_detect.models.postprocessors.tracker import OnlineTracker

STATIC_XY = (150.0, 100.0)
MOVE_X0, MOVE_Y = 50.0, 150.0
N = 60


def _dets(t, static_score=4.5, moving_score=4.0):
    moving = {"xy": (MOVE_X0 + 2.0 * t, MOVE_Y), "score": moving_score,
              "peak": 0.75, "area": 28, "mass": 16.0}
    static = {"xy": STATIC_XY, "score": static_score,
              "peak": 0.76, "area": 28, "mass": 17.0}
    return [static, moving]


def _run(suppress: bool):
    tr = OnlineTracker(max_disp=300.0, static_suppress=suppress)
    picks = []
    for t in range(N):
        xy, visi = tr.update(_dets(t))
        picks.append(tuple(xy) if visi else None)
    return tr, picks


def test_static_candidate_suppressed_and_moving_ball_followed():
    tr, picks = _run(suppress=True)
    # 前 18 帧左右还在选静止球（历史不够），之后应该稳定跟活球
    for t in range(30, N):
        assert picks[t] is not None
        assert abs(picks[t][0] - (MOVE_X0 + 2.0 * t)) < 5.0
        assert abs(picks[t][1] - MOVE_Y) < 5.0


def test_suppression_can_be_disabled():
    tr, picks = _run(suppress=False)
    for t in range(N):
        assert picks[t] == STATIC_XY


def test_only_static_candidate_is_still_returned():
    tr = OnlineTracker(max_disp=300.0, static_suppress=True)
    for t in range(40):
        det = {"xy": STATIC_XY, "score": 4.5, "peak": 0.76,
               "area": 28, "mass": 17.0}
        xy, visi = tr.update([det])
        assert visi
        assert xy == STATIC_XY
    assert tr._is_static(det)  # 确实被判成静止，但因为是唯一候选仍保留


def test_refresh_clears_static_history():
    tr, _ = _run(suppress=True)
    tr.refresh()
    det = {"xy": STATIC_XY, "score": 4.5, "peak": 0.76,
           "area": 28, "mass": 17.0}
    tr.update([det])
    assert not tr._is_static(det)
    assert len(tr._cand_hist) == 1


def test_scores_use_new_ranking():
    """排序用 score；重捕阈值读 mass（旧口径），不因新 score 变小而误杀。"""
    tr = OnlineTracker(max_disp=300.0, static_suppress=False,
                       reacquire_min_score=5.0)
    det = {"xy": (100.0, 100.0), "score": 0.8, "peak": 0.8,
           "area": 1, "mass": 0.8}
    assert tr._evidence(det) == 0.8
    det_mass = {"xy": (100.0, 100.0), "score": 3.8, "peak": 0.75,
                "area": 26, "mass": 15.0}
    assert tr._evidence(det_mass) == 15.0


def _main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {name}: {e}")
        except Exception as e:                                # noqa: BLE001
            failed += 1
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    import sys
    sys.exit(_main())
