from types import SimpleNamespace

from camhealth.degradations import CAUSES
from camhealth.monitor import CameraHealthMonitor, MonitorConfig


def A(health, cause="clear"):
    probs = {c: 0.0 for c in CAUSES}
    probs[cause] = 1.0
    return SimpleNamespace(health=health, probs=probs)


def run(mon, seq):
    return [mon.update(a).status for a in seq]


def test_stays_ok_on_healthy_video_with_noise():
    mon = CameraHealthMonitor(MonitorConfig())
    seq = [A(90 + (7 if i % 2 else -7)) for i in range(200)]
    assert set(run(mon, seq)) == {"OK"}
    assert mon.events == []


def test_single_bad_frame_does_not_alert():
    mon = CameraHealthMonitor(MonitorConfig())
    seq = [A(95)] * 20 + [A(5, "glare")] + [A(95)] * 20
    assert "DEGRADED" not in run(mon, seq) and "CRITICAL" not in run(CameraHealthMonitor(), seq)


def test_escalates_and_names_cause():
    mon = CameraHealthMonitor(MonitorConfig(escalate_frames=3))
    statuses = run(mon, [A(95)] * 10 + [A(20, "fog")] * 30)
    assert statuses[-1] == "CRITICAL"
    assert mon.events[-1]["cause"] == "fog"


def test_recovery_is_slower_than_escalation():
    cfg = MonitorConfig(escalate_frames=3, recover_frames=15)
    mon = CameraHealthMonitor(cfg)
    statuses = run(mon, [A(55, "rain")] * 40 + [A(98)] * 60)
    first_alert = statuses.index("DEGRADED")
    back_ok = len(statuses) - 1 - statuses[::-1].index("DEGRADED")
    assert first_alert < 15
    assert back_ok - 40 >= cfg.recover_frames - 1


def test_hysteresis_prevents_flicker_at_threshold():
    mon = CameraHealthMonitor(MonitorConfig(alpha=1.0, escalate_frames=1, recover_frames=1, hysteresis=6))
    seq = [A(60, "blur")] * 3 + [A(72 if i % 2 else 68, "blur") for i in range(40)]
    statuses = run(mon, seq)
    assert statuses[3:] == ["DEGRADED"] * 40


def test_reset():
    mon = CameraHealthMonitor()
    run(mon, [A(10, "soiling")] * 20)
    mon.reset()
    assert mon.status == "OK" and mon.events == [] and mon.history == []
