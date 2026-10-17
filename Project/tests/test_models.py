from hospital_agent.environment import Patient


def test_ml_and_dl_outputs(models):
    ml, dl = models
    hist = [dict(hr=105, sbp=110, spo2=95), dict(hr=112, sbp=105, spo2=93), dict(hr=118, sbp=98, spo2=91), dict(hr=125, sbp=90, spo2=89)]
    p1 = Patient("P1", 72, 132, 87, 39, sbp=84, symptoms=["ChestPain", "ShortnessOfBreath"], history=hist)
    lvl, pr, proba = ml.predict(p1)
    assert lvl in ("High", "Critical") and abs(sum(proba) - 1) < 1e-6
    d = dl.predict(p1)
    assert d and d[0] == "Critical" and d[1] > 0.8
    healthy = Patient("H", 30, 75, 99, 36.8, sbp=120)
    assert ml.predict(healthy)[0] == "Low" and dl.predict(healthy) is None   # no history -> DL not applicable


def test_dl_sees_trend_that_a_snapshot_cannot(models):
    """Same current vitals, different history: only the sequence model can tell them apart."""
    ml, dl = models
    now = dict(age=60, hr=112, sbp=104, spo2=93, temp=37.8, rr=21)
    worsening = Patient("W", **now, history=[dict(hr=84, sbp=128, spo2=98, rr=15), dict(hr=92, sbp=121, spo2=97, rr=17),
                                              dict(hr=98, sbp=115, spo2=96, rr=18), dict(hr=105, sbp=109, spo2=95, rr=20)])
    stable = Patient("S", **now, history=[dict(hr=112, sbp=104, spo2=93, rr=21, temp=37.8)] * 3 + [dict(hr=113, sbp=103, spo2=93, rr=21, temp=37.8)])
    assert ml.predict(worsening)[0] == ml.predict(stable)[0]
    order = ["Low", "Medium", "High", "Critical"]
    assert order.index(dl.predict(worsening)[0]) > order.index(dl.predict(stable)[0])
