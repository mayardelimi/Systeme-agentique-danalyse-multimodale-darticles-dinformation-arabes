import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from metadata.verify import verify, parse_date

REF = "2026-12-05"
def v(**k): return verify(reference_date=REF, **k)

def test_coherent():
    r = v(source="ElSharq", published_date="2026-11-30", url="https://www.al-sharq.com/a/1")
    assert r["verdict"] == "cohérente" and r["issues"] == []

def test_future_date():
    r = v(source="youm7", published_date="2027-03-01", url="https://www.youm7.com/x")
    assert r["verdict"] == "suspecte" and r["issues"][0]["code"] == "date_in_future"

def test_one_day_tolerance():
    assert v(source="youm7", published_date="2026-12-06")["verdict"] != "suspecte"

def test_missing_date_is_undetermined():
    assert v(source="youm7")["verdict"] == "indéterminée"

def test_unparsable_date():
    r = v(source="youm7", published_date="hier soir")
    assert r["verdict"] == "indéterminée" and r["issues"][0]["code"] == "date_unparsable"

def test_too_old():
    assert v(source="youm7", published_date="2005-01-01")["issues"][0]["code"] == "date_too_old"

def test_source_url_mismatch():
    r = v(source="ElSharq", published_date="2026-11-01", url="https://www.youm7.com/a")
    assert r["verdict"] == "suspecte" and r["issues"][0]["code"] == "source_url_mismatch"

def test_invalid_url():
    assert v(source="elrai", published_date="2026-11-01", url="not a url")["verdict"] == "suspecte"

def test_future_year_in_title():
    r = v(source="youm7", published_date="2026-11-01", title="خطة 2031 للطاقة")
    assert "future_year_in_content" in [i["code"] for i in r["issues"]]

def test_arabic_digits():
    assert parse_date("٢٠٢٦-١١-٠١").isoformat() == "2026-11-01"

def test_iso_with_tz():
    assert parse_date("2026-11-01T10:00:00Z").isoformat() == "2026-11-01"

def test_unknown_source_alone_is_info():
    r = v(source="BlogX", published_date="2026-11-01")
    assert r["verdict"] == "cohérente" and r["issues"][0]["severity"] == "info"

def test_bad_reference():
    assert v(source="x")["status"] == "ok"
    assert verify(reference_date="zzz")["status"] == "invalid_input"
