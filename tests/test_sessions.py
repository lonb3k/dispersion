"""A session still in progress must not be read as a close."""
import pandas as pd

from dispersion.data import completed_sessions

BARS = pd.DataFrame({"Close": [18.38, 18.46, 20.48]}, index=pd.to_datetime(["2026-12-02", "2026-12-03", "2026-12-04"]))


def last_bar(now):
    return f"{completed_sessions(BARS, pd.Timestamp(now, tz='UTC').tz_convert('America/New_York')).index[-1]:%Y-%m-%d}"


def test_only_closed_sessions_are_kept():
    assert last_bar("2026-12-04 11:04") == "2026-12-03"   # run that started 13 hours late, before the open
    assert last_bar("2026-12-04 17:29") == "2026-12-03"   # in the middle of the session
    assert last_bar("2026-12-04 21:35") == "2026-12-04"   # after the close
    assert last_bar("2026-12-05 03:30") == "2026-12-04"   # next day in UTC, same evening in New York


def test_empty_frame_passes_through():
    assert completed_sessions(pd.DataFrame(columns=["Close"])).empty


def test_quotes_belong_to_the_session_they_were_made_in():
    from dispersion.sessions import quote_session
    at = lambda t: f"{quote_session(pd.Timestamp(t, tz='UTC').tz_convert('America/New_York')):%Y-%m-%d}"
    assert at("2026-12-05 03:30") == "2026-12-04"   # Friday's evening run, started after midnight UTC
    assert at("2026-12-04 11:04") == "2026-12-03"   # before the open
    assert at("2026-12-02 17:29") == "2026-12-02"   # in session
    assert at("2026-12-07 04:00") == "2026-12-04"   # Sunday night in New York
    assert at("2026-11-27 04:17") == "2026-11-25"   # Thanksgiving
