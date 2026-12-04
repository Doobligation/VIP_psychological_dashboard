"""Empatica S3 / Avro bridge: conversion to CHAP samples, wear, anonymised IDs, batch delivery."""
import importlib.util
import math
import time

import pytest

from tools import empatica_bridge as eb

from helpers import engine

HAVE_AVRO = importlib.util.find_spec("fastavro") is not None
SCHEMA = {
    "type": "record", "name": "AvroData", "fields": [
        {"name": "timezone", "type": "int"},
        {"name": "rawData", "type": {"type": "record", "name": "RawData", "fields": [
            {"name": "eda", "type": {"type": "record", "name": "Eda", "fields": [
                {"name": "timestampStart", "type": "long"}, {"name": "samplingFrequency", "type": "float"},
                {"name": "values", "type": {"type": "array", "items": "float"}}]}},
            {"name": "temperature", "type": {"type": "record", "name": "Temperature", "fields": [
                {"name": "timestampStart", "type": "long"}, {"name": "samplingFrequency", "type": "float"},
                {"name": "values", "type": {"type": "array", "items": "float"}}]}},
            {"name": "systolicPeaks", "type": {"type": "record", "name": "SystolicPeaks", "fields": [
                {"name": "peaksTimeNanos", "type": {"type": "array", "items": "long"}}]}}]}}]}
START = 1_700_000_000


def write_avro(path, start_s, seconds, eda=lambda t: 2 + .1 * math.sin(t / 5), beat_ms=800, temp=33.0):
    import fastavro
    path.parent.mkdir(parents=True, exist_ok=True)
    beats = [int(start_s * 1e9 + i * beat_ms * 1e6) for i in range(int(seconds * 1000 / beat_ms))]
    record = dict(timezone=-18000, rawData=dict(
        eda=dict(timestampStart=int(start_s * 1e6), samplingFrequency=4.0,
                 values=[eda(start_s + i / 4) for i in range(seconds * 4)]),
        temperature=dict(timestampStart=int(start_s * 1e6), samplingFrequency=1.0,
                         values=[temp + i / 1000 for i in range(seconds)]),
        systolicPeaks=dict(peaksTimeNanos=beats)))
    with path.open("wb") as stream:
        fastavro.writer(stream, fastavro.parse_schema(SCHEMA), [record])


def key_for(enrollment, start, date="2023-11-14"):
    return f"{date}/{enrollment}-DEV/raw_data/v6/1-1-{enrollment}_{start}.avro"


@pytest.mark.skipif(not HAVE_AVRO, reason="fastavro not installed")
class TestConversion:
    def test_one_eda_and_temp_sample_per_second_and_one_rr_per_beat(self, tmp_path):
        path = tmp_path / "f.avro"
        write_avro(path, START, 10, eda=lambda t: -0.05 if t < START + 2 else 2.0)
        samples, tz = eb.avro_to_samples(path.read_bytes())
        eda = {s["t"]: s["eda"] for s in samples if s["stream"] == "eda"}
        assert sorted(eda) == [float(START + i) for i in range(10)] and tz == -18000
        assert eda[START] == pytest.approx(-0.05) and eda[START + 5] == pytest.approx(2.0)
        rr = [s for s in samples if s["stream"] == "rr"]
        assert rr[0]["rr_ms"] == [800.0] and rr[0]["t"] == pytest.approx(START + 0.8)
        assert all(a["t"] <= b["t"] for a, b in zip(samples, samples[1:]))

    def test_samples_are_valid_chap_input(self, tmp_path):
        path = tmp_path / "f.avro"
        write_avro(path, START, 120)
        samples, _ = eb.avro_to_samples(path.read_bytes())
        result = engine().ingest("E-1", samples, mode="batch", source="empatica")
        assert result["rejected"] == 0 and result["windows"]
        assert result["windows"][-1]["models"]["fatigue"]["status"] in ("warming_up", "ok")


@pytest.mark.skipif(not HAVE_AVRO, reason="fastavro not installed")
class TestRun:
    def test_files_go_to_chap_once_in_batch_mode_under_an_anonymous_id(self, tmp_path):
        source = eb.LocalSource(tmp_path)
        write_avro(tmp_path / key_for("11", START), START, 600, temp=33.0)
        write_avro(tmp_path / key_for("12", START), START, 60)
        e = engine()
        sent = []

        def send(pid, samples, mode):
            sent.append((pid, mode))
            return e.ingest(pid, samples, mode=mode, source="empatica")

        state = {"done": []}
        results = eb.run(source, ["2023-11-14"], send, participant="11", state=state, quiet=True)
        assert len(results) == 1 and results[0]["windows"] > 50
        pid = eb.anonymous_id("11")
        assert pid.startswith("E-") and pid != "E-11"
        assert {p for p, _ in sent} == {pid} and {m for _, m in sent} == {"batch"}
        assert eb.run(source, ["2023-11-14"], send, participant="11", state=state, quiet=True) == []
        assert all(a["status"] == "not_delivered" for a in e.store.alerts(pid))

    def test_explicit_id_and_time_window(self, tmp_path):
        source = eb.LocalSource(tmp_path)
        write_avro(tmp_path / key_for("11", START), START, 300)
        got = []
        eb.run(source, ["2023-11-14"], lambda pid, s, m: got.append((pid, s)) or {"windows": []},
               participant="11", pid="W11", since=START + 100, until=START + 200, quiet=True)
        times = [s["t"] for _, batch in got for s in batch if s["stream"] != "wear"]
        assert {p for p, _ in got} == {"W11"} and min(times) >= START + 100 and max(times) <= START + 200

    def test_cold_skin_means_not_worn(self, tmp_path):
        source = eb.LocalSource(tmp_path)
        write_avro(tmp_path / key_for("11", START), START, 180, temp=22.0)
        got = []
        eb.run(source, ["2023-11-14"], lambda pid, s, m: got.extend(s) or {"windows": []}, participant="11", quiet=True)
        wear = [s for s in got if s["stream"] == "wear"]
        assert wear and not any(s["worn"] for s in wear)


def test_listing_names_the_command_with_an_anonymous_id(tmp_path):
    if not HAVE_AVRO:
        pytest.skip("fastavro not installed")
    write_avro(tmp_path / key_for("11", START), START, 10)
    text = eb.list_recordings(eb.LocalSource(tmp_path), ["2023-11-14"], explicit_dates=True, now=START + 3600)
    assert "11: 1 raw Avro" in text and f"--as {eb.anonymous_id('11')}" in text and "--date 2023-11-14" in text
    assert "no enrollment named 99" in eb.explain_empty(eb.LocalSource(tmp_path), ["2023-11-14"], "99")


def test_sender_only_talks_https_or_to_this_computer():
    eb.Sender("http://127.0.0.1:8000")
    eb.Sender("https://chap.example.org")
    with pytest.raises(ValueError):
        eb.Sender("http://chap.example.org")


def test_replay_retimes_to_now_and_keeps_spacing():
    replay = eb.Replay(1000)
    samples = [{"stream": "eda", "t": float(START + i), "eda": 1.0} for i in range(5)]
    batches = list(replay.batches(samples))
    times = [s["t"] for b in batches for s in b]
    assert len(batches) == 5 and abs(times[0] - time.time()) < 5
    assert [round(b - a, 3) for a, b in zip(times, times[1:])] == [1.0] * 4
