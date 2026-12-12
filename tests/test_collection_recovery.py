# SPDX-License-Identifier: Apache-2.0
"""Stopped sessions only. The reader and merger stand in for video I/O."""
import json

import pytest

from sim import collection_recovery as recovery


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def source(index, digest):
    return {
        "episode_index": index, "source": f"source_{index:03d}",
        "source_episode_index": 0, "source_sha256": digest,
    }


@pytest.fixture
def recording(tmp_path, monkeypatch):
    def inspect(path):
        return {"info": json.loads((path / "meta/info.json").read_text()), "digest": path.parent.name * 10}

    def merge(inputs, destination):
        info = {"total_episodes": len(inputs), "total_frames": sum(inspect(p)["info"]["total_frames"] for p in inputs)}
        write(destination / "meta/info.json", info)
        write(destination / "meta/source_episodes.json", [source(i, inspect(p)["digest"]) for i, p in enumerate(inputs)])

    monkeypatch.setattr(recovery, "_vendor_api", lambda: (None, None, inspect, merge))
    for attempt in [2, 1, 3]:
        folder = tmp_path / f"report/attempts/{attempt:06d}"
        write(folder / "raw/meta/info.json", {"total_episodes": 1, "total_frames": 3})
        write(folder / "write_intent.json", {"keep": True, "row": {"attempt_id": attempt, "frames": 3}})
        if attempt != 2:  # No result if the collector exited between finalization and reporting.
            write(folder / "result.json", {"saved": True, "frames": 3, "attempt_id": attempt,
                                           "write_status": "complete", "discarded": attempt == 3})
    return tmp_path


def test_rebuild_keeps_source_order_and_respects_discard(recording):
    result = recovery.recover_session(recording)
    assert result["status"] == "complete"
    assert result["retained_count"] == 2
    assert result["paths"]["interrupted"] == []
    assert result["training_eligible"] is False
    proof = json.loads((recording / result["output_dir"] / "completed_provenance.json").read_text())
    assert [entry["attempt_id"] for entry in proof["sources"]] == [1, 2]
    assert recovery.recover_session(recording) == result
    assert len(list((recording / "recovered").iterdir())) == 1


def test_reuse_matching_batch(recording):
    dataset = recording / "dataset"
    write(dataset / "meta/info.json", {"total_episodes": 2, "total_frames": 6})
    write(dataset / "meta/source_episodes.json", [source(i, f"{i + 1:06d}" * 10) for i in range(2)])
    result = recovery.recover_session(recording)
    assert result["status"] == "complete"
    assert result["paths"]["completed"] == str(dataset)
    assert not (recording / "recovered").exists()


@pytest.mark.parametrize("ids", [(2, 1), (1, 1), (1, 3), ()])
def test_equal_counts_do_not_prove_source_identity(recording, ids):
    dataset = recording / "dataset"
    write(dataset / "meta/info.json", {"total_episodes": 2, "total_frames": 6})
    manifest = dataset / "meta/source_episodes.json"
    rows = [source(i, f"{attempt:06d}" * 10) for i, attempt in enumerate(ids)]
    if ids:
        write(manifest, rows)
    result = recovery.recover_session(recording)
    assert result["status"] == "error"
    assert result["paths"]["original_completed"] == str(dataset)
    assert result["paths"]["completed"] != str(dataset)
    assert result["retained_count"] == 2
    if ids:
        assert json.loads(manifest.read_text()) == rows
    else:
        assert not manifest.exists()
    assert (recording / result["paths"]["completed"] / "meta/info.json").is_file()


def test_mismatch_in_new_output_is_not_advertised(recording, monkeypatch):
    candidates, recover, inspect, merge = recovery._vendor_api()

    def wrong(inputs, dst):
        merge(inputs[::-1], dst)

    monkeypatch.setattr(recovery, "_vendor_api", lambda: (candidates, recover, inspect, wrong))
    result = recovery.recover_session(recording)
    assert result["status"] == "error"
    assert result["paths"]["completed"] is None
    assert result["errors"]


def test_real_writer_and_reversed_merge_preserve_original(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("av")
    pytest.importorskip("pyarrow")
    from lerobot_tactile_ext.merge import inspect_recording, merge_recordings
    from lerobot_tactile_ext.writer import LeRobotTactileWriter

    originals = []
    for index in [1, 2]:
        folder = tmp_path / f"report/attempts/{index:06d}"
        raw = folder / "raw"
        writer = LeRobotTactileWriter(raw, 20, {"action": {"dtype": "float32", "shape": (2,)}}, "trial")
        for frame in range(3):
            writer.add_frame({"action": np.array([index, frame], dtype=np.float32)})
        writer.save_episode()
        writer.finalize()
        write(folder / "result.json", {"saved": True, "write_status": "complete", "frames": 3})
        originals.append(raw)
    old = tmp_path / "dataset"
    merge_recordings(originals[::-1], old)
    previous = inspect_recording(old)
    result = recovery.recover_session(tmp_path)
    assert result["status"] == "error"
    assert len(result["errors"]) == 1
    assert result["errors"][0]["source"] == "dataset"
    assert result["paths"]["original_completed"] == str(old)
    assert inspect_recording(old)["digest"] == previous["digest"]
    new = inspect_recording(tmp_path / result["paths"]["completed"])
    assert new["table"]["action"].to_pylist() == [[i, j] for i in (1, 2) for j in range(3)]


def test_only_discarded_sources_cannot_validate_an_old_batch(recording):
    dataset = recording / "dataset"
    write(dataset / "meta/info.json", {"total_episodes": 1, "total_frames": 3})
    for folder in (recording / "report/attempts").iterdir():
        write(folder / "result.json", {"status": "discarded"})
    result = recovery.recover_session(recording)
    assert result["status"] == "error"
    assert result["retained_count"] == 0
    assert result["paths"]["original_completed"] == str(dataset)
    assert result["paths"]["completed"] is None
    assert not (recording / "recovered").exists()
