"""Re-execute commands from the training split and qualify demos by physical success."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .dataset import read_dataset, write_dataset
from .replay import collect, replay_contract, write_row


def recordings(run, directory):
    import pyarrow.parquet as pq

    train = Path(run) / "dataset/train"
    columns = ["episode_index", "source_file", "data/chunk_index", "data/file_index", "dataset_from_index",
               "dataset_to_index"]
    records = []
    for row in pq.read_table(train / "meta/episodes", columns=columns).to_pylist():
        index, file = row["data/chunk_index"], row["data/file_index"]
        source = Path(directory) / Path(row["source_file"]).parent / "auto_grasp.json"
        meta = json.loads(source.read_text())
        record = {k: meta[k] for k in ("initial_box_xyzw", "initial_base_xyzw", "docked_base_xyzw",
                                      "docking_standoff_m")}
        records.append(dict(record=record, episode=row["episode_index"],
                            path=train/f"data/chunk-{index:03d}/file-{file:03d}.parquet",
                            length=row["dataset_to_index"] - row["dataset_from_index"]))
    # Interleave left/right, short/long stand-offs before calibration.
    ordered = sorted(records, key=lambda r: r["record"]["initial_box_xyzw"][0])
    split = np.argmax(np.diff([r["record"]["initial_box_xyzw"][0] for r in ordered]))+1
    for slot, side in enumerate((ordered[:split], ordered[split:])):
        for i, item in enumerate(sorted(side, key=lambda r: r["record"]["docking_standoff_m"])):
            item.update(slot=slot, rank=i/len(side))
    records.sort(key=lambda r: (r["rank"] % (1/6), r["slot"]))
    return records


def replay(env, items, offset, deploy, out):
    import pyarrow.parquet as pq

    n = env.num_envs
    chunk = deploy["client"]["execute_steps"]
    budget = deploy["client"]["max_steps"]
    out.mkdir(exist_ok=True, parents=True)
    summaries = []
    for i in range(0, len(items), n):
        group = items[i:i+n]
        starts, commands, states = [], [], []
        for item in group + [group[-1]]*(n-len(group)):
            table = pq.read_table(item["path"], columns=["action", "observation.state", "episode_index", "source.step"],
                                  filters=[("episode_index", "=", item["episode"])])
            if len(table) != item["length"] or not np.all(np.diff(table["source.step"].to_numpy()) == 4):
                raise ValueError(f"Invalid 30 Hz trajectory {item['episode']}")
            starts.append(dict(stage="normal", record=item["record"], seed=item["episode"]))
            command = np.array(table["action"].to_pylist(), np.float32)[offset:]
            commands.append(np.pad(command, ((0, budget-len(command)), (0, 0)), mode="edge"))
            states.append(np.array(table["observation.state"].to_pylist(), np.float32))
        commands = np.stack(commands)
        rows, data = collect(env, starts, lambda obs, k, cmd=commands: cmd[:, k*chunk:(k+1)*chunk], budget//chunk)
        m = len(group)
        for item, row, sample, state in zip(group, rows[:m], data[:m], states[:m], strict=True):
            mm, angle = row["dock_error"]
            matched = mm <= 3 and angle <= .5
            ref = state[::chunk][:len(sample["states"])]
            error = np.abs(sample["states"].numpy()[:len(ref)] - ref).mean()
            row.update(episode=item["episode"], slot=item["slot"], offset=offset, matched=matched,
                       joint_mae=float(error), qualified=bool(matched and row["success"]))
            summaries.append(row)
            write_row(out/"episodes.jsonl", row)
            print("DEMO", offset, item["episode"], row["reason"], "dock mm/deg", np.round([mm, angle], 3),
                  "grip", row["scores"]["grip"], "closest mm", round(row["closest"]*1000, 2), flush=True)
            if row["qualified"]:
                torch.save(sample, out/f"episode-{item['episode']:06d}.pt")
    return summaries


def prepare(env, settings, deploy, directory, limit=None):
    cfg = settings["demonstrations"]
    items = recordings(deploy["policy"]["run_dir"], cfg["recordings"])
    calibration = cfg["calibration"]
    if calibration < 1 or calibration > len(items) or (limit is not None and limit < calibration):
        raise ValueError("Need the complete calibration set")
    with TemporaryDirectory(dir=directory.parent) as tmp:
        _prepare(env, settings, deploy, directory, limit, items, calibration, Path(tmp))


def _prepare(env, settings, deploy, directory, limit, items, calibration, temp):
    results = [replay(env, items[:calibration], offset, deploy, temp/str(offset)) for offset in (0, 1)]

    def score(offset):
        rows = results[offset]
        return (sum(r["matched"] and r["scores"]["grip"] > 0 for r in rows),
                sum(r["qualified"] for r in rows), -np.mean([r["joint_mae"] for r in rows]), offset)

    offset = max((0, 1), key=score)
    grips, successes, _, _ = score(offset)
    print("CALIBRATION", score(0), score(1), "selected", offset, flush=True)
    if grips < .75*calibration or successes < .5*calibration:
        raise RuntimeError("Expert calibration failed. Inspect docking and control timing before training.")
    if offset != 1:
        raise ValueError("SFT actions must follow the observed frame. Check the command alignment.")
    rows = results[offset] + replay(env, items[calibration:limit], offset, deploy, temp/str(offset))
    good = [r for r in rows if r["qualified"]]

    def examples():
        for row in good:
            path = temp/str(offset)/f"episode-{row['episode']:06d}.pt"
            ep = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            n = row["steps"]
            yield (dict(row, kind="demo", obs_stride=10),
                   dict(images=ep["images"], states=ep["states"], ticks=torch.tensor([*range(0, n, 10), n]),
                        commands=ep["actions"].reshape(-1, 16)[:n], targets=ep["targets"].reshape(-1, 16)[:n]))

    write_dataset(directory, examples(), deploy["client"]["instruction"])
    manifest = dict(contract=replay_contract(settings, deploy), offset=offset, count=len(good),
                    slots=sorted({r["slot"] for r in good}), episodes=[r["episode"] for r in good])
    (directory/"meta/replay.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("DEMO_BUFFER", directory, len(good), flush=True)


def demos(cfg, deploy):
    directory = Path(cfg["demonstrations"]["directory"])
    manifest = json.loads((directory/"meta/replay.json").read_text())
    if manifest["contract"] != replay_contract(cfg, deploy) or manifest["offset"] != 1:
        raise ValueError("Demo replay or timing contract changed")
    ids = manifest["episodes"]
    if (len(set(ids)) != len(ids) or len(ids) != manifest["count"]
            or len(ids) < cfg["demonstrations"]["min_success"] or manifest["slots"] != [0, 1]):
        raise ValueError("Expected distinct successful demos covering both slots")
    selected = ((r, ep) for r, ep in read_dataset(directory) if r["kind"] == "demo")
    for i, (r, ep) in zip(ids, selected, strict=True):
        if (i != r["episode"] or not r["qualified"] or not r["matched"] or not r["success"]
                or r["reason"] != "success" or r["offset"] != 1):
            raise ValueError(f"Unverified or misaligned demo {i}")
        yield i, True, r["steps"], ep
