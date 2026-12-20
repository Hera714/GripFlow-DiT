"""Verify the portable manifests, unique split keys, score receipts and pair tables."""
import json
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from controls import measure, scores
from score.data import MANIFESTS, manifest, observation, reference, require, sha
from score.metrics import Bootstrap
from score.tracker import Tracker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(path):
    return json.loads(path.read_bytes())


def check_receipt(split, folder, samples):
    record = read(folder/"receipt.json")
    generated = read(folder/"prediction.json")
    require(record["split"] == generated["split"] == split, "Mismatched split")
    require(record["manifest"] == sha(HERE/split/"manifest.json"), "Mismatched manifest")
    require(record["predictions"] == {r["file"]:r["sha256"] for r in generated["files"]},
            "Unexpected prediction digests")
    require(sorted(record["predictions"]) == [r["file"] for r in samples], "Incomplete prediction set")
    for base, category in [(folder,"reports"), (HERE,"code")]:
        for name, expected in record[category].items():
            require(sha(base/name) == expected, f"Changed {category} file {name}")
    if generated["mode"] != "matched":
        require(generated["decoder_sha256"] == sha(ROOT/"runs/53024/vae.pt"), "Change in control decoder")
        require(generated["weights"][0] == sha(ROOT/"runs/53020/vae.pt"), "Change in control VAE")
        require(generated["flow_sha256"] == sha(ROOT/"runs"/str(generated["flow"])/"flow.pt"), "Wrong flow")
        encoder = "none" if generated["mode"] == "none" else "full"
        require(generated["weights"][1] == sha(ROOT/"runs/53019"/encoder/"action.pt"), "Wrong action encoder")
        require([item["input_sha256"] for item in generated["files"]] == [item["input"] for item in samples],
                "Mismatched input checksum")


def main():
    seen = {field:set() for field in ("seed","source","x0","actions","initial")}
    for name, digest in read(ROOT/"selection.json")["sha256"].items():
        require(sha(ROOT/name) == digest, "Invalid release weight " + name)
    for split in MANIFESTS:
        path = HERE/split
        doc = manifest(path)
        Tracker(doc["tracker"])
        rows = doc["samples"]
        boot = Bootstrap(len(rows))
        for item in rows:
            observation(path/"inputs"/item["file"], item)
            reference(path/"references"/item["file"], item)
            for key, used in seen.items():
                require(item[key] not in used, "Reused " + key)
                used.add(item[key])
        folder = ROOT/"results"/split
        check_receipt(split, folder, rows)
        matched = measure(folder, "matched", rows)
        current = scores(boot, matched)
        summary = read(folder/"summary.json")["pairs"]["return"]
        for key, group, field in [("rgb","all","accuracy"), ("both","all","both"),
                                  ("joint","changed","joint"), ("changed","changed","exact"),
                                  ("all","all","exact"), ("false_change","same","false_change")]:
            require(current[key] == summary[group][field], f"Summary mismatch for {key}")
        if split != "dev":
            controls = ROOT/"results/ablations"
            audit = read(controls/"actions"/split/"controls.json")
            for mode in ("matched","swapped","shuffle","none"):
                source = folder if mode in ("matched","swapped") else controls/mode/split
                if source != folder:
                    check_receipt(split, source, rows)
                values = measure(source, mode, rows)
                require(scores(boot, values) == audit["metrics"][mode], "Control mismatch " + mode)
                if mode != "matched":
                    require(scores(boot, values, matched) == audit["delta_vs_matched"][mode],
                            "Paired difference mismatch " + mode)
        print(f"{split}: {len(rows)} starts, RGB {current['rgb']['points']:g}/{current['rgb']['n']}")
    print("All input/reference checks, model digests, reports and action contrasts verified.")


if __name__ == "__main__":
    main()
