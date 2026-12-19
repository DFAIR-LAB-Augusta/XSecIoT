# RG3 dataset and the `rg3` preset

RG3 is the third data collection (Direction 3): passive flow captures of 12 IoT devices on VLAN 30 (192.168.30.0/24) with scripted attacks launched from one attacker host. The data lives under `datasets/RG3/`, which is git-ignored, so this page describes it for readers who do not have the data. The dataset's own guide, `datasets/RG3/RG3_DATASET_GUIDE.md`, is the authoritative source and is only read, never copied here.

`scripts/capex_labeling.py` is legacy and must not be used on RG3.

## 1. Layout

```
datasets/RG3/
  sessions/<passive-folder>/flows/   one *_flow.csv (82 columns) and sha256.json
  review/<timestamp>-<tag>[-rN]/     flow_labels.csv and summary.json per review
  active/                            attack-side records
datasets/RG3_derived/                derived outputs, including results/
```

- `sessions/` holds the passive captures. Each session folder has exactly one `*_flow.csv`; `sha256.json` records its hash.
- `review/` holds the labelling reviews. `flow_labels.csv` has one row per flow row (same order) with `proposed_label` and `attempt_key`; `summary.json` records the hash of the flow CSV the review labelled.
- `active/` holds the attacker-side records of each attack attempt.
- Everything under `datasets/RG3/` is read-only. The loader never writes there. Derived outputs go to `datasets/RG3_derived/` (both directories are git-ignored).

## 2. Session manifest

`configs/rg3/sessions.toml` is the only list of sessions the loader reads; nothing is globbed. Top level: `schema = 1` and `data_root`. Each `[[session]]` has:

| field | meaning |
| --- | --- |
| `tag` | session name, e.g. `known-train-03`; also the `session_id` column |
| `split` | `train`, `calibration`, `known_eval`, `heldout_eval` or `pending` |
| `passive` | folder under `sessions/` |
| `review` | review folder under `review/`; required unless `split = "pending"` |
| `provisional` | true when the split assignment is interim; default false |
| `note` | free text |

Current assignment: known-train-03 and -04 are `train`; known-train-05 is `calibration` and `provisional`; heldout-eval-01 is `heldout_eval`. known-train-03 uses the `-r2` review and lacks SSDP_Reflection.

**Excluded.** The `[excluded] names` list holds the 1 h interrupted session (`20261203T015556Z-short-zxbfXTc8`), `known-train-01`, `known-train-02` (both quarantined for collection problems), and the pattern `*-smoke-*` (smoke checks). Names are matched with `fnmatch` against both tag and passive folder; listing an excluded name as a session is a manifest error.

**Pending.** known-eval-01 has `split = "pending"` because its review does not exist yet. Pending sessions are not loaded; they are listed in the loader report. Until it is reviewed and assigned `known_eval`, the stream's only known class is Benign, so closed-world macro-F1 is Benign-only.

**Newest-review rule.** For each session the manifest names one review. The loader finds the newest folder matching `<UTC timestamp>-<tag>` or `<UTC timestamp>-<tag>-rN` and refuses to load if the manifest names a different one. A newer review therefore forces a deliberate manifest edit.

**Hash check.** The review's `summary.json` `inputs.flow_csv.sha256` must equal the `csv` hash in the session's `sha256.json`. A mismatch, a row-count mismatch, or any key column (`src_ip`, `src_port`, `dst_ip`, `dst_port`, `protocol`, `timestamp`) differing between the flow CSV and `flow_labels.csv` stops the load.

**Switching calibration to known-calib-01** (capture ends about 23:30 UTC 2026-12-19; ready after about 20 minutes of processing, about 23:50 UTC):

1. Add a `[[session]]` for `known-calib-01` with `split = "calibration"`, its `passive` folder and its `review` folder (no `provisional`).
2. Change known-train-05 to `split = "train"` and drop `provisional = true`, so train is 03 + 04 + 05.
3. Retrain: rerun the preset (section 5). Results from before the change are not comparable.

## 3. Class policy

- `background` becomes `Benign`.
- `quarantine:*` rows take the attack class named in their `attempt_key` (`<...>:<class>:<...>`); a malformed key stops the load.
- Dropped and reported per session in the loader report: `ambiguous`, `review:*`, `unattributed_attacker`, and `Config_Tamper_*` (excluded from Direction 3, see #194).
- Any other label must be a canonical class from `firce.classes`; an unknown label stops the load.
- Sparse classes (a few flows, e.g. C2_Beacon, Exfil_Sim, Hydra_HTTP_Default_Creds) are kept.
- Classes with zero flows in the loaded sessions are reported as absent: only the two ARP classes (`ARP_Spoof_Gateway_MITM`, `ARP_Spoof_Bidirectional_MITM`), because ARP is not IP. `Hydra_Telnet_Mirai_Creds` is present in heldout-eval-01 (207 flows in the interim run) only as `quarantine:no_service` connection attempts relabelled to their attempt class; the same rule makes HTTP-type classes large (e.g. train `HTTP_Flood` is about 445k flows, mostly unanswered attempts against devices without HTTP).
- Held-out classes (`HULK_HTTP_Flood`, `Banner_Grab_HTTP`, `Hydra_Telnet_Mirai_Creds`, `HTTP_Fuzz`, `C2_DNS_Beacon`, `DNS_Tunnel_Exfil`, `MDNS_Reflection`, `ARP_Spoof_Bidirectional_MITM`) are refused in train and calibration sessions: finding one stops the load.
- Only the 82 flow-CSV columns plus `Label`, `device_id` and `session_id` reach the frame; review columns (`attempt_key`, `proposed_label`) are not carried over.

## 4. Devices

`configs/rg3/devices_vlan30.toml` maps VLAN 30 IPs to the 12 devices. Names are the CAPEX names; each entry also records `home_lab_name`, taken from `docs/devices/README.md` in the `home_lab_docs` repository. It also lists infrastructure IPs (`gateway` .1, `iot-ap` .2, `broadcast` .255, `decoy` .250) and the attacker host `hp-lap` (192.168.30.139).

`device_id` rule, per flow: the CAPEX name of the source or destination if either is a listed device; else the infrastructure id of either endpoint; else `other`. `hp-lap` is never a device, so attacker-to-external flows are `other`. The column is only a grouping key.

## 5. Running the preset

```
uv run python -m firce.experiments --preset rg3 --seeds 0 --modelVariant feedforward --useMLP --ceType ice --out datasets/RG3_derived/results
```

Study A maps calibration to `val` and `known_eval` + `heldout_eval` to the stream; the manifest decides the split, so the seed does not change it. Run directories land under `datasets/RG3_derived/results/rg3/`, with `summary.csv` and `config.json`. `config.json` carries `peak_rss_kb`, `provisional`, `provisional_sessions` and the loader report.

`provisional: true` means at least one session sits in a split only for the interim (today, known-train-05 as calibration). Such a run is a pipeline check: its numbers are not reportable. Only a run with `provisional: false`, after the known-calib-01 switch in section 2, can be reported.
