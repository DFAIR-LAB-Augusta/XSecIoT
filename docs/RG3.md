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

The five-seed Study A command (seeds 17 42 67 92 117, primary model) is:

```
make study-a-rg3
```

It runs `uv run python -m firce.experiments --preset rg3 --seeds 17 42 67 92 117 --modelVariant feedforward --useMLP --ceType ice --out datasets/RG3_derived/results` and takes about 35 minutes. For a single-seed pipeline check, run that command with `--seeds 0`.

Study A maps calibration to `val` and `known_eval` + `heldout_eval` to the stream; the manifest decides the split, so the seed does not change it. Run directories land under `datasets/RG3_derived/results/rg3/`, with `summary.csv` and `config.json`. `config.json` carries `peak_rss_kb`, `provisional`, `provisional_sessions` and the loader report.

The run logs `peak RSS <n> kB` on stderr at the end (the same value is `peak_rss_kb` in `config.json`).

`provisional: true` means at least one session sits in a split only for the interim (today, known-train-05 as calibration). Results stay provisional while known-train-05 is the calibration session. Such a run is a pipeline check: its numbers are not reportable. Only a run with `provisional: false`, after the known-calib-01 switch in section 2, can be reported.

## 6. Study A outputs

`summary.csv` has one row per rule, `target_fa` and `fa_mode`; `seed_<k>/metrics.json` has the same rows per seed, with the per-class dictionaries that `summary.csv` leaves out.

**Rules.** Five rules are evaluated: `confidence`, `conformal`, `combined`, `margin` and `entropy`. `margin` flags a flow when top-1 minus top-2 probability is below tau. `entropy` flags a flow when normalised entropy (H / ln K, so in [0, 1]) is above tau. Both ignore alpha, which is stored as 0.0.

**False-alert matching modes.** Every rule and target is evaluated in three `fa_mode` values, each written as its own row:

- `pooled`: the flag rate over all calibration rows never exceeds the target.
- `class_balanced`: the unweighted mean of the per-class flag rates is at most the target.
- `per_class`: the worst per-class flag rate is at most the target.

**Headline mode.** `pooled` is the Study A headline FA mode, with `class_balanced` and `per_class` reported alongside. `per_class` is not the headline because its supported recall is close to zero. (`BC_FA_MODE` in the driver selects `per_class` only for `config.json` `fa_excluded_classes` and for the Study B/C row; it does not set the Study A headline, and `change_point_source` comes from the loaded GT windows.) `val_fa` is the pooled calibration flag rate in every mode, so under `class_balanced` it can exceed the target while the unweighted class-mean rate stays at or below it. Every RG3 number is provisional while known-train-05 is the calibration session.

The class-aware modes pick one shared tau/alpha, not one per class. Only classes with at least ceil(1/target) calibration rows constrain it, so at a target of 0.01 a class needs 100 rows. The classes below that floor are excluded; `fa_excluded_classes` lists them on each row, and `config.json` `fa_excluded_classes` lists them per seed and target, taken from the `per_class` rows (`BC_FA_MODE`), not from the headline mode. When no class reaches the floor, the row falls back to the pooled threshold. `val_fa_by_class` and `stream_known_fa_by_class` give the per-class false-alert rates for checking the match.

**Unknown recall and provenance.** The loader adds a `provenance` column: `supported` for flows labelled directly, and `quarantine:<disposition>` (for example `quarantine:no_service`) for attempt rows relabelled to their attack class (section 3). The column is not given to the model as a feature. The held-out stream is mostly `quarantine:no_service` rows, so recall is split:

- `unknown_recall_macro` is the headline: the macro mean of per-class recall over `supported` held-out rows. `unknown_recall_by_class` holds the per-class values and `unknown_recall_supported` the pooled recall over supported rows.
- `unknown_recall_macro_all` and `unknown_recall_by_class_all` use all held-out rows regardless of provenance.
- `unknown_recall_by_provenance` gives recall and row count per class and provenance.
- `recall_basis` is `supported`, or `all` when the stream carries no provenance column; in that case the headline equals the all-rows value.

**GT-driven attack sessions.** When the loaded sessions have ground-truth attempt logs, sessions come from them, not from bursts of held-out flows. Each held-out GT attempt is one attack session: the device's flows in [start_unix - lookback, end_unix], with change point = `start_unix`, and its class kept as `label`. Stable windows on a device must not overlap any GT attempt of that device, whatever its class. Without GT logs the sessions fall back to bursts of held-out flows with the change point at the first one. `config.json` `change_point_source` records `gt_log` or `first_flow` per seed, keyed by seed like `val_strategy`.

- `n_attack_sessions` counts attack sessions and `n_detected` those with an alert at or after the change point.
- `n_attack_sessions_without_flows` counts attack sessions with no flow at or after the change point; they can never be detected.
- `detected_by_class` maps each class to `sessions` and `detected` counts (GT sessions only).
- `median_delay_s`, `median_delay_flows` and `stable_fa_rate` are the delay and stable-window false-alert metrics.

**Loader report.** For each session tag with held-out GT attempts the report adds `gt_attempts` (held-out GT attempts per session tag) and `unmatched_gt` (per tag and device, attempts whose device has no flow in that session, usually a device-name mismatch). They appear as `held-out GT attempts in <tag>` and `unmatched GT in <tag>` lines in the report text.

**Between-seed and between-session spread.** `<m>_std` in `summary.csv` is the between-seed std. `<m>_session_std` is the std across held-out sessions of each session's seed-mean; it is empty when `n_sessions` = 1 (today there is one held-out session). `n_sessions` counts the held-out sessions behind each row. The session columns exist for the `rg3` preset only.

**`per_session.csv`.** The `rg3` preset also writes `per_session.csv` in the run directory, with the columns `seed`, `session_id`, `rule`, `target_fa`, `fa_mode` and `n_flows`, plus the stream-derived metrics for that session. There is one row per seed, held-out session, rule, target_fa and fa_mode. Per-session values cover stream-derived metrics only; calibration metrics such as `val_fa` are not split by session. Thresholds are calibrated once per seed and shared across sessions. The file is not written when the run has no sessions, and the `dfair` preset does not write it.

## 7. Study B outputs

```
make study-b-rg3
```

runs `uv run python -m firce.experiments --preset rg3 --seeds 17 --modelVariant feedforward --useMLP --ceType ice --studyB --studyBExplainer both --out datasets/RG3_derived/results` (SHAP and LIME, one seed, primary model). Its runtime has not been measured. Study A runs in every driver invocation, so this target also writes the Study A outputs of section 6 for seed 17.

**Layout.** `seed_<k>/study_b.json` is keyed explainer -> group -> metrics: `shap` and/or `lime` (`--studyBExplainer shap|lime|both`, default `shap`), each with `known` and `unknown`. Each group holds `latency_mean_seconds`, `latency_p50_seconds`, `latency_p95_seconds`, `latency_max_seconds`, `attribution_consistency_overall`, `attribution_consistency_by_class`, `faithfulness_mean_diff`, `faithfulness_fraction`, `faithfulness_n_ties`, `faithfulness_n`, `faithfulness_k` and `n_explained`.

**Groups.** The flags come from the Study B/C row: the `combined` rule at the 0.05 target in `per_class` mode. `known` is a seeded uniform sample of the unflagged stream flows; `unknown` is the flagged flows. Each group explains at most n flows, with n = `--studyBSamples` (default 50). When nothing is flagged, `unknown` is empty: `n_explained` is 0, the latency, consistency and faithfulness metrics are null (`faithfulness_n_ties` and `faithfulness_n` are 0) and the by-class mapping is empty.

**Faithfulness.** For each explained flow, the top-k features by absolute attribution and the k features with the lowest absolute attribution are each set in turn to the background median, and d is the absolute change in the predicted-class probability. A flow counts as faithful when d for the top set is strictly greater than d for the low set. `faithfulness_fraction` is the share of faithful flows, `faithfulness_mean_diff` the mean of d_top - d_low, and ties (d_top equal to d_low, for example both 0) are not faithful and are counted in `faithfulness_n_ties`. k = min(5, n_features // 2), recorded as `faithfulness_k`.

**Latency.** The latency fields time the explainer call only, not the faithfulness predict calls.

**Study C.** `study_c.jsonl` reports on the SHAP `unknown`-group explanations, whichever explainer flag is set; it is empty when nothing is flagged.

Like Study A, these numbers are provisional while known-train-05 is the calibration session.

## 8. Study C scoring

```
make study-c-rg3
```

runs `uv run python -m firce.experiments --preset rg3 --seeds 17 --modelVariant feedforward --useMLP --ceType ice --studyB --studyBExplainer both --studyC --out datasets/RG3_derived/results`, the study-b-rg3 command plus `--studyC`. It also writes the Study A and Study B outputs for seed 17.

**Claims.** Each report about a flagged flow is read for three claim fields: class, device and timing. Protocol is not a claim field. Each field gets one outcome: `correct`, `incorrect`, `unsupported` or `not_claimed` (the report does not say).

**Truth sources.** Class is checked against the flow's own label and device against the flow's own device field. Timing is correct only when the claimed time lies inside the inclusive range `[start_unix, end_unix]` (no lookback) of the ground-truth attack attempt that matches the flow's session tag and device. A timing claim for a flow that matches no attempt (normal traffic) is `unsupported`.

**Naming numbers.** Two further checks score how the report names the flow: `novelty_call` (does the suggested label say unknown, compared with whether the flow's class is unseen) and `nearest_class` (is the named nearest class right). Each is true, false or null when the report makes no such claim.

**Outputs.** Each row of `seed_<k>/study_c.jsonl` gains a `scores` key holding the result for each report type: `template`, and `llm`, a map keyed by arm (`<model>:<strategy>`), or null when no LLM arm ran. `seed_<k>/study_c_summary.json` has a `template` entry with `n_rows`, `n_attempt_matched`, the `cls`, `device` and `timing` counts of each outcome, `novelty_call_accuracy` and `nearest_class_accuracy` (means over rows where the check applies). Its `llm` entry is null without arms, otherwise a map keyed `<model>:<strategy>` whose values hold the same statistics plus `n_parsed` (reports that parsed and passed schema validation) and `paths` (how many reports took each generation path: `outlines`, `fallback` or `unparsed`). `n_attempt_matched` is the number of rows matched to a ground-truth attempt; a value of 0 means no row had a matching attempt: without ground-truth attack logs timing is not scored, and with them every timing claim scores `unsupported`.

**dfair.** The dfair preset has labels but no attack logs, so timing is null (not scored) and the summary's timing is null; class, device and novelty are still scored.

**LLM reports.** Each arm is scored only when present; otherwise `llm` is null. Section 9 describes how the arms are built. Each finished arm is written to `seed_<k>/study_c_llm/<model>__<strategy>.jsonl`, and `config.json` records the arms as `llm_arms` (arm, model, hub id, revision, dtype and strategy). `--runId <id>` reuses the run directory `<out>/rg3/<id>` instead of making a new one; a model with no unfinished arm is not loaded and an arm whose file exists is skipped, so an interrupted run resumes where it stopped.

```
make study-c-llm-rg3
```

adds `--noveltyLlmModels phi4-mini olmo2-7b granite33-8b llama31-8b --noveltyPromptStrategies zero_shot few_shot cot` to the study-c-rg3 command (`SEEDS` and `RUN_ID` are overridable). It is a real-model run, so it runs on Slurm through `scripts/slurm/submit.sh study-c-llm`; see `scripts/README.md`.

## 9. Study C LLM reports

**Prompt inputs.** The prompt gives the model only the flow's top predicted class, the top-5 SHAP contributions (feature name and signed value), the max softmax, tau and alpha, and the model's known-class list (the classes it was trained on, never the held-out names).

**Withheld.** Device, time, IP and payload are never in the prompt. This is the governance note in `llm_reporting`: only flow-level numeric features and novelty-signal scalars reach a model, so no identifying or raw event data leaves the pipeline. The consequence is by design: a report cannot name a device or a time, so those claims score `not_claimed`. The LLM arms are compared with the template on class, novelty call and nearest class.

**Fields asked for.** The model returns one JSON object with `summary` (one sentence), `suggested_label` (a short phrase), `nearest_class` (one of the known classes) and `novelty_call` (`known` or `unknown`). The `cot` strategy also asks for `reasoning`, written first. Generation is grammar-constrained through outlines, so `nearest_class` and `novelty_call` cannot leave their vocabularies. If outlines fails, the same prompt is generated plainly, the first JSON object is validated against the same schema, and a report that still fails is kept as raw text and marked unparsed.

**Rendering.** The validated JSON is rendered to text lines (`Nearest class:`, `Novelty call:`, `suggested_label:`, `Summary:`, and `Reasoning:` for cot). When the call is `unknown` the suggested label leads with "Unknown", so the #211 claim extractor reads the novelty call and nearest class from the same text as for the template.

**Checkpoints.** Four instruct models are pinned in `configs/llm/models.toml`, each by hub id and full commit SHA:

| Name | Hub id | Licence | Pinned SHA (first 8) |
| --- | --- | --- | --- |
| `phi4-mini` | `microsoft/Phi-4-mini-instruct` | MIT | `cfbefacb` |
| `olmo2-7b` | `allenai/OLMo-2-1124-7B-Instruct` | Apache-2.0 | `470b1fba` |
| `granite33-8b` | `ibm-granite/granite-3.3-8b-instruct` | Apache-2.0 | `51dd4bc2` |
| `llama31-8b` | `meta-llama/Llama-3.1-8B-Instruct` | Llama 3.1 | `0e9e39f2` |

**US origin.** Only US-origin checkpoints are used, because the university may not allow models from other origins. A change of checkpoints is a change to the manifest, not to code.

**Offline loading.** Weights are loaded from a local directory (`models/<name>`, or under `FIRCE_LLM_MODEL_ROOT`) with `local_files_only` and `HF_HUB_OFFLINE=1`, and `trust_remote_code` is off, so a run never reaches the network and never executes code from a model repository. Each model must load with the library's own architectures.

**Pre-fetch.** On a node with network access, run `uv run python -m firce.novelty.llm_models fetch phi4-mini olmo2-7b granite33-8b llama31-8b`. The fetch downloads each model at its pinned revision.

**Llama licence.** The Llama 3.1 weights are gated: the Hugging Face account behind `HF_TOKEN` must have accepted the Llama licence before the fetch. Whoever publishes results that use the model must carry the attribution "Built with Llama"; the code does not write it.

**Prompt delivery.** The prompt is wrapped with the tokenizer's chat template (`apply_chat_template`, generation prompt added) when the tokenizer has one, before it is sent, and models run in bf16.

**Strategies.** `zero_shot` gives the instruction alone. `few_shot` adds two worked examples whose answers match their inputs. `cot` asks for a short `reasoning` field before the other fields. The final comparison runs all three strategies for all four models, one arm for each pair.

**Seeds.** The per-seed summaries are combined with `uv run python -m firce.experiments.aggregate_study_c`, which compares each arm with the template across seeds.
