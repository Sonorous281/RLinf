# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Write RPent episode tasks from native states, seed tables, or task catalogs."""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import zipfile
from pathlib import Path

EPISODE_SUITES = ("libero_goal", "libero_spatial", "libero_object")
LIBERO_PRO_STAGE1_15_SUITES = (
    "libero_spatial",
    "libero_spatial_task",
    "libero_spatial_swap",
    "libero_spatial_lan",
    "libero_spatial_object",
    "libero_object",
    "libero_object_task",
    "libero_object_swap",
    "libero_object_lan",
    "libero_object_object",
    "libero_goal",
    "libero_goal_task",
    "libero_goal_swap",
    "libero_goal_lan",
    "libero_goal_object",
)
LIBERO_PRO_ALL_20_SUITES = (
    *LIBERO_PRO_STAGE1_15_SUITES,
    "libero_10",
    "libero_10_task",
    "libero_10_swap",
    "libero_10_lan",
    "libero_10_object",
)
_MANISKILL_BIMANUAL_ENV_IDS = frozenset(
    {"TwoRobotPickCube-v1", "TwoRobotStackCube-v1"}
)
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_ROBOPAINT_STAGE_DIRS = {"stage1": 1, "stage2": 2, "stage3": 3}


def state_digest(state) -> str:
    """Hash a native state's dtype, shape and exact values."""
    import numpy as np

    array = np.ascontiguousarray(state)
    return hashlib.sha256(
        str((array.dtype.str, array.shape)).encode() + array.tobytes()
    ).hexdigest()


def unique_states(states) -> list[dict]:
    """Keep original native state IDs, deduplicated within their task."""
    seen, result = set(), []
    for state_id, state in enumerate(states):
        digest = state_digest(state)
        if digest not in seen:
            result.append({"init_state_id": state_id, "state_sha256": digest})
            seen.add(digest)
    return result


def write_libero_tasks(args: argparse.Namespace) -> None:
    """Write the complete native training pool or a held-out evaluation split."""
    if args.libero_config_path is not None:
        os.environ["LIBERO_CONFIG_PATH"] = str(args.libero_config_path)
    if args.libero_type == "pro":
        from liberopro.liberopro import benchmark
    else:
        from libero.libero import benchmark
    rows, tasks, skipped_empty_tasks = [], [], []
    parsed_seeds = None if args.seeds == "all" else parse_seeds(args.seeds)
    for suite in args.suites:
        bench = benchmark.get_benchmark(suite)()
        for task in range(bench.n_tasks):
            language = bench.get_task(task).language
            states = bench.get_task_init_states(task)
            if len(states) == 0:
                skipped_empty_tasks.append(
                    {
                        "suite_name": suite,
                        "task_id": task,
                        "language": language,
                        "reason": "empty_init_states",
                    }
                )
                continue
            available = unique_states(states)
            selected = available
            if parsed_seeds is not None:
                if any(seed >= len(states) for seed in parsed_seeds):
                    raise ValueError(
                        f"{suite}/t{task} has only {len(states)} native states."
                    )
                selected = [
                    {"init_state_id": seed, "state_sha256": state_digest(states[seed])}
                    for seed in parsed_seeds
                ]
            tasks.append(
                {
                    "suite": suite,
                    "task": task,
                    "native_count": len(states),
                    "unique_states": available,
                }
            )
            for entry in selected:
                answer = {
                    "environment": "libero",
                    "suite": suite,
                    "task": task,
                    "seed": entry["init_state_id"],
                    "init_state_id": entry["init_state_id"],
                }
                rows.append(
                    {
                        "prompt": language,
                        "answer": json.dumps(answer, sort_keys=True),
                        "query_id": f"{suite}-t{task}-state{entry['init_state_id']}",
                    }
                )
    is_heldout_eval = parsed_seeds is not None and all(s >= 40 for s in parsed_seeds)
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {
            "libero_type": args.libero_type,
            "suites": list(args.suites),
            "tasks": tasks,
            "skipped_empty_tasks": skipped_empty_tasks,
            "seeds": args.seeds,
            "eval_is_training_pool_regression": not is_heldout_eval,
        },
        write_root_manifest=True,
    )


def write_robotwin_tasks(args: argparse.Namespace) -> None:
    """Convert the RPent task/seed table to one episode task per scene."""
    seed_table = json.loads(args.robotwin_seeds.read_text(encoding="utf-8"))
    task_config = seed_table["task_config"]
    rows = []
    for task, entries in seed_table["tasks"].items():
        for entry in entries:
            seed = entry["seed"]
            answer = {
                "environment": "robotwin",
                "task_name": task,
                "task_config": task_config,
                "seed": seed,
            }
            rows.append(
                {
                    "query_id": f"{task_config}-{task}-{seed}",
                    "prompt": entry["task_language"],
                    "answer": json.dumps(answer, sort_keys=True),
                }
            )
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {"task_config": task_config, "source": args.robotwin_seeds.name},
    )


def write_metaworld_tasks(args: argparse.Namespace) -> None:
    """Replay native MT1 indices once per task and partition them by ML45 split."""
    from metaworld import MT1
    from robots.rl.envs.metaworld import initial_scene

    seeds = list(range(50)) if args.seeds == "all" else parse_seeds(args.seeds)
    if any(seed >= 50 for seed in seeds):
        raise ValueError("MetaWorld task indices must be in [0, 49]")
    config = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "rlinf/envs/sim/metaworld/metaworld_config.json"
        ).read_text(encoding="utf-8")
    )
    descriptions = config["TASK_DESCRIPTIONS"]
    pools = {
        "mt50": sorted(descriptions),
        "ml45-train": sorted(config["ML45"]["train"]),
        "ml45-ood": sorted(config["ML45"]["test"]),
    }
    rows = {}
    for name in pools["mt50"]:
        benchmark = MT1(name, seed=0)
        rows[name] = []
        for seed in seeds:
            env, identity = initial_scene(name, seed, benchmark)
            env.close()
            task = {
                "environment": "metaworld",
                "task_name": name,
                "seed": seed,
                "init_state_id": seed,
                "task_index": seed,
            }
            rows[name].append(
                {
                    "query_id": f"metaworld-{name}-s{seed}",
                    "prompt": descriptions[name],
                    "answer": json.dumps(task, sort_keys=True),
                    "initial_state": identity,
                }
            )
    for split, names in pools.items():
        write_task_pool(
            args.output_dir,
            split,
            [row for name in names for row in rows[name]],
            {"environment": "metaworld", "seeds": seeds},
        )


def write_robolab_tasks(args: argparse.Namespace) -> None:
    """Expand the RPent RoboLab catalog into one episode task per task and seed."""
    source = args.robolab_catalog
    raw_catalog = source.read_bytes()
    catalog = json.loads(raw_catalog)
    tasks = catalog["tasks"]
    if not isinstance(tasks, dict) or not tasks or catalog["task_count"] != len(tasks):
        raise ValueError("RoboLab catalog task_count must match a nonempty task map.")
    seeds = parse_seeds(args.seeds)

    rows = []
    for task_name, entry in sorted(tasks.items()):
        instruction = entry.get("instruction") if isinstance(entry, dict) else None
        if (
            not task_name.strip()
            or not isinstance(instruction, str)
            or not instruction.strip()
        ):
            raise ValueError(
                f"RoboLab task {task_name!r} requires a name and instruction."
            )
        for seed in seeds:
            answer = {"environment": "robolab", "task_name": task_name, "seed": seed}
            rows.append(
                {
                    "query_id": f"robolab-{task_name}-seed{seed}",
                    "prompt": instruction,
                    "answer": json.dumps(answer, sort_keys=True),
                }
            )
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {
            "environment": "robolab",
            "source": source.name,
            "source_revision": catalog["source_revision"],
            "source_metadata_sha256": catalog["source_metadata_sha256"],
            "catalog_sha256": hashlib.sha256(raw_catalog).hexdigest(),
            "task_count": len(tasks),
            "seeds": seeds,
        },
    )


def write_maniskill_tasks(args: argparse.Namespace) -> None:
    """Expand the ManiSkill task descriptions over the requested seeds.

    When ``args.split == "train"``, simultaneously writes:
      - ``stage1_singlearm_train.jsonl`` (excluding bimanual TwoRobot* tasks)
      - ``train.jsonl`` (all tasks including bimanual TwoRobot*)
    """
    source = args.maniskill_catalog
    raw = source.read_bytes()
    catalog = json.loads(raw)
    tasks = catalog.get("tasks") if isinstance(catalog, dict) else None
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("ManiSkill catalog requires a nonempty tasks map.")
    seeds = parse_seeds(args.seeds)
    full_rows = []
    singlearm_rows = []
    singlearm_task_count = 0
    for name, prompt in sorted(tasks.items()):
        if not (name.strip() and isinstance(prompt, str) and prompt.strip()):
            raise ValueError(
                f"maniskill task {name!r} requires a name and instruction."
            )
        is_bimanual = name in _MANISKILL_BIMANUAL_ENV_IDS
        if not is_bimanual:
            singlearm_task_count += 1
        for seed in seeds:
            task = {"environment": "maniskill", "task_name": name, "seed": seed}
            row = {
                "query_id": f"maniskill-{name}-seed{seed}",
                "prompt": prompt,
                "answer": json.dumps(task, sort_keys=True),
            }
            full_rows.append(row)
            if not is_bimanual:
                singlearm_rows.append(row)
    catalog_sha256 = hashlib.sha256(raw).hexdigest()
    manifest = {
        "environment": "maniskill",
        "source": source.name,
        "catalog_sha256": catalog_sha256,
        "task_count": len(tasks),
        "seeds": seeds,
    }
    write_task_pool(args.output_dir, args.split, full_rows, manifest)
    if args.split == "train":
        stage1_manifest = {
            "environment": "maniskill",
            "source": source.name,
            "catalog_sha256": catalog_sha256,
            "task_count": singlearm_task_count,
            "excluded_bimanual_tasks": sorted(
                _MANISKILL_BIMANUAL_ENV_IDS & set(tasks.keys())
            ),
            "seeds": seeds,
        }
        write_task_pool(
            args.output_dir,
            "stage1_singlearm_train",
            singlearm_rows,
            stage1_manifest,
        )


def write_robodojo_tasks(args: argparse.Namespace) -> None:
    """Expand RoboDojo task names across official seeds (0..2) and layouts (0..19)."""
    source = args.robodojo_tasks
    if source.is_dir():
        task_names = sorted(p.stem for p in source.glob("*.yml") if p.stem != "_task")
    else:
        raw = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            task_names = sorted(raw.get("tasks") or raw.keys())
        elif isinstance(raw, list):
            task_names = sorted(str(x) for x in raw)
        else:
            raise ValueError(f"Unsupported RoboDojo task list format in {source}")
    if not task_names:
        raise ValueError(f"No RoboDojo tasks found in {source}")
    seeds = parse_seeds(args.seeds) if args.seeds != "all" else [0, 1, 2]
    if any(s not in (0, 1, 2) for s in seeds):
        raise ValueError(
            f"RoboDojo official layout groups require seeds in {{0, 1, 2}}, got {seeds}"
        )
    layouts = parse_seeds(args.layouts)
    if any(not (0 <= lay <= 19) for lay in layouts):
        raise ValueError(f"RoboDojo layouts must be in [0, 19], got {layouts}")
    env_cfg_type = str(args.robodojo_env_cfg_type)
    rows = []
    for task_name in task_names:
        pretty = task_name.replace("_", " ")
        for seed in seeds:
            for layout in layouts:
                answer = {
                    "environment": "robodojo",
                    "task_name": task_name,
                    "env_cfg_type": env_cfg_type,
                    "seed": seed,
                    "layout": layout,
                }
                rows.append(
                    {
                        "query_id": f"robodojo-{task_name}-s{seed}-l{layout}",
                        "prompt": f"Complete the tabletop manipulation task: {pretty}.",
                        "answer": json.dumps(answer, sort_keys=True),
                    }
                )
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {
            "environment": "robodojo",
            "env_cfg_type": env_cfg_type,
            "task_count": len(task_names),
            "seeds": seeds,
            "layouts": layouts,
        },
    )


def _robopaint_image(task: dict, path_key: str, digest_key: str) -> tuple[str, str]:
    path = task.get(path_key)
    digest = task.get(digest_key)
    if (
        not isinstance(path, str)
        or "\\" in path
        or ":" in path
        or "\0" in path
        or any(part in {"", ".", ".."} for part in path.split("/"))
    ):
        raise ValueError(f"{path_key} must be a relative POSIX path within the dataset")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise ValueError(f"{digest_key} must be a SHA-256 digest")
    return path, digest.lower()


def _robopaint_catalog_task(task: dict) -> tuple[str, dict]:
    if (
        not isinstance(task, dict)
        or task.get("environment", "robopaint") != "robopaint"
    ):
        raise ValueError("Expected a RoboPaint task object")
    metadata = {}
    for key in ("task_name", "goal", "dataset_version"):
        value = task.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty string")
        metadata[key] = value
    seed = task.get("seed", 107)
    budget = task.get("max_steps_per_attempt", 32)
    attempts = task.get("max_attempts", 1)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if (
        type(attempts) is not int
        or attempts != 1
        or type(budget) is not int
        or not 1 <= budget <= 96
    ):
        raise ValueError("RoboPaint requires one attempt with 1 to 96 native steps")
    reference, digest = _robopaint_image(task, "reference_image", "reference_sha256")
    inferred_stage = _ROBOPAINT_STAGE_DIRS.get(reference.partition("/")[0])
    stage = task.get("stage", inferred_stage)
    if stage is not None and (type(stage) is not int or stage not in (1, 2, 3)):
        raise ValueError("stage must be 1, 2, or 3")
    if inferred_stage is not None and stage != inferred_stage:
        raise ValueError(f"stage {stage} does not match path {reference!r}")
    normalized = {
        "environment": "robopaint",
        **metadata,
        "seed": seed,
        "max_attempts": attempts,
        "max_steps_per_attempt": budget,
        "reference_image": reference,
        "reference_sha256": digest,
    }
    if stage is not None:
        normalized["stage"] = stage
    has_mask = (
        task.get("subject_mask") is not None
        or task.get("subject_mask_sha256") is not None
    )
    if stage in (1, 3) and has_mask:
        raise ValueError(f"Stage {stage} does not use a subject mask")
    if stage == 2 or has_mask:
        mask, mask_digest = _robopaint_image(
            task, "subject_mask", "subject_mask_sha256"
        )
        normalized.update(subject_mask=mask, subject_mask_sha256=mask_digest)
    query_id = (
        f"robopaint:{metadata['dataset_version']}:{metadata['task_name']}:seed{seed}"
    )
    return query_id, normalized


def write_robopaint_tasks(args: argparse.Namespace) -> None:
    """Convert a catalog into ReasoningDataset rows using manifest metadata only."""
    source = args.robopaint_catalog
    raw = source.read_bytes()
    rows, versions, query_ids = [], set(), set()
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            query_id, task = _robopaint_catalog_task(json.loads(line))
            if query_id in query_ids:
                raise ValueError(f"duplicate task identity {query_id}")
        except ValueError as exc:
            raise ValueError(f"{source}:{number}: {exc}") from exc
        query_ids.add(query_id)
        versions.add(task["dataset_version"])
        rows.append(
            {
                "query_id": query_id,
                "prompt": task["goal"],
                "answer": json.dumps(task, sort_keys=True),
            }
        )
    if not rows:
        raise ValueError(f"{source} contains no RoboPaint tasks")
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {
            "environment": "robopaint",
            "source": source.name,
            "catalog_sha256": hashlib.sha256(raw).hexdigest(),
            "task_count": len(rows),
            "dataset_versions": sorted(versions),
        },
    )


def validate_zero_heldout_overlap(
    train_case_ids: set[str], heldout_case_ids: set[str]
) -> None:
    """Hard assertion guaranteeing zero overlap between RoboUniverse train & heldout500."""
    overlap = train_case_ids & heldout_case_ids
    assert not overlap, (
        f"Zero-eval-leak violation: {len(overlap)} heldout500 case(s) present in "
        f"RoboUniverse training pool: {sorted(overlap)[:10]}"
    )


def _parse_bool_flag(raw_val, *, default: bool = True) -> bool:
    if raw_val is None or raw_val == "":
        return default
    if isinstance(raw_val, bool):
        return raw_val
    s = str(raw_val).strip().lower()
    if s in {"1", "true", "yes", "y", "ok"}:
        return True
    if s in {"0", "false", "no", "n", "none", "missing"}:
        return False
    return default


def _infer_robouniverse_skill_family(
    case_id: str, robot: str, *, raw_skill: str | None = None, task_id: str | None = None
) -> str:
    for candidate in (raw_skill, task_id):
        if isinstance(candidate, str) and candidate.strip():
            cleaned = candidate.strip()
            if cleaned.startswith(f"{robot}-"):
                cleaned = cleaned[len(robot) + 1 :]
            cleaned = re.sub(r"-\d+$", "", cleaned)
            cleaned = re.sub(r"^\d+_", "", cleaned)
            cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", cleaned).strip("_").lower()
            if cleaned and not cleaned.startswith("agx8000"):
                return cleaned
    if not case_id.startswith("agx8000"):
        cleaned = re.sub(r"^\d+_", "", case_id)
        cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", cleaned).strip("_").lower()
        if cleaned:
            return cleaned
    return "bimanual_manipulation" if robot == "agilex" else "manipulation"


def _inspect_robouniverse_archive(
    zip_path: Path, case_id: str, robot: str
) -> tuple[bool, str | None, str | None, str | None]:
    """Inspect a RoboUniverse ``.zip`` package for dual-camera RGB-D & Cartesian admission.

    Returns ``(admitted, exclude_reason, instruction, skill_family)``.
    """
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            spec_key = "environment/sim/workspace/env_spec.json"
            calib_key = "environment/sim/workspace/camera_calibration.json"
            if spec_key not in names:
                return False, "missing_env_spec", None, None
            env_spec = json.loads(zf.read(spec_key).decode("utf-8"))
            obs = env_spec.get("observation") or {}
            cams = obs.get("cameras") or []
            cam_ids = {str(c.get("id") or c.get("role") or "") for c in cams if isinstance(c, dict)}
            if not {"external", "wrist"}.issubset(cam_ids):
                return False, "missing_dual_camera_rgbd", None, None
            for c in cams:
                if not isinstance(c, dict):
                    continue
                cid = str(c.get("id") or c.get("role") or "")
                if cid in {"external", "wrist"}:
                    if c.get("depth") is False or c.get("has_depth") is False:
                        return False, f"missing_depth_{cid}", None, None
            if calib_key not in names:
                return False, "missing_camera_calibration", None, None
            calib = json.loads(zf.read(calib_key).decode("utf-8"))
            if not isinstance(calib, dict):
                return False, "invalid_camera_calibration", None, None
            for req_cam in ("external", "wrist"):
                cam_entry = calib.get(req_cam)
                if not isinstance(cam_entry, dict) or not cam_entry.get("K"):
                    return False, f"missing_intrinsics_{req_cam}", None, None

            action = env_spec.get("action") or {}
            joint_names = action.get("names") or obs.get("joint_names") or []
            lower = action.get("lower") or []
            upper = action.get("upper") or []
            if not joint_names or len(lower) != len(joint_names) or len(upper) != len(joint_names):
                return False, "missing_cartesian_joint_bounds", None, None
            arm_pat = re.compile(
                r"^(?:panda_joint\d+|(?:left|right)[_/]joint[1-6])$"
            )
            finger_pat = re.compile(
                r"^(?:panda_finger_joint\d+|(?:left|right)[_/](?:joint[78]|gripper_joint\d*)|finger_joint\d+)$"
            )
            arm_joints = [n for n in joint_names if arm_pat.match(str(n))]
            finger_joints = [
                (n, float(lo), float(hi))
                for n, lo, hi in zip(joint_names, lower, upper)
                if finger_pat.match(str(n))
            ]
            min_arm_dof = 12 if robot == "agilex" else 6
            if len(arm_joints) < min_arm_dof or not finger_joints:
                return False, "unsupported_cartesian_kinematics", None, None
            if any(hi <= lo + 1e-5 for _, lo, hi in finger_joints):
                return False, "degenerate_finger_limits", None, None

            instruction = None
            for inst_key in (
                "environment/sim/workspace/task_instruction.md",
                "instruction.md",
            ):
                if inst_key in names:
                    text = zf.read(inst_key).decode("utf-8", errors="replace").strip()
                    if text:
                        instruction = text
                        break
            skill = _infer_robouniverse_skill_family(
                case_id,
                robot,
                task_id=str(env_spec.get("task_id") or ""),
            )
            return True, None, instruction, skill
    except (OSError, zipfile.BadZipFile, ValueError, KeyError) as exc:
        return False, f"corrupt_archive:{type(exc).__name__}", None, None


def _load_robouniverse_probe_overrides(
    probe_path: Path | None,
) -> dict[str, dict]:
    if probe_path is None:
        return {}
    if probe_path.suffix.lower() == ".csv":
        with probe_path.open("r", encoding="utf-8-sig", newline="") as fh:
            return {
                str(r["case"]).strip(): dict(r)
                for r in csv.DictReader(fh)
                if r.get("case")
            }
    raw = json.loads(probe_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "cases" in raw and isinstance(raw["cases"], dict):
        return {str(k): dict(v) for k, v in raw["cases"].items()}
    if isinstance(raw, dict):
        return {
            str(k): (dict(v) if isinstance(v, dict) else {"admitted": bool(v)})
            for k, v in raw.items()
        }
    if isinstance(raw, list):
        out: dict[str, dict] = {}
        for item in raw:
            if isinstance(item, str):
                out[item] = {"admitted": False, "reason": "excluded_by_probe_list"}
            elif isinstance(item, dict) and item.get("case"):
                out[str(item["case"])] = dict(item)
        return out
    raise ValueError(f"Unsupported probe report format in {probe_path}")


def write_robouniverse_tasks(args: argparse.Namespace) -> None:
    """Build the 1:1 shuffled RoboUniverse RL training pool with zero heldout500 overlap."""
    source: Path = args.robouniverse
    if source.is_dir():
        data_root = source
        catalog_path = data_root / "catalog.csv"
    else:
        catalog_path = source
        data_root = source.parent

    heldout_path: Path | None = getattr(args, "robouniverse_heldout", None)
    if heldout_path is None:
        candidate_heldout = data_root / "splits" / "heldout500.csv"
        if candidate_heldout.is_file():
            heldout_path = candidate_heldout
    if heldout_path is None or not heldout_path.is_file():
        raise ValueError(
            f"RoboUniverse heldout500.csv not found (checked {heldout_path}); "
            "pass --robouniverse-heldout explicitly."
        )

    with heldout_path.open("r", encoding="utf-8-sig", newline="") as fh:
        heldout_rows = list(csv.DictReader(fh))
    heldout_case_ids = {
        str(r["case"]).strip() for r in heldout_rows if str(r.get("case", "")).strip()
    }
    if not heldout_case_ids:
        raise ValueError(f"No heldout case IDs found in {heldout_path}")

    raw_catalog_bytes = catalog_path.read_bytes()
    if catalog_path.suffix.lower() == ".jsonl":
        catalog_entries = []
        for line in raw_catalog_bytes.decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "answer" in obj and isinstance(obj["answer"], str):
                ans = json.loads(obj["answer"])
                merged_entry = {**obj, **ans}
            else:
                merged_entry = dict(obj)
            catalog_entries.append(merged_entry)
        strict_input = True
    else:
        with catalog_path.open("r", encoding="utf-8-sig", newline="") as fh:
            catalog_entries = [dict(r) for r in csv.DictReader(fh)]
        strict_input = bool(getattr(args, "robouniverse_strict_input", False))

    if strict_input:
        input_case_ids = {
            str(r.get("case", "")).strip()
            for r in catalog_entries
            if str(r.get("case", "")).strip()
        }
        validate_zero_heldout_overlap(input_case_ids, heldout_case_ids)

    probe_overrides = _load_robouniverse_probe_overrides(
        getattr(args, "robouniverse_probe_report", None)
    )

    admitted_rows: list[dict] = []
    excluded_cases: list[dict] = []
    seen_cases: set[str] = set()
    robot_counts: dict[str, int] = {}

    for entry in catalog_entries:
        case_id = str(entry.get("case", "")).strip()
        if not case_id:
            continue
        if case_id in heldout_case_ids:
            continue
        if case_id in seen_cases:
            raise ValueError(f"Duplicate RoboUniverse case in catalog: {case_id}")
        seen_cases.add(case_id)

        robot = str(entry.get("robot", "")).strip().lower()
        if not robot:
            robot = "agilex" if case_id.startswith("agx") else "franka"

        # 1. Check inline / probe RGB-D & Cartesian admission flags
        probe = probe_overrides.get(case_id, {})
        has_rgbd = _parse_bool_flag(
            probe.get(
                "has_rgbd",
                probe.get(
                    "has_depth",
                    entry.get("has_rgbd", entry.get("has_depth")),
                ),
            ),
            default=True,
        )
        has_cartesian = _parse_bool_flag(
            probe.get(
                "has_cartesian",
                probe.get(
                    "has_kinematics",
                    entry.get("has_cartesian", entry.get("has_kinematics")),
                ),
            ),
            default=True,
        )
        explicitly_admitted = _parse_bool_flag(probe.get("admitted"), default=True)
        if not explicitly_admitted or not has_rgbd or not has_cartesian:
            reason = str(
                probe.get("reason")
                or (
                    "missing_rgbd_depth"
                    if not has_rgbd
                    else "missing_cartesian_kinematics"
                    if not has_cartesian
                    else "excluded_by_probe"
                )
            )
            excluded_cases.append({"case": case_id, "robot": robot, "reason": reason})
            continue

        # 2. Inspect archive if present on disk
        archive_rel = str(entry.get("archive", "")).strip()
        zip_path = (data_root / archive_rel) if archive_rel else None
        instruction = (
            str(entry.get("prompt") or entry.get("instruction") or "").strip() or None
        )
        raw_skill = (
            str(
                entry.get("skill_family")
                or entry.get("original_category_id")
                or probe.get("skill_family")
                or ""
            ).strip()
            or None
        )
        if zip_path is not None and zip_path.is_file():
            ok, reason, arch_inst, arch_skill = _inspect_robouniverse_archive(
                zip_path, case_id, robot
            )
            if not ok:
                excluded_cases.append(
                    {"case": case_id, "robot": robot, "reason": reason or "archive_rejected"}
                )
                continue
            if instruction is None:
                instruction = arch_inst
            if raw_skill is None:
                raw_skill = arch_skill
        elif bool(getattr(args, "robouniverse_require_archives", False)):
            excluded_cases.append(
                {"case": case_id, "robot": robot, "reason": "missing_archive_on_disk"}
            )
            continue

        skill_family = _infer_robouniverse_skill_family(
            case_id, robot, raw_skill=raw_skill
        )
        task_bucket = f"{robot}:{skill_family}"
        prompt_text = (
            instruction
            or f"Complete the RoboUniverse {robot} manipulation task ({case_id})."
        )
        answer = {
            "environment": "robouniverse",
            "case": case_id,
            "robot": robot,
            "skill_family": skill_family,
            "task_name": task_bucket,
            "action_mode": "cartesian",
            "control_space": "cartesian",
            "reuse_runtime": True,
            "record_artifacts": False,
            "require_rgbd_cartesian": True,
        }
        admitted_rows.append(
            {
                "query_id": f"robouniverse-{robot}-{case_id}",
                "prompt": prompt_text,
                "answer": json.dumps(answer, sort_keys=True),
            }
        )
        robot_counts[robot] = robot_counts.get(robot, 0) + 1

    train_case_ids = {
        json.loads(row["answer"])["case"] for row in admitted_rows
    }
    assert len(train_case_ids) == len(admitted_rows), (
        "RoboUniverse train.jsonl must remain 1:1 unique without oversampling duplicates"
    )
    validate_zero_heldout_overlap(train_case_ids, heldout_case_ids)

    rng = random.Random(int(getattr(args, "shuffle_seed", 42)))
    rng.shuffle(admitted_rows)

    write_task_pool(
        args.output_dir,
        args.split,
        admitted_rows,
        {
            "environment": "robouniverse",
            "source": catalog_path.name,
            "heldout_source": heldout_path.name,
            "heldout_count": len(heldout_case_ids),
            "catalog_sha256": hashlib.sha256(raw_catalog_bytes).hexdigest(),
            "admitted_count": len(admitted_rows),
            "robot_counts": robot_counts,
            "excluded_cases": excluded_cases,
            "shuffle_seed": int(getattr(args, "shuffle_seed", 42)),
        },
        write_root_manifest=True,
    )


def write_task_pool(
    output_dir: Path,
    split: str,
    rows: list[dict],
    manifest: dict,
    *,
    write_root_manifest: bool = False,
) -> None:
    """Write the task pool and its content digest."""
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{split}.jsonl").write_bytes(payload)
    manifest["files"] = {
        split: {"rows": len(rows), "sha256": hashlib.sha256(payload).hexdigest()}
    }
    rendered_manifest = json.dumps(manifest, indent=2)
    (output_dir / f"{split}-manifest.json").write_text(
        rendered_manifest, encoding="utf-8"
    )
    if write_root_manifest:
        root_manifest_path = output_dir / "manifest.json"
        if root_manifest_path.exists():
            try:
                existing = json.loads(root_manifest_path.read_text(encoding="utf-8"))
            except ValueError:
                existing = {}
            merged_files = {**(existing.get("files") or {}), **manifest["files"]}
            merged = {**existing, **manifest, "files": merged_files}
            root_manifest_path.write_text(
                json.dumps(merged, indent=2), encoding="utf-8"
            )
        else:
            root_manifest_path.write_text(rendered_manifest, encoding="utf-8")


def parse_seeds(value: str) -> list[int]:
    """Parse nonnegative seed IDs and inclusive ranges without duplicates."""
    seeds = set()
    for part in value.split(","):
        bounds = part.strip().split("-")
        if len(bounds) not in (1, 2) or not all(item.isdecimal() for item in bounds):
            raise ValueError(f"Expected nonnegative seeds/ranges, got {part!r}.")
        first, last = int(bounds[0]), int(bounds[-1])
        if last < first:
            raise ValueError(f"Seed range ends before it starts: {part!r}.")
        seeds.update(range(first, last + 1))
    return sorted(seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--libero-type", choices=("standard", "pro"), default="pro")
    parser.add_argument("--libero-config-path", type=Path)
    parser.add_argument(
        "--suites", nargs="+", default=EPISODE_SUITES, help="LIBERO suite names"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--metaworld", action="store_true", help="Prepare MT50 and ML45 pools"
    )
    mode.add_argument(
        "--robotwin-seeds", type=Path, help="RPent RoboTwin task/seed table"
    )
    mode.add_argument(
        "--maniskill",
        action="store_const",
        dest="maniskill_catalog",
        const=Path(__file__).resolve().parents[3]
        / "rlinf/envs/sim/maniskill/maniskill_tasks.json",
        help="Prepare the default RGB-D ManiSkill tasks",
    )
    mode.add_argument(
        "--maniskill-catalog",
        type=Path,
        help="Prepare ManiSkill tasks from the given JSON catalog",
    )
    mode.add_argument("--robolab-catalog", type=Path, help="RPent RoboLab task catalog")
    mode.add_argument(
        "--robodojo",
        dest="robodojo_tasks",
        type=Path,
        help="RoboDojo task config dir (task/RoboDojo/config) or JSON task list",
    )
    mode.add_argument(
        "--libero-10",
        action="store_true",
        help="Prepare LIBERO-Long (libero_10) suite tasks",
    )
    mode.add_argument(
        "--robopaint-catalog", type=Path, help="RPent RoboPaint JSONL catalog"
    )
    mode.add_argument(
        "--robouniverse",
        type=Path,
        help="RoboUniverse data root directory or catalog.csv path",
    )
    parser.add_argument(
        "--robouniverse-heldout",
        type=Path,
        default=None,
        help="Explicit path to official splits/heldout500.csv",
    )
    parser.add_argument(
        "--robouniverse-probe-report",
        type=Path,
        default=None,
        help="Optional offline RGB-D / Cartesian probe report (JSON or CSV)",
    )
    parser.add_argument(
        "--robouniverse-strict-input",
        action="store_true",
        help="Assert input catalog already excludes all heldout500 cases",
    )
    parser.add_argument(
        "--robouniverse-require-archives",
        action="store_true",
        help="Exclude cases whose .zip package is not present under data root",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=42,
        help="Deterministic shuffle seed for mixed pools (default: 42)",
    )
    parser.add_argument(
        "--libero-preset",
        choices=("stage1", "stage23", "eval_heldout"),
        default=None,
        help="Canonical LIBERO-PRO zero-overlap split preset (15-suite Stage1, 20-suite Stage2/3, or seed 40-49 eval)",
    )
    parser.add_argument(
        "--robolab-preset",
        choices=("train", "eval_heldout", "eval_fast"),
        default=None,
        help="Canonical RoboLab zero-overlap seed preset (0-19 train vs 1000-1009 eval)",
    )
    parser.add_argument(
        "--layouts",
        default="0-19",
        help="RoboDojo layout indices or ranges within each seed (0-19)",
    )
    parser.add_argument(
        "--robodojo-env-cfg-type",
        default="arx_x5",
        help="RoboDojo embodiment config type (default: arx_x5)",
    )
    parser.add_argument(
        "--seeds", default="all", help="Native seeds or ranges, e.g. 0-1"
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Output split filename stem (e.g. train, stage1_train, stage23_train, eval_heldout)",
    )
    args = parser.parse_args()
    if args.metaworld:
        write_metaworld_tasks(args)
    elif args.robolab_catalog is not None:
        if args.robolab_preset == "train":
            if args.seeds == "all":
                args.seeds = "0-19"
        elif args.robolab_preset == "eval_heldout":
            if args.seeds == "all":
                args.seeds = "1000-1009"
            if args.split == "train":
                args.split = "eval_heldout"
        elif args.robolab_preset == "eval_fast":
            if args.seeds == "all":
                args.seeds = "1000-1001"
            if args.split == "train":
                args.split = "eval_fast"
        if args.seeds == "all":
            parser.error(
                "RoboLab requires explicit --seeds (for example, --seeds 0-19) or --robolab-preset."
            )
        write_robolab_tasks(args)
    elif args.robodojo_tasks is not None:
        write_robodojo_tasks(args)
    elif args.maniskill_catalog:
        if args.seeds == "all":
            parser.error(
                "ManiSkill requires explicit --seeds (for example, --seeds 0-49)."
            )
        write_maniskill_tasks(args)
    elif args.robotwin_seeds is not None:
        write_robotwin_tasks(args)
    elif args.robopaint_catalog is not None:
        try:
            write_robopaint_tasks(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif args.robouniverse is not None:
        write_robouniverse_tasks(args)
    else:
        if args.libero_preset == "stage1":
            args.libero_type = "pro"
            args.suites = LIBERO_PRO_STAGE1_15_SUITES
            if args.seeds == "all":
                args.seeds = "0-39"
            if args.split == "train":
                args.split = "stage1_train"
        elif args.libero_preset == "stage23":
            args.libero_type = "pro"
            args.suites = LIBERO_PRO_ALL_20_SUITES
            if args.seeds == "all":
                args.seeds = "0-39"
            if args.split == "train":
                args.split = "stage23_train"
        elif args.libero_preset == "eval_heldout":
            args.libero_type = "pro"
            args.suites = LIBERO_PRO_ALL_20_SUITES
            if args.seeds == "all":
                args.seeds = "40-49"
            if args.split == "train":
                args.split = "eval_heldout"
        elif args.libero_10:
            args.suites = ("libero_10",)
        write_libero_tasks(args)


if __name__ == "__main__":
    main()
