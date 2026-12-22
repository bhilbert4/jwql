#! /usr/bin/env python
"""Run jwql's generate_preview_images.py on programs with observations that need previews.

An observation is finished when none of its visits (other than withdrawn ones)
is waiting to be observed, i.e. all are Archived, Completed, Collecting,
Executing, Executed, Failed or Skipped. The visit statuses Executing and
Collecting are not trusted to ever change, so the end times decide whether
data may still be arriving. Finished observations are recorded
in the preview_image_observation database table once previews have been made
for them, at least --days days after the observation ended (to allow for data
arriving late). Recorded observations are not processed again. Observations
that are not finished are processed on every run.

Run from the environment where jwql is installed and configured, with
jwst_programs.py and program_status.py in the same folder as this file.

    python run_previews.py --dry_run
    python run_previews.py --limit 5
    python run_previews.py
    python run_previews.py --seed      # first run: see below

--seed records every finished observation that ended more than --days days ago
as already done, without processing it. Use it once, when the table is empty,
to avoid regenerating previews for everything in the archive.

Other options (--overwrite, --level3_only, --suffixes rate i2d) are passed
on to generate_preview_images.py.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import django

from jwql.utils.utils import get_config

from jwql.utils.mast_queries import get_all_programs_and_times
from jwql.website.apps.jwql.data_containers import get_all_proposals
from program_status import DATA, DONE, get_program_status

# Needed to use the Django models in a standalone script.
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "jwql.website.jwql_proj.settings")
django.setup()
from jwql.website.apps.jwql.monitor_models.common import PreviewImageObservation  # noqa: E402

MODULE = "jwql.jwql_monitors.generate_preview_images"


def on_disk(program_id, filesystem):
    """True if jwql's filesystem has a folder for this program."""
    name = f"jw{program_id.zfill(5)}"
    return any(os.path.isdir(os.path.join(filesystem, access, name))
               for access in ("public", "proprietary"))


def naive_utc(when):
    """Convert a datetime to a timezone-naive UTC datetime."""
    if when.tzinfo is not None:
        when = when.astimezone(timezone.utc).replace(tzinfo=None)
    return when


def lock_held():
    """True if another generate_preview_images.py is running.

    That script quietly does nothing if it finds its lock file, and exits
    without an error, so we must not record such a run as successful.
    """
    path = importlib.util.find_spec(MODULE).origin.replace(".py", ".lock")
    if not os.path.exists(path):
        return False
    try:
        with open(path) as lock_file:
            pid = int(re.search(r"\d+", lock_file.read()).group())
        os.kill(pid, 0)
    except PermissionError:
        return True  # the process exists but belongs to someone else
    except (OSError, AttributeError, ValueError):
        return False  # unreadable lock file or dead process: stale
    return True


def load_processed():
    """Return {program: {observation: processed_at}} from the database."""
    processed = {}
    rows = PreviewImageObservation.objects.values_list(
        "program", "observation", "processed_at")
    for program, observation, when in rows:
        processed.setdefault(program, {})[observation] = naive_utc(when)
    return processed


def record_processed(program_id, observations, when):
    """Record that previews were made for these observations at time `when`."""
    for observation in observations:
        PreviewImageObservation.objects.update_or_create(
            program=program_id.zfill(5), observation=observation,
            defaults={"processed_at": when})


def observation_status(visits):
    """Summarize each observation from the "visits" dictionary.

    Returns {observation: {"final": bool, "last_end": datetime or None,
    "has_data": bool}}. An observation is final if all of its visits, except
    withdrawn ones, are in DONE. has_data is True if any visit has a status
    in DATA. Observations with only withdrawn visits are left out.
    """
    observations = {}
    for key, (status, end) in visits.items():
        parts = {p.strip() for p in status.lower().split(" - ")}
        if "withdrawn" in parts:
            continue
        info = observations.setdefault(
            key[:3], {"final": True, "last_end": None, "has_data": False})
        if not parts <= DONE:
            info["final"] = False
        if parts & DATA:
            info["has_data"] = True
        if end is not None and (info["last_end"] is None
                                or end > info["last_end"]):
            info["last_end"] = end
    return observations


def needs_previews(visits, processed, grace):
    """Decide visit by visit whether previews are needed.

    visits is the "visits" dictionary from get_program_status(). processed is
    {observation: processed_at} for this program, from the database, as naive
    UTC datetimes. grace is a timedelta.

    Returns {visit_key: (bool, reason)} with the same keys as visits.
    An observation that isn't finished needs previews. A finished one needs
    them unless it was processed at least `grace` after its last visit ended.
    An observation with no visit end times is handled separately: if no visit
    produced data (everything failed or was skipped) there is nothing to make
    previews from. If some did, but the report gives no end time, it can't be
    dated, so it gets previews once and is not processed again.
    """
    summary = observation_status(visits)
    result = {}
    for key, (status, end) in visits.items():
        ended = f", ended {end:%Y-%m-%d}" if end else ""
        parts = {p.strip() for p in status.lower().split(" - ")}
        if "withdrawn" in parts:
            result[key] = (False, "withdrawn")
            continue
        info = summary[key[:3]]
        done_at = processed.get(key[:3])
        if not info["final"]:
            result[key] = (True, f"{status}{ended}, observation not finished")
        elif info["last_end"] is None and not info["has_data"]:
            result[key] = (False, f"{status}, no data expected")
        elif info["last_end"] is None:
            if done_at is not None:
                result[key] = (False, f"{status}, previews made "
                                      f"{done_at:%Y-%m-%d}")
            else:
                result[key] = (True, f"{status}, no end time, "
                                     "previews not yet made")
        elif done_at is not None and done_at >= info["last_end"] + grace:
            result[key] = (False, f"{status}{ended}, previews made "
                                  f"{done_at:%Y-%m-%d}")
        else:
            why = "not yet made" if done_at is None else "made too early"
            result[key] = (True, f"{status}{ended}, previews {why}")
    return result


def observations_needed(decisions):
    """Sorted observation numbers (3 characters) with a visit needing previews.

    Visit keys are the observation and visit numbers, 3 characters each, so
    observation 1 with visits 1-3 has keys 001001, 001002 and 001003.
    """
    return sorted({key[:3] for key, (flag, _) in decisions.items() if flag})


def fetch_visits(program_id):
    """Download a program's visits. Returns (visits, error); one is None."""
    try:
        return get_program_status(program_id)["visits"], None
    except Exception as error:
        return None, error


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry_run", "--dry-run", action="store_true",
                        help="list what would be processed without running "
                             "anything or changing the database")
    parser.add_argument("--limit", type=int,
                        help="stop after selecting N programs")
    parser.add_argument("--verbose", action="store_true",
                        help="print the decision for every visit")
    parser.add_argument("--days", type=float, default=7,
                        help="days after an observation ends before its "
                             "final previews are made")
    parser.add_argument("--workers", type=int, default=5,
                        help="simultaneous downloads from STScI")
    parser.add_argument("--seed", action="store_true",
                        help="record finished observations older than --days "
                             "as done without processing them")
    args, passthrough = parser.parse_known_args()

    filesystem = get_config()["filesystem"]
    if not os.path.isdir(filesystem):
        sys.exit(f"jwql filesystem not found: {filesystem}")

    programs = get_all_proposals()  # newest first
    local = [pid for pid in programs if on_disk(pid, filesystem)]
    print(f"{len(programs)} programs in MAST, {len(local)} on disk")

    processed_all = load_processed()
    grace = timedelta(days=args.days)
    failed, selected, skipped = [], 0, 0

    # Downloads run in the background, a few at a time, while the programs
    # are handled one by one, in order, in this thread.
    executor = ThreadPoolExecutor(max_workers=args.workers)
    try:
        for i, (pid, (visits, error)) in enumerate(
                zip(local, executor.map(fetch_visits, local)), 1):
            if args.limit is not None and selected >= args.limit:
                break
            norm = pid.zfill(5)
            now = datetime.now(timezone.utc)
            processed = dict(processed_all.get(norm, {}))

            if visits is not None and args.seed:
                old = [o for o, info in observation_status(visits).items()
                       if info["final"] and info["last_end"] is not None
                       and info["last_end"] + grace < naive_utc(now)
                       and o not in processed]
                if old and not args.dry_run:
                    record_processed(pid, old, now)
                processed.update({o: naive_utc(now) for o in old})

            if error is not None:
                # If in doubt, process: jwql skips previews that already exist.
                decisions, observations = {}, None
                needed, reason = True, f"status unknown ({error})"
            else:
                decisions = needs_previews(visits, processed, grace)
                wanted = [k for k, (flag, _) in decisions.items() if flag]
                observations = observations_needed(decisions) or None
                needed = bool(wanted) or not decisions
                reason = (f"{len(wanted)} of {len(decisions)} visits need "
                          f"previews" if decisions else "report has no visits")
                if observations:
                    reason += f" (observations {', '.join(observations)})"
            print(f"[{i}/{len(local)}] program {pid}: {reason}"
                  f"{'' if needed else ' - skipping'}", flush=True)
            if args.verbose:
                for key, (flag, why) in decisions.items():
                    print(f"      {key}  {'yes' if flag else 'no ':3}  {why}")
            if not needed:
                skipped += 1
                continue
            selected += 1
            if args.dry_run:
                continue

            if lock_held():
                sys.exit("generate_preview_images.py is already running "
                         "(lock file found). Try again when it has finished.")
            # Restrict the run to the observations that need previews. When
            # the status is unknown or the report has no visits, do it all.
            extra = (["--observations", json.dumps({pid: observations})]
                     if observations else [])
            started = datetime.now(timezone.utc)
            # A separate process per program, so one crash doesn't stop the rest.
            result = subprocess.run(
                [sys.executable, "-m", MODULE, "-p", pid, *extra, *passthrough])
            if result.returncode != 0:
                failed.append(pid)
            elif observations:
                finished = [o for o in observations
                            if observation_status(visits)[o]["final"]]
                record_processed(pid, finished, started)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    print(f"Selected {selected} programs, skipped {skipped}")
    if failed:
        sys.exit(f"{len(failed)} programs failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()