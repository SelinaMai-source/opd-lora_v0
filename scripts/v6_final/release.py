"""CPU-only rebuild of measured milestones. The training checkout is never edited."""
import argparse
import json
from pathlib import Path
from scripts.artifacts import atomic_json, sha256
from scripts.reproduce import load
from scripts.v6_final import metrics, report, stats, mechanisms, fresh_report
from scripts.v6_final.protocol import require
from scripts.v6_final.verify import DEFAULT, TRAIN, verify


def failures(out,dest):
    events = []
    for f in sorted(out.glob("*/**/attempt_*/attempt.json")):
        name = f.relative_to(out).parts
        if name[0] not in ("execution","inference"):
            continue
        stamp=load(f)
        if stamp.get("exit_code"):
            events.append(dict(run_id=name[1],mode=name[2] if name[0]=="inference" else "",
                               attempt=f.parent.name,utc=stamp.get("end"),reason=stamp["reason"],
                               exit_code=stamp["exit_code"]))
    if (out/"failure_events.jsonl").is_file():
        for line in (out/"failure_events.jsonl").read_text().splitlines():
            r=json.loads(line)
            events.append(dict(run_id=r["run_id"],mode=r["mode"],attempt="",utc=r["utc"],
                               reason=r["error"],exit_code=""))
    report.write_table(dest/"failure_log.csv",events,["run_id","mode","attempt","utc","reason","exit_code"])
    return len(events)


def build(assets,dest,full=False,with_eval=False):
    root=assets/"v6_final_runs"
    status=load(root/"status.json")
    require(status["git_sha"]==TRAIN, "wrong training commit")
    dest.mkdir(exist_ok=True,parents=True)
    for name in ("label_distribution.csv","overlap_audit.json"):
        if not (dest/name).exists():
            (dest/name).write_bytes((DEFAULT/name).read_bytes())
    runs,tasks,costs=metrics.collect(root,assets,dest)
    print("Verified",len(runs),"cells including v6",flush=True)
    trained=len(runs)-15
    stats.export(dest)
    mechanisms.export(root,assets,dest)
    evaluations=fresh_report.export(root/"fresh",dest,require_complete=full) if with_eval or full else []
    n_failed=failures(root,dest)
    meta=dict(trained=trained,historical=15,evaluated=len(evaluations),failures=n_failed,training_sha=TRAIN,
              queue_status=status["status"],auto_continue=status["auto_continue"],
              phases=dict(training=51,independent_eval=153),registered_new_totals=dict(
                  stages=trained*38,updates=trained*1059,presentations=2117*trained,replays=407*trained,
                  final_predictions=1890*trained),evaluation_predictions=sum(int(x["n"]) for x in evaluations))
    if trained==51:
        from scripts.v6_final.figures import generate
        generate(dest)
    report.export(dest,meta)
    meta["files"]={f.relative_to(dest).as_posix():sha256(f) for f in sorted(dest.rglob("*"))
                   if f.is_file() and f.name!="validation.json"}
    atomic_json(dest/"validation.json",meta)
    verify(dest,full)
    print("New training",trained,"/ 51, evaluations",len(evaluations),"/ 153",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest",type=Path,default=DEFAULT)
    cli.add_argument("--assets",type=Path,required=True)
    cli.add_argument("--require-complete",action="store_true")
    cli.add_argument("--with-eval",action="store_true")
    a=cli.parse_args()
    build(a.assets.resolve(),a.dest.resolve(),a.require_complete,a.with_eval)
