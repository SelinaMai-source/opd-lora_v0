"""Build bilingual findings and monochrome tables from measured observations only."""
import csv
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import fmean, stdev

from scripts.v6_final.protocol import SEEDS, CORE, require


def records(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_table(path, entries, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(entries)


def save(path, lines):
    path.write_text("\n".join(lines).rstrip()+"\n", encoding="utf-8")


def table(lines, columns, rows):
    lines += ["| " + " | ".join(columns) + " |", "|"+"---|"*len(columns)]
    lines.extend("| " + " | ".join(str(x) for x in row) + " |" for row in rows)
    lines.append("")


def tex(path, columns, rows):
    def escape(value):
        return str(value).replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$").replace("−", "-")
    def line(row):
        require(len(row) == len(columns), "LaTeX column count")
        return " & ".join(map(escape, row))+r" \\"
    cols = "l"+"r"*(len(columns)-1)
    save(path, [r"% Requires booktabs. Include with input inside a table or table*.",
                r"\begin{tabular}{@{}"+cols+r"@{}}",r"\toprule",line(columns),r"\midrule",
                *[line(r) for r in rows],r"\bottomrule",r"\end{tabular}"])


def avg(xs, digits=2, signed=False):
    if not xs:
        return "—"
    mean = fmean(xs)
    sign = "+" if signed else ""
    value = format(mean, f"{sign}.{digits}f")
    return value + (" ± "+format(stdev(xs), f".{digits}f") if len(xs)>1 else "")


def score(rows, k, mul=100., digits=2):
    return avg([mul*float(r[k]) for r in rows], digits)


def inference(dest, lines, evals, latex):
    lines += ["## 独立推理与解码敏感性", "",
              "E0 在原评测集复现原解码。E1 保持样本不变，统一上限为 64 token。E2 沿用 E1 解码，"
              "在排除两条流全部训练和正式评测样本后的独立集合推理。E0、E1 全集各 38 项。"
              "三者另在 36 个共有任务上等权比较。两项耗尽，三项不足 50 条。E2 共 1,767 条。", ""]
    if not evals:
        lines += ["当前快照尚无独立推理结果，不能据此判断新样本上的效果。", ""]
        return
    by = defaultdict(dict)
    for r in evals:
        by[r["backbone"], r["order"], r["method"], int(r["seed"])][r["mode"]] = r
    e0 = [r for r in evals if r["mode"] == "E0"]
    if e0:
        changed = sum(int(r["vs_archive_changed_text"]) for r in e0)
        flags = sum(int(r["vs_archive_changed_strict"]) for r in e0)
        worst = max(abs(float(r["Acc"])-float(r["archive_Acc"])) for r in e0)
        lines += [f"E0 已重放 {len(e0)} 个适配器。相对训练终局，{changed} 条文本改变，"
                  f"{flags} 条严格命中状态改变。单次宏平均准确率绝对差最大为 {100*worst:.5f} 个百分点。"
                  "完整保留不一致记录。", ""]
    groups = defaultdict(list)
    for (b,o,m,s), d in by.items():
        if len(d)==3:
            groups[b,o,m].append(d)
    if not groups:
        return
    view = []
    for (b,o,m), ds in groups.items():
        def show(mode,k):
            return score([d[mode] for d in ds],k)
        view.append([b+" "+o,m,len(ds),show("E0","Acc"),show("E1","Acc"),
                     *(show(mode,"common_Acc") for mode in ("E0","E1","E2")),
                     show("E2","class_macro_f1"),show("E2","class_balanced_accuracy")])
    table(lines, ["模型与顺序","方法","n","E0 全","E1 全","E0 共有","E1 共有","E2 共有","E2 宏 F1","E2 均衡准确率"],view)
    tex(latex/"fresh.tex", ["Model/order","Arm","E0","E1","E2","F1","Bal."],
        [[r[0],r[1],*r[5:]] for r in view])
    paired = []
    for b, orders in (("llama","BCD"),("qwen","B")):
        for o in orders:
            for left,right in (("C+","C"),("C+","U3"),("D+","D"),("D+","C+")):
                for seed in SEEDS:
                    x,y = by.get((b,o,left,seed),{}),by.get((b,o,right,seed),{})
                    if len(x) != 3 or len(y) != 3:
                        continue
                    diff = {mode+"_pp":100*(float(x[mode]["common_Acc"])-float(y[mode]["common_Acc"]))
                            for mode in ("E0","E1","E2")}
                    paired.append(dict(backbone=b, order=o, contrast=left+"-"+right, seed=seed, **diff,
                                       decode_shift_pp=diff["E1_pp"]-diff["E0_pp"],
                                       sample_shift_pp=diff["E2_pp"]-diff["E1_pp"]))
    if paired:
        write_table(dest/"fresh_paired.csv", paired, list(paired[0]))
        view = []
        for key, group in groupby(paired, key=lambda x:(x["backbone"], x["order"], x["contrast"])):
            group = list(group)
            view.append([*key,len(group),*(avg([r[k] for r in group], signed=True)
                                          for k in ("E0_pp","E1_pp","E2_pp","decode_shift_pp","sample_shift_pp"))])
        lines += ["各对照只用共有任务。变化列为方法间差值随解码或样本变化的差分，单位为百分点。", ""]
        table(lines, ["模型","顺序","配对","n","E0","E1","E2","E1−E0","E2−E1"],view)
        matched = [r for r in paired if r["backbone"]=="llama" and r["contrast"]=="C+-C"]
        if len(matched)==9:
            values = [fmean(r[m+"_pp"] for r in matched) for m in ("E0","E1","E2")]
            text = " / ".join(f"{x:+.2f}" for x in values)
            lines += [f"Llama 三个顺序和三个种子上，C+ 对 C 的共有任务差值依次为 {text} 个百分点。"
                      "独立样本仍来自相同任务与数据源。", "",
                      f"On the same 36 tasks, the Llama C+ minus C gap across B/C/D was {text} pp "
                      "under E0/E1/E2 respectively. These draws test within-task generalization.", ""]
    lines += ["[独立推理逐次结果](fresh_eval_e0_e1_e2.csv) · [分类召回和支持数](fresh/E2_classes.csv)", ""]


def export(dest, meta):
    dest = Path(dest)
    latex = dest/"latex"
    latex.mkdir(exist_ok=True)
    runs = records(dest/"runs.csv")
    pairs = records(dest/"paired_comparisons.csv")
    mechanisms = records(dest/"mechanism_runs.csv")
    fresh = records(dest/"fresh_eval_e0_e1_e2.csv") if meta["evaluated"] else []
    lines = ["# Controlled v6 · 回放稳定性与蒸馏交互", "",
             f'**新增训练 {meta["trained"]}/51，独立推理 {meta["evaluated"]}/153。** '
             f'已复用 v6 的 {meta["historical"]} 次训练。当前记录含 {meta["failures"]} 项失败或中断事件。'
             "表格仅纳入通过核验的完整运行，缺失配对不插值。", "",
             "[协议](../../docs/v6_final/preregistration.md) · [复现](../../docs/v6_final/reproduction.md) · "
             "[数据核验](validation.json) · [运行明细](runs.csv) · [逐任务计数](tasks.csv) · "
             "[计算成本](compute_costs.csv) · [异常记录](failure_log.csv)", "",
             "每个顺序固定三个训练种子。Acc 是终局 38 项严格准确率宏平均，Hist 取前 37 项，Learn 取对角线。"
             "BWT 为前 37 项终局减首次习得的平均差。正遗忘截断每项负降幅，Tail4 取最大的四项平均。"
             "准确率用百分数，差值与遗忘用百分点。± 表示种子间样本标准差。", ""]
    results = defaultdict(list)
    for r in runs:
        results[r["backbone"],r["order"],r["method"]].append(r)
    def sortkey(k):
        return (k[0], k[1], list((*CORE,"Temp-only","Cap-only","S","M","M+")).index(k[2]))
    points, costs = [], []
    for k in sorted(results,key=sortkey):
        b,o,m=k
        data=results[k]
        points.append([b+" "+o,m,len(data),*(score(data,key) for key in ("Acc","Hist","Learn","BWT")),
                       *(score(data,key,1.) for key in ("PositiveForgetting_pp","Tail4_pp"))])
        costs.append([b+" "+o,m,*(score(data,key,1.,1) for key in
                        ("rollouts","rollout_tokens","teacher_calls","effective_js","train_sec","monitor_sec","eval_sec","wall_seconds")),
                      score(data,"peak_vram",1.)])
    table(lines, ["模型与顺序","方法","n","Acc ↑","Hist ↑","Learn ↑","BWT ↑","平均正遗忘 ↓","Tail4 ↓"], points)
    tex(latex/"main.tex",["Model/order","Arm","n","Acc","Hist","Learn","BWT","PF","Tail4"],points)
    lines += ["## 同种子配对与交互", "",
              "下表取左减右。正的 Acc 差为改善，负的 Tail4 差为改善。交互为 (D+ − C+) − (D − C)。"
              "B 是已有诊断的顺序。C 和 D 检验两个预先锁定的新顺序。", ""]
    rows = defaultdict(list)
    for r in pairs:
        if str(r["complete"]) in ("1","True"):
            rows[r["backbone"],r["order"],r["contrast"]].append(r)
    interactions = defaultdict(dict)
    for v in records(dest/"interaction_2x2.csv"):
        if v["Interaction"]:
            interactions[v["order"],v["seed"]][v["metric"]] = v["Interaction"]
    for (order,seed), info in interactions.items():
        rows["llama",order,"Interaction"].append(dict(seed=seed,**info))
    show = []
    for (b,o,k), data in sorted(rows.items()):
        if k not in ("C+-C","C+-U3","D+-D","D+-C+","D-C","Interaction","C+-M+","C+-M","C+-S","C+-D","Temp-only-C","Cap-only-C","Cap-only-C+","Temp-only-C+"):
            continue
        show.append([b+" "+o,k,len(data),*(avg([float(x[field]) for x in data],signed=True)
                    for field in ("Acc_pp","Learn_pp","BWT_pp","Tail4_pp"))])
    table(lines, ["模型与顺序","对比","n","ΔAcc","ΔLearn","ΔBWT","ΔTail4"],show)
    tex(latex/"paired.tex", ["Model/order","Contrast","n","Acc","Learn","BWT","Tail4"],show)
    lines += ["[配对全精度表](paired_comparisons.csv) · [2×2 交互](interaction_2x2.csv) · "
              "[尾部敏感性](tail_sensitivity.csv) · [统计定义](../../docs/v6_final/statistics.md)", "",
              "## 主张与证据 · Claim–Evidence Matrix", "",
              "仅按已完成数据描述方向。正向均值不代表显著性。跨顺序先在种子内等权平均，再在种子间统计。", ""]
    claims = []
    for name,contrast in (("稳定采样对 CE 的影响","C+-C"), ("对均匀限额的增益","C+-U3"),
                          ("稳定采样对蒸馏的影响","D+-D"), ("稳定采样下的蒸馏增益","D+-C+"),
                          ("采样与蒸馏的交互","Interaction")):
        available = [o for o in "BCD" if len(rows.get(("llama",o,contrast),[]))==3]
        if not available:
            claims.append([name,contrast,"—","—","等待配对"])
            continue
        data = [v for o in available for v in rows["llama",o,contrast]]
        xs = [fmean(float(v["Acc_pp"]) for v in data if int(v["seed"])==s) for s in SEEDS]
        order_deltas = [fmean(float(v["Acc_pp"]) for v in rows["llama",o,contrast]) for o in available]
        signs = "方向不一致" if min(order_deltas)<=0<=max(order_deltas) else (
                "所列顺序均为正" if min(order_deltas)>0 else "所列顺序均为负")
        claims.append([name,contrast,"".join(available),avg(xs,signed=True),signs])
    claims += [["推广到其他模型","Qwen B","B","仅一个顺序","不能外推到其他顺序"],
               ["集中度导致性能变化","相关性分析","—","观察性证据","不能确定因果"]]
    table(lines, ["主张","对照","已配对顺序","ΔAcc","证据边界"],claims)
    for b, orders, contrast in (("llama","BCD","C+-C"),("llama","CD","C+-U3"),
                                ("llama","BCD","Interaction"),("qwen","B","C+-C")):
        data = [v for o in orders for v in rows.get((b,o,contrast),[])]
        if len(data) != 3*len(orders):
            continue
        vals = [fmean(float(v[k]) for v in data) for k in ("Acc_pp","Tail4_pp")]
        lines += [f"{b} 顺序 {orders} 的 {contrast}，准确率差 {vals[0]:+.2f}、Tail4 差 {vals[1]:+.2f} 个百分点。"
                  f" {b} {orders}, {contrast} averaged {vals[0]:+.2f} pp for final accuracy and "
                  f"{vals[1]:+.2f} pp for Tail4. Lower Tail4 is preferable.", ""]
    if len(rows.get(("llama","B","C+-C"),[]))==3:
        d = rows["llama","B","C+-C"]
        a, t = [fmean(float(r[k]) for r in d) for k in ("Acc_pp","Tail4_pp")]
        lines += [f"B 顺序下，C+ 相对归档 C 的准确率差为 {a:+.2f} 个百分点，Tail4 差为 {t:+.2f} 个百分点。"
                  f" On B, the matched C+ minus C differences were {a:+.2f} pp in final accuracy and "
                  f"{t:+.2f} pp in Tail4. The B comparison reuses frozen v6 controls.", ""]
    if not any(len(rows.get(("llama",o,"C+-C"),[]))==3 for o in "CD"):
        lines += ["尚无完整的新顺序配对。The current snapshot cannot establish transfer to a new order.", ""]
    lines += ["## 回放集中度与单条监控扰动", "",
              "下表按实际轨迹汇总。H 为来源份额平方和。有效来源数先逐阶段取 H 的倒数，再平均。"
              "概率对应初始抽样，槽位对应实际训练。TV 界仅用于初始概率。v7 Joint 单列，"
              "它使用独立的样本随机流和换入规则。", ""]
    by = defaultdict(list)
    for r in mechanisms:
        by[r["backbone"],r["order"],r["method"]].append(r)
    mm=[]
    for (b,o,m), data in sorted(by.items()):
        mm.append([b+" "+o,m,*(f'{fmean(float(r[k]) for r in data):.4f}' if all(r[k] for r in data) else "—"
                 for k in ("prob_hhi","slot_hhi","slot_neff","cap_trigger_rate","redistributed_slots","tv_mean","tv_max"))])
    table(lines,["模型与顺序","方法","概率 H","槽位 H","有效来源","触发率","重分配槽位","平均 TV","平均各次最大 TV"],mm)
    audited = [r for r in mechanisms if r["violations"]]
    violations = sum(int(r["violations"]) for r in audited)
    flips = sum(int(r["flips"]) for r in audited)
    lines += [f"累计 {flips:,} 次单条翻转，超出理论界 {violations} 次。"
              "关联分析不用于因果推断。", "",
              "[阶段集中度](concentration_diagnostics.csv) · [TV 审计](tv_bound_audit.csv) · "
              "[相关性](concentration_correlations.csv) · [机制口径](../../docs/v6_final/mechanisms.md)", ""]
    mix = records(dest/"tv_by_mixture.csv")
    table(lines,["温度","软采样权重","翻转次数","平均 TV","P95","最大 TV","上界","排名变化率"],
          [[r["tau"],r["a"],r["flips"],*(f'{float(r[k]):.6f}' for k in
            ("tv_mean","tv_p95","tv_max","tv_bound","rank_change_rate"))] for r in mix])
    lines += ["## 顺序与种子稳健性", "",
              "完整配对后报告三种敏感性分析。每次在所有顺序中同时移除同一训练种子或同一原始任务。"
              "删去一个顺序时保留其余顺序。下表显示三类删除后的最小到最大准确率差，"
              "未移除的样本仍按原协议等权计分。", ""]
    loo = records(dest/"leave_one_out.csv") + records(dest/"leave_one_task_BCD.csv")
    robust = []
    for name in ("C+-C","C+-U3","D+-D","D+-C+","Interaction"):
        if not all(len(rows.get(("llama",o,name), [])) == 3 for o in "BCD"):
            continue
        pick = [x for x in loo if x["order"]=="BCD" and x["backbone"]=="llama" and x["name"]==name]
        bounds=[]
        for axis in ("seed","order","task"):
            vals=[float(r["Acc_pp"]) for r in pick if r["axis"]==axis and r["Acc_pp"]]
            require(vals,"missing sensitivity "+axis)
            bounds.append(f"{min(vals):+.2f} … {max(vals):+.2f}")
        worst=min((fmean(float(r["Acc_pp"]) for r in rows["llama",o,name]),o) for o in "BCD")
        robust.append([name, *bounds, f"{worst[1]} ({worst[0]:+.2f})"])
    if robust:
        table(lines, ["对比","逐一删种子","逐一删顺序","逐一删任务","最低均值顺序"],robust)
    lines += ["[均值与样本标准差](summary.csv) · [删种子与顺序](leave_one_out.csv) · "
              "[删任务](leave_one_task_BCD.csv) · [最坏顺序](worst_order.csv)", ""]
    inference(dest, lines, fresh, latex)
    lines += ["## 计算量与耗时", "", "生成和 token 按每次运行计。训练秒数含监控。墙钟含模型加载、训练、评测、保存等。", ""]
    table(lines,["模型与顺序","方法","生成","生成 token","教师前向","有效 JS","训练秒","监控秒","评测秒","墙钟秒","显存 GiB"],costs)
    tex(latex/"compute.tex",["Model/order","Arm","Rollouts","Tokens","Train (s)","Wall (s)","GiB"],
        [[r[k] for k in (0,1,2,3,6,9,10)] for r in costs])
    if meta["trained"] == 51:
        lines += ["## Figures", ""]
        for k,title in (("factorial","2×2"),("uniform","C+ and U3"),("concentration","Concentration and Tail4"),
                        ("tv_bound","Perturbation audit"),("components","Components and backbone")):
            lines += [f"[{title}](figures/{k}.svg) · [PDF](figures/{k}.pdf) · [PNG](figures/{k}.png)", ""]
    save(dest/"report.md",lines)
