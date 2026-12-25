import json

import pandas as pd
import streamlit as st

from qa.engine import SPLIT_LABELS
from review_experiment import load_scores, random_review, summarize
from tracing.data import ROOT


RESULTS = ROOT / "results"
POSITIONS = {"front": "前部", "middle": "中部", "end": "后部", "absent": "移除证据"}
st.set_page_config(page_title="检测与溯源实验结果", page_icon="📊")
st.title("实验结果")
cases_tab, review_tab, training_tab, context_tab, dialogue_tab = st.tabs(
    ["多样本核对", "低置信度复核", "训练样本量", "长文证据定位", "测试集对比"]
)


def percent(part, whole):
    return f"{part / whole:.1%}" if whole else "—"


def case_references(trial):
    references = {}
    for item in trial["items"]:
        label = item["citation"] or "未收录"
        references[item["id"]] = label if item["correct"] else "核对失败"
    return references


with cases_tab:
    st.subheader("一次问多个样本，回答会漏掉谁？")
    before = json.loads((RESULTS / "case_lists_previous.json").read_text(encoding="utf-8"))
    after = json.loads((RESULTS / "case_lists_current.json").read_text(encoding="utf-8"))
    old, new = before["metrics"], after["metrics"]
    st.write(f"同一批 {new['questions']} 道自编题，按提问顺序逐个核对编号、公开标注和引用。每题中重复的编号只计一次。")
    left, middle, right = st.columns(3)
    left.metric(f"正确引用（共 {new['indexed']} 次）", f"{old['correct_citations']} → {new['correct_citations']}")
    middle.metric(f"标明未收录（共 {new['absent']} 次）", f"{old['identified_absent']} → {new['identified_absent']}")
    right.metric(f"完整作答（共 {new['questions']} 题）", f"{old['complete']} → {new['complete']}")
    old_trials = {trial["question"]: trial for trial in before["trials"]}
    current_trials = {trial["question"]: trial for trial in after["trials"]}
    question = st.selectbox("选择核对问题", list(current_trials))
    former, latest = old_trials[question], current_trials[question]
    former_refs, latest_refs = case_references(former), case_references(latest)
    comparison = []
    for number in latest["ids"]:
        facts = after["labels"].get(str(number), ["未收录", "—"])
        comparison.append({"样本": str(number), "公开标注": facts[0], "家族或协作方式": facts[-1],
                           "更新前": former_refs.get(number, "未列出"), "更新后": latest_refs.get(number, "未列出")})
    st.table(pd.DataFrame(comparison).set_index("样本"))
    st.caption("“未列出”表示回答漏掉了该编号。“未收录”表示当前 5,120 份案例中查不到该编号。")
    with st.expander("查看两版实际回答"):
        st.markdown("**更新前**")
        st.text(former["answer"])
        st.markdown("**更新后**")
        st.text(latest["answer"])


with review_tab:
    st.subheader("哪些检测结果值得交给人复核？")
    st.write("冻结字符检测器。分数取三个写作类别中的最高值，低于门槛的文本转入人工复核。")
    data = load_scores(RESULTS / "review_scores.json.gz")
    left, right = st.columns(2)
    split = left.radio("完整测试集", list(data["splits"]), horizontal=True,
                       format_func=lambda s: f"测试 {s[-1].upper()}")
    threshold = right.select_slider("自动判定最低分数", data["thresholds"], value=0.7,
                                    format_func=lambda t: f"{t:.2f}" if t else "全部")
    rows = data["splits"][split]
    counts = summarize(rows, threshold)
    review_n = counts["n"] - counts["auto"]
    metrics = st.columns(3)
    metrics[0].metric("自动判定覆盖率", percent(counts["auto"], counts["n"]))
    metrics[1].metric("自动判定中的准确率", percent(counts["auto_correct"], counts["auto"]))
    metrics[2].metric("待人工复核", f"{review_n:,} 篇")
    mean, low, high = random_review(counts)
    st.write(f"全部 {counts['n']:,} 篇中有 {counts['errors']:,} 篇原判错误。"
             f"按当前门槛送审，队列包含 {counts['review_errors']:,} 篇原判错误。"
             f"随机抽同样多篇，预计包含 {mean:,.0f} 篇，95% 随机范围为 {low:,} 至 {high:,} 篇。")
    st.table(pd.DataFrame([
        {"真实类别": data["labels"][c["class"]], "总篇数": c["n"], "自动判定": c["auto"],
         "自动判对": c["auto_correct"], "自动判定中的准确率": percent(c["auto_correct"], c["auto"])}
        for c in counts["by_class"]
    ]).set_index("真实类别"))
    with st.expander("查看仍被自动判错的例子"):
        examples = []
        for label, name in enumerate(data["labels"]):
            selected = max((r for r in rows if r[1] == label and r[2] != label and r[3] >= threshold),
                           key=lambda r: (r[3], -r[0]), default=None)
            if selected:
                record_id, _, predicted, score = selected
                examples.append({"真实类别": name, "样本 ID": record_id,
                                 "模型判定": data["labels"][predicted], "分数": f"{score:.4f}"})
        if examples:
            st.table(pd.DataFrame(examples).set_index("真实类别"))
            st.caption("每个真实类别取分数最高的一篇误判，同分选编号最小者。")
        else:
            st.write("这一门槛下，自动判定的文本中没有误判。")
    st.image(str(RESULTS / "review_coverage.png"), use_container_width=True)

with training_tab:
    st.subheader("增加标注样本，哪项能力变化更大？")
    curve = json.loads((RESULTS / "learning_curve.json").read_text(encoding="utf-8"))
    st.write(f"在相同的 {curve['validation_n']:,} 篇验证文本上比较五档训练量。每档用三组抽样分别训练，"
             "词表和两个分类器都从该次训练样本重新拟合。")
    st.image(str(RESULTS / "learning_curve.png"), use_container_width=True,
             caption="每个点是三组抽样的均值，误差线从最小值延伸到最大值。")
    sizes = sorted({r["size"] for r in curve["trials"]})
    size = st.select_slider("查看该训练量的三次结果", sizes, value=1536, format_func=lambda n: f"{n:,} 篇")
    st.table(pd.DataFrame([
        {"抽样种子": str(r["seed"]), "检测 Macro-F1": f"{r['metrics']['detect_macro_f1']:.4f}",
         "溯源 Macro-F1": f"{r['metrics']['source_macro_f1']:.4f}",
         "联合得分": f"{r['metrics']['joint_score']:.4f}"}
        for r in curve["trials"] if r["size"] == size
    ]).set_index("抽样种子"))
    st.caption("溯源分数包含检测环节漏掉的机器文本。联合得分给检测 80% 权重、溯源 20% 权重。")

with context_tab:
    st.subheader("移动或删除证据，问答系统会怎样？")
    archives = {"核对对象和字段": "context_sweep_matched.json", "原版相似度检索": "context_sweep.json"}
    version = st.radio("检索方式", list(archives), horizontal=True)
    sweep = json.loads((RESULTS / archives[version]).read_text(encoding="utf-8"))
    trials = sweep["trials"]
    budgets = sorted({r["budget"] for r in trials})
    st.write("两个自编档案各有一个目标记录和两条相似记录。表中分子为答对的次数。移除证据后，正确行为是拒答。")
    matrix = []
    for budget in budgets:
        line = {"材料目标长度": f"{budget:,} token"}
        for key, name in POSITIONS.items():
            cell = [r for r in trials if r["budget"] == budget and r["position"] == key]
            line[name] = f"{sum(r['correct'] for r in cell)} / {len(cell)}"
        matrix.append(line)
    st.table(pd.DataFrame(matrix).set_index("材料目标长度"))
    left, right = st.columns(2)
    topic = left.selectbox("原始档案", list(sweep["cases"]), format_func={"archive": "批次档案", "instrument": "仪器校准"}.get)
    length = right.selectbox("材料目标长度", budgets, index=len(budgets)-1, format_func=lambda n: f"{n:,} token")
    position = st.radio("目标记录", list(POSITIONS), index=3, format_func=POSITIONS.get, horizontal=True)
    row = next(r for r in trials if (r["case"], r["budget"], r["position"]) == (topic, length, position))
    st.markdown(f"**问题**　{sweep['cases'][topic]['question']}")
    st.write(f"预期回答　{row['expected_answer']}")
    feedback = st.success if row["correct"] else st.warning
    feedback(f"系统实答　{row['answer']}")
    citation = row["citation"]
    location = "本次没有引用。"
    if citation.startswith("note-"):
        _, start, end = citation.split("-")
        location = f"引文在原文第 {int(start) + 1:,} 至 {int(end):,} 个字符。"
    processing = f"提示读入 {row['prompt_tokens']:,} token" if row["prompt_tokens"] else "在检索阶段直接拒答"
    st.caption(f"材料实长 {row['note_tokens']:,} token，{processing}。{location}")
    if row["verified"] and not row["correct"]:
        st.write("这句话可以在原文中找到，但它说的是另一条记录。逐字核对引文仍会漏掉对象错误。")
    with st.expander("查看材料中保留的两条相似记录"):
        for sentence in sweep["cases"][topic]["distractors"]:
            st.write(sentence)

def compare_replay():
    st.subheader("同时问测试 A 和 B，回答会漏掉哪一项？")
    before = json.loads((RESULTS / "split_comparisons_previous.json").read_text(encoding="utf-8"))
    after = json.loads((RESULTS / "split_comparisons_current.json").read_text(encoding="utf-8"))
    old, new = before["metrics"], after["metrics"]
    st.write(f"用同一份索引和模型回放 {new['questions']} 道自编题。"
             "每个子集单独核对，只有按顺序答全且引用或缺项说明正确，整题才算通过。")
    left, middle, right = st.columns(3)
    left.metric(f"引用正确（共 {new['available']} 项）", f"{old['correct_citations']} → {new['correct_citations']}")
    middle.metric(f"标明证据不足（共 {new['absent']} 项）", f"{old['identified_absent']} → {new['identified_absent']}")
    right.metric(f"完整作答（共 {new['questions']} 题）", f"{old['complete']} → {new['complete']}")
    previous = {trial["question"]: trial for trial in before["trials"]}
    current = {trial["question"]: trial for trial in after["trials"]}
    question = st.selectbox("选择对比问题", list(current), index=1)
    former, latest = previous[question], current[question]

    def references(trial):
        return {item["scope"]: (item["citation"] or "已说明证据不足") if item["correct"] else "核对失败"
                for item in trial["items"]}

    old_refs, new_refs = references(former), references(latest)
    st.table(pd.DataFrame([
        {"子集": SPLIT_LABELS[scope], "预期引用": key or "缺少对应证据",
         "更新前": old_refs.get(scope, "未列出"), "更新后": new_refs.get(scope, "未列出")}
        for scope, key in latest["expected"]
    ]).set_index("子集"))
    st.caption("未列出表示回答遗漏了该子集。缺少证据只说明当前证据卡没有这项记录。")
    for column, name, trial in zip(st.columns(2), ("更新前", "更新后"), (former, latest)):
        column.markdown(f"**{name}**")
        column.write(trial["answer"].replace("\n", "\n\n"))


def followup_replay():
    st.subheader("只问“那测试 A 呢？”，系统还能答对原来的指标吗？")
    previous = json.loads((RESULTS / "followups_previous.json").read_text(encoding="utf-8"))
    current = json.loads((RESULTS / "followups_current.json").read_text(encoding="utf-8"))
    old_turns = {turn["turn"]: turn for turn in previous["turns"]}
    conversations = {}
    for turn in current["turns"]:
        group, _ = turn["turn"].split(".")
        conversations.setdefault(group, []).append(turn)
    st.write(f"同一模型和索引回放了 {len(conversations)} 组自编对话，共 {len(old_turns)} 轮。"
             f"更新前答对 {previous['metrics']['correct_answers']} 轮，更新后答对 {current['metrics']['correct_answers']} 轮。")
    group = st.selectbox("选择对话", list(conversations), index=2,
                         format_func=lambda key: conversations[key][0]["question"])
    turns = conversations[group]
    step = st.radio("查看轮次", range(len(turns)), index=min(1, len(turns) - 1),
                    format_func=lambda n: f"第 {n + 1} 轮", horizontal=True)
    if step:
        st.caption("此前提问　" + " → ".join(row["question"] for row in turns[:step]))
    row = turns[step]
    st.markdown(f"**本轮问题**　{row['question']}")
    expected = row["expected"]
    st.write(f"预期引用　{expected}" if expected else "预期结果　现有证据不足，应当拒答。")
    for column, name, result in zip(st.columns(2), ("更新前", "更新后"), (old_turns[row["turn"]], row)):
        column.markdown(f"**{name}**")
        feedback = column.success if result["correct"] and result["citation"] == expected else column.warning
        feedback(result["answer"])
        column.caption(f"引用　{result['citation'] or '无'}")


with dialogue_tab:
    mode = st.radio("提问方式", ["同时问多个子集", "跨测试集追问"], horizontal=True)
    if mode == "同时问多个子集":
        compare_replay()
    else:
        followup_replay()
