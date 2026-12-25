"""Resolve conversational scope, retrieve evidence, then verify a generated quotation."""
import re

from .index import clean

REFUSAL = "现有资料没有足够证据回答这个问题。"
CASE = re.compile(
    r"(?:案例|样本|编号|记录|(?<![a-z])(?:case|id))\s*[-#:]?\s*(\d+)"
    r"|(?:第\s*)?(\d+)\s*号(?:案例|样本|记录)", re.I
)
NEXT_CASE = re.compile(
    r"\s*(?:、|,|和|与|以及|及|跟|/)\s*#?\s*(\d+)"
    r"(?!\d|\.\d|\s*(?:%|年|月|天|篇|条|个|字|类|次|分之|token))", re.I
)
CASE_POSITION = re.compile(
    r"^(?:那(?:么)?|请问|再看)?\s*(?:第\s*(\d+|[一二三四五六七八九十])|最后一)\s*(?:个|条|篇|份)"
    r"(?=\s*(?:样本|案例|记录|文本|的|呢|是|属于|来自|[?。]|$))"
)
SPLIT_NAME = r"(?:测试|评测|测评)(?:子集|集)?"
SPLIT = re.compile(rf"(?:{SPLIT_NAME}|换成|那么|那|改看|换到|在)\s*([AB])(?=[^a-z]|$)", re.I)
FOLLOW = re.compile(r"^(那|那么|它|这条|这个|上面|刚才|再问|其中|换成|还有|这个数|如果换)")
SPLIT_LABELS = {"A": "测试 A", "B": "测试 B", "DEV": "验证子集"}
EXPLICIT_SPLIT = re.compile(rf"{SPLIT_NAME}\s*[AB](?![a-z])|验证(?:子集|集)", re.I)
SPLIT_LIST = re.compile(
    rf"(?:{SPLIT_NAME}\s*[AB](?![a-z0-9])|验证(?:子集|集))"
    r"(?:\s*(?:、|,|和|与|以及|及|跟|/)\s*[AB](?![a-z0-9]))*", re.I
)
SPLIT_SWITCH = re.compile(
    r"(?:(?:那(?:么)?|如果|请|再|而|若)[,，]?)*"
    r"(?:切换到|切换回|换成|换到|换回|回到|改看|改成|改为|看看|看|在|是)?"
    rf"(?:(?:{SPLIT_NAME})?([AB])|验证(?:子集|集))"
    r"(?:上|中)?(?:的?结果)?(?:如何|怎么样|怎样)?(?:呢|吗)?[?。.!]*", re.I
)
ID_FIELD = r"(?:编号|代号|编码|批号)"
NOTE_ID_QUERY = re.compile(
    r"(?:请问)?(?:根据|在)?(?:这份|这段|上述)?(?:补充材料|材料|原文|笔记|文档)(?:中|里|内)?的?[,、]?"
    rf"([^,;!?。]+)的([\w-]*{ID_FIELD})(?:是|为)?(?:什么|多少|哪一个|哪个)[呢吗]?[?。]?"
)
NOTE_ID_ASSIGNMENT = re.compile(rf"(.+?{ID_FIELD})\s*(?:[是为]\s*:?|[:=])\s*([^\s:。!?;,=][^:。!?;,=]*)")
UNRECORDED = re.compile(
    r"真实姓名|作者姓名|学号|身份证|手机号|家庭住址|精确版本|具体版本号|排行榜|榜单"
    r"|全量.{0,8}(得分|分数|准确率)|训练.{0,6}(费用|花费)|电费|经费|成本|千瓦时|耗电|人民币|采集日期|采集时间"
)
ALIASES = {"总分": " 联合得分", "总成绩": " 联合得分", "分数": " 得分", "误伤": " 误报",
           "误判成协作": " 误报", "找出": " 检出", "占比": " 权重", "头尾": " 首尾",
           "验证集": " 验证子集", "模型厂商": " 家族", "多少种": " 清单", "窗口": " 采样"}
COMPARISON_METRICS = (
    ("误报", "误伤", "错报"), ("漏检", "漏掉"), ("召回", "检出", "找出"),
    ("联合得分", "联合成绩", "总分", "总成绩"),
)
EXPERIMENT_ATTRIBUTES = COMPARISON_METRICS + (
    ("四段", "相邻差异"), ("纯机器", "纯机写"), ("首尾", "头尾"), ("等长", "双窗口"),
    ("误报率",), ("漏检率",), ("准确率",),
)
SCORE_SUBJECT = re.compile(
    r"联合(?:评分|评估|评测|得分|成绩)|(?:检测|分类).{0,12}(?:来源|溯源)"
    r"|(?:来源|溯源).{0,12}(?:检测|分类)|(?:本项目|本实验|赛题).{0,8}(?:评分|总分|总成绩)"
)
WEIGHT_QUESTION = re.compile(r"权重|系数|比重|占比|比例|各占|几成|加权|各乘|怎么算|怎么计算|如何计算|公式")
MODEL_NAME_QUESTION = re.compile(
    r"(?:什么|哪一?[款种个]?)(?:开源|预训练|基础|大|语言)*(?:模型(?!权重)|基座|底座)"
    r"|(?:模型|基座|底座)的?(?:名称|名字|叫|是什么|是哪)"
)
CONFIG_FIELDS = (
    (r"学习率|learning rate", ("学习率", "learning rate")),
    (r"优化器|优化算法|optimizer", ("优化器", "优化算法", "optimizer")),
    (r"层数|多少层|几层|多少个隐藏层", ("隐藏层", "层数")),
    (r"(?:权重|模型)文件.{0,6}(?:大小|多大)", ("文件大小", "权重大小", "文件体积")),
)


def case_numbers(question):
    """Read explicit IDs and adjacent list items, keeping the first mention of each."""
    text = clean(question)
    numbers = []
    for match in CASE.finditer(text):
        numbers.append(int(match[1] or match[2]))
        while match := NEXT_CASE.match(text, match.end()):
            numbers.append(int(match[1]))
    return list(dict.fromkeys(numbers))


def requested_fact_fields(question):
    """Each group lists equivalent ways a fact card can name one requested attribute."""
    fields = [terms for pattern, terms in CONFIG_FIELDS if re.search(pattern, question, re.I)]
    default_detector = ("默认" in question and "检测" in question) or "首尾" in question or "头尾" in question
    if default_detector:
        if MODEL_NAME_QUESTION.search(question):
            fields.append(("冻结模型", "预训练模型", "模型名称", "基座模型", "底座模型", "基础模型"))
        if fields:
            fields.append(("默认检测器", "默认的检测器", "首尾检测", "首尾模型", "默认首尾", "默认检测模型"))
    if SCORE_SUBJECT.search(question) and WEIGHT_QUESTION.search(question):
        fields.append(("评分公式", "评分系数", "评分权重", "联合得分等于"))
    return fields


def scope_of(text):
    match = SPLIT.search(text)
    if match:
        return match.group(1).upper()
    if "验证" in text and not re.search(r"划分|训练池|验证池|预留", text):
        return "DEV"
    return ""


def switch_scope(question):
    match = SPLIT_SWITCH.fullmatch(clean(question).replace(" ", ""))
    return (match[1] or "DEV").upper() if match else ""


def has_metric(text):
    return any(term in text for group in COMPARISON_METRICS for term in group)


def split_request(question):
    """Read named splits and adjacent A/B shorthand, leaving one shared subject."""
    scopes = []

    def collect(match):
        if match[0].startswith("验证"):
            scopes.append("DEV")
        scopes.extend(re.findall("[AB]", match[0].upper()))
        return " "

    subject = SPLIT_LIST.sub(collect, clean(question)).strip()
    if not has_metric(subject) and not re.search(r"分类|溯源|检测分|单项|[Ff]1", subject):
        subject = re.sub(r"得分|分数|成绩", "联合得分", subject)
    return list(dict.fromkeys(scopes)), subject


def experiment_subject(index, history):
    """A sequence of dataset names refers back to the last substantive question."""
    for turn in reversed(history):
        question = turn["question"]
        if switch_scope(question):
            continue
        if turn.get("splits"):
            return split_request(question)[1], ""
        citation = turn.get("citation")
        if citation:
            source = index.lookup(citation)
            if source and source["kind"] == "fact" and source["scope"] in SPLIT_LABELS:
                return EXPLICIT_SPLIT.sub(" ", question), EXPLICIT_SPLIT.sub(" ", source["title"])
        elif (scope_of(question) and not CASE.search(clean(question))
              and any(term in question for group in EXPERIMENT_ATTRIBUTES for term in group)):
            # A missing result in one split does not rule out the same metric in another.
            return EXPLICIT_SPLIT.sub(" ", question), ""
        break
    return "", ""


def note_hits(question, text, record_keys=()):
    """Keep the original character span so the model's quote can be verified after decoding."""
    normalized = clean(question).lower()
    query = {normalized[i:i + 2] for i in range(len(normalized) - 1)}
    hits, seen = [], set()
    record_value = None
    clauses = r"[^。！？!?，,；;\n]+[。！？!?，,；;]?" if record_keys else r"[^。！？!?\n]+[。！？!?]?"
    for match in re.finditer(clauses, text):
        for offset in range(0, len(match[0]), 400):
            part = match[0][offset:offset + 400]
            answer = part.strip()
            if len(answer) < 2 or answer in seen:
                continue
            normalized_answer = clean(answer)
            if record_keys:
                # Bind the named field to its owner within one clause, before ranking similar records.
                assignment = NOTE_ID_ASSIGNMENT.match(normalized_answer) if offset == 0 else None
                if (not assignment or normalized_answer.endswith("?")
                        or assignment[1].lower().replace(" ", "") not in record_keys):
                    continue
                found = assignment[2].strip()
                if record_value is not None and found != record_value:
                    return []
                record_value = found
            seen.add(answer)
            value = normalized_answer.lower()
            grams = {value[i:i + 2] for i in range(len(value) - 1)}
            common = len(grams & query)
            if common < 2:
                continue
            start = match.start() + offset + len(part) - len(part.lstrip())
            end = start + len(answer)
            score = common / max(1, (len(query) * len(grams)) ** 0.5)
            hits.append({"id": f"note-{start}-{end}", "kind": "note", "scope": "",
                         "title": f"补充材料第 {start + 1} 至 {end} 字符", "answer": answer,
                         "body": answer, "url": "", "score": score})
    return sorted(hits, key=lambda h: -h["score"])[:5]


def retrieve(index, question, history, notes, improved, *, numbers=None):
    if not improved:
        return index.ranked(question, False)
    previous = history[-1] if history else {}
    scope = scope_of(question)
    follow = bool(previous and FOLLOW.search(question))
    target = switch_scope(question)
    context = ""
    if target:
        question, title = experiment_subject(index, history)
        if not question:
            return []
        scope = target
        context = f" {SPLIT_LABELS[target]} {title}"
        follow = False
    elif notes:
        key = NOTE_ID_QUERY.fullmatch(clean(question).lower().replace(" ", ""))
        if key:
            owner, field = key.groups()
            return note_hits(question, notes, (owner + "的" + field, owner + field))
        local = note_hits(question, notes)
        if local and local[0]["score"] >= 0.17:
            return local
    if UNRECORDED.search(question):
        return []
    if numbers is None:
        numbers = case_numbers(question)
    if numbers:
        return [hit for number in numbers if (hit := index.lookup(f"case-{number}"))]
    if not scope and previous.get("cases"):
        cases = previous["cases"]
        position = CASE_POSITION.match(clean(question))
        if position:
            label = position[1] or str(len(cases))
            n = int(label) if label.isdigit() else "一二三四五六七八九十".index(label) + 1
            if not 1 <= n <= len(cases):
                return []
            hit = index.lookup(f"case-{cases[n - 1]['id']}")
            return [hit] if hit else []
        if re.search(r"^(?:那(?:么)?)?(?:它|这条|这个样本|该样本)", question):
            return []
    if follow and not scope and previous.get("citation", "").startswith("case-"):
        hit = index.lookup(previous["citation"])
        return [hit] if hit else []
    query = question + context
    if follow:
        prior_question = previous["question"]
        previous_doc = index.lookup(previous["citation"]) if previous.get("citation") else None
        scope = scope or (previous_doc or {}).get("scope") or scope_of(prior_question)
        # Keep the subject of the previous turn, remove its old A/B scope.
        query += " " + SPLIT.sub("", prior_question)
        if previous_doc and len(question) <= 12:
            query += " " + SPLIT.sub("", previous_doc["title"])
    for word, expanded in ALIASES.items():
        if word in query:
            query += expanded
    kind = "case" if re.search(r"(找|举|搜索|检索).{0,5}(案例|原文|例子)", question) else "fact"
    fields = requested_fact_fields(question) if kind == "fact" else []
    if fields:
        query += " " + " ".join(terms[0] for terms in fields)
    if scope and kind == "fact":
        # The method and metric must come from the same record, even before the top-k cutoff.
        attributes = question + context
        fields.extend(group for group in EXPERIMENT_ATTRIBUTES if any(term in attributes for term in group))
    hits = index.ranked(query, True, kind=kind, scope=scope, required_fields=fields)
    if kind == "fact" and not scope and hits:
        if re.search(r"错过|漏掉|错认|漏检", question) and re.search(r"影响|计分|错误|假阴性", question):
            hits = [h for h in hits if "假阴性" in h["answer"]]
        # Vectorization discards unseen terms. Count actual informative overlap too.
        subject = re.sub(r"是多少|是什么|有多少|请问|现在|怎么|如何|可以|是否|多少|什么|的|了|吗|呢", " ", query.lower())
        pairs = {s[i:i+2] for s in re.findall(r"[\w]+", subject) for i in range(len(s)-1)}
        hits = [h for h in hits if any(s in (h["title"] + h["answer"]).lower() for s in pairs)]
    return hits if hits and hits[0]["score"] >= 0.095 else []


def quote_one(index, generator, question, history, notes, hits):
    result = {"question": question, "answer": REFUSAL, "citation": "", "title": "", "url": "",
              "excerpt": "", "prompt_tokens": 0, "retrieved": [p["id"] for p in hits], "verified": False}
    if not hits:
        return result
    passages = hits[:3]
    sources = "\n".join(f"〔{p['id']}〕{p['title']}。{p['answer']}" for p in passages)
    dialogue = "\n".join("用户：" + t["question"] + "\n回答：" + t["answer"] for t in history[-4:])
    prompt = ("以下是有关生成文本检测与溯源的资料。请摘录回答问题的原句。\n"
              + ("补充材料全文：\n" + notes + "\n" if notes else "")
              + "备选证据：\n" + sources + "\n" + dialogue + "\n问题：" + question + "\n答：")
    selected, quote, count = generator.choose(prompt, passages)
    hit = passages[selected]
    if hit["kind"] == "note":
        _, lo, hi = hit["id"].split("-")
        verified = notes[int(lo):int(hi)] == quote
    else:
        original = index.lookup(hit["id"])
        verified = original is not None and original["answer"] == quote
    result["prompt_tokens"] = count
    if verified:
        result.update(answer=quote, citation=hit["id"], title=hit["title"], url=hit["url"],
                      excerpt=hit["body"], verified=True)
    return result


def grouped_answer(question, group, items, retrieved):
    return {"question": question, "answer": "\n".join(item["answer"] for item in items),
            group: items, "citation": "", "title": "", "url": "", "excerpt": "",
            "verified": all(item["verified"] for item in items), "retrieved": retrieved,
            "prompt_tokens": sum(item["prompt_tokens"] for item in items)}


def compare_splits(index, generator, question, history, notes, scopes, subject):
    items, retrieved = [], []
    for scope in scopes:
        label = SPLIT_LABELS[scope]
        # Do not let a previous turn or another split supply the scope of this search.
        query = f"{label} {subject}"
        hits = retrieve(index, query, (), "", True)
        hits = [h for h in hits if h["kind"] == "fact" and h["scope"] == scope]
        item = quote_one(index, generator, query, history, notes, hits)
        retrieved.extend(item.pop("retrieved"))
        item.pop("question")
        if not hits:
            item["answer"] = f"{label} 的现有证据卡未提供这一项结果。"
        elif not item["verified"]:
            item["answer"] = f"{label} 的引用未通过核对。"
        items.append(dict(item, scope=scope, missing=not hits))
    return grouped_answer(question, "splits", items, retrieved)


def answer(index, generator, question, history=(), notes="", improved=True):
    if not question.strip():
        raise ValueError("请输入问题")
    numbers = case_numbers(question) if improved else []
    if improved and not numbers and not UNRECORDED.search(question):
        scopes, subject = split_request(question)
        if len(scopes) > 1:
            if notes:
                hits = retrieve(index, question, history, notes, True, numbers=numbers)
                if hits and hits[0]["kind"] == "note":
                    return quote_one(index, generator, question, history, notes, hits)
            if has_metric(subject):
                return compare_splits(index, generator, question, history, notes, scopes, subject)
            return quote_one(index, generator, question, history, notes, [])
    hits = retrieve(index, question, history, notes, improved, numbers=numbers)
    if len(numbers) < 2 or UNRECORDED.search(question) or (hits and hits[0]["kind"] != "case"):
        return quote_one(index, generator, question, history if improved else (), notes, hits)

    # Verify each record separately so one missing or mismatched quote cannot hide the others.
    sources = {hit["id"]: hit for hit in hits}
    cases = []
    for number in numbers:
        source = sources.get(f"case-{number}")
        prompt = f"{question}\n本次只核对样本 {number}。"
        item = quote_one(index, generator, prompt, history, notes, [source] if source else [])
        if not source:
            item["answer"] = f"样本 {number} 未收录在当前案例库中。"
        elif not item["verified"]:
            item["answer"] = f"样本 {number} 的引用未通过核对。"
        cases.append({"id": number, "missing": source is None, "answer": item["answer"],
                      "citation": item["citation"], "verified": item["verified"], "url": item["url"],
                      "title": item["title"], "excerpt": item["excerpt"], "prompt_tokens": item["prompt_tokens"]})

    return grouped_answer(question, "cases", cases, list(sources))
