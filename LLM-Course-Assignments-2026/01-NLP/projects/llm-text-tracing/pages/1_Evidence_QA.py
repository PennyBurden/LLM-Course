import os
from pathlib import Path

import pandas as pd
import streamlit as st

from qa.engine import answer
from qa.index import EvidenceIndex
from qa.score_table import score_rows
from rag_qa import DEFAULT_INDEX

st.set_page_config(page_title="溯源证据问答", page_icon="📖")
st.title("溯源证据问答")
st.write("一次比较多个测试集的同一指标，或按样本编号查询公开标注。每条回答都可以单独核对出处。")
st.page_link("pages/2_实验结果.py", label="查看测试集对比与多样本核对实验")
path = Path(os.environ.get("TRACE_QA_INDEX", DEFAULT_INDEX))
if not (path / "manifest.json").is_file():
    st.info("先在项目根目录运行 python rag_qa.py build --data data/dataset.zip，然后刷新页面。")
    st.stop()


@st.cache_resource
def load_index(directory, modified):
    return EvidenceIndex(directory)


@st.cache_resource
def load_generator(directory):
    from qa.generator import EvidenceGenerator
    return EvidenceGenerator(directory)


def show(row):
    with st.chat_message("user"):
        st.text(row["question"])
    with st.chat_message("assistant"):
        splits = row.get("splits", [])
        scores = score_rows(splits)
        if scores:
            st.markdown("**联合得分对比**")
            st.table(pd.DataFrame(scores).set_index("子集"))
            st.caption("差值用首尾方案减去字符基线，按原始分数相减后保留四位小数。正值表示首尾方案得分更高。")
        for item in splits or row.get("cases", [row]):
            if item.get("missing") or (splits and not item["verified"]):
                st.info(item["answer"])
                continue
            if not scores:
                st.text(item["answer"])
            if item["verified"]:
                with st.expander(f"已核对引用 · {item['title']}", expanded=item is row):
                    st.caption(f"证据编号　{item['citation']}")
                    st.text(item["excerpt"])
                    if item["url"]:
                        st.link_button("打开原始资料", item["url"])


turns = st.session_state.setdefault("qa_turns", [])
with st.expander("补充自己的材料"):
    notes = st.text_area("材料全文将随本轮问题传入模型", key="qa_notes", height=140)
    st.caption("问题、材料、最近四轮对话和答案共支持 49,152 个 token。")
if turns and st.button("清空本次对话"):
    turns.clear()
for turn in turns:
    show(turn)
question = st.chat_input("试着问「测试 A、B 和验证集的联合得分分别是多少？」")
if question:
    try:
        with st.spinner("正在检索证据并核对引用"):
            evidence = load_index(path, (path / "manifest.json").stat().st_mtime_ns)
            row = answer(evidence, load_generator(os.environ.get("QWEN_MODEL_DIR")), question, turns, notes)
        turns.append(row)
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))
