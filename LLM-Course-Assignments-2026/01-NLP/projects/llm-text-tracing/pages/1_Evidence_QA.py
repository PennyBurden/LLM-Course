import os
from pathlib import Path

import streamlit as st

from qa.engine import answer
from qa.index import EvidenceIndex
from rag_qa import DEFAULT_INDEX

st.set_page_config(page_title="溯源证据问答", page_icon="📖")
st.title("溯源证据问答")
st.write("可同时查询多个样本的公开标注，也可询问检测方法和实验得分。")
st.page_link("pages/2_实验结果.py", label="查看多样本核对与其他实验结果")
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
        for item in row.get("cases", [row]):
            if item.get("missing"):
                st.info(item["answer"])
                continue
            st.text(item["answer"])
            if item["verified"]:
                with st.expander(f"已核对引用 · {item['title']}", expanded="cases" not in row):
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
question = st.chat_input("试着问「样本 50、63 和 340 的写作方式有什么区别？」")
if question:
    try:
        with st.spinner("正在检索证据并核对引用"):
            evidence = load_index(path, (path / "manifest.json").stat().st_mtime_ns)
            row = answer(evidence, load_generator(os.environ.get("QWEN_MODEL_DIR")), question, turns, notes)
        turns.append(row)
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))
