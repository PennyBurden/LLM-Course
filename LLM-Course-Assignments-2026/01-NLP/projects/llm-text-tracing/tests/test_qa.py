import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qa.engine import REFUSAL, answer, case_numbers, note_hits, retrieve
from qa.index import EvidenceIndex, build
from rag_eval import measure


class QuoteFirst:
    def choose(self, prompt, passages):
        return 0, passages[0]["answer"], len(prompt)


class EvidenceQATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        folder = Path(cls.temp.name) / "index"
        docs = [
            ("a", "fact", "A", "测试 A 字符基线联合得分", "测试 A 联合得分为 0.6706。", "local", "A 组结果。"),
            ("b", "fact", "B", "测试 B 字符基线联合得分", "测试 B 联合得分为 0.5548。", "local", "B 组结果。"),
            ("b-misses", "fact", "B", "测试 B 纯机器漏检篇数", "测试 B 漏检了 71 篇纯机器文本。", "local", "漏检记录。"),
            ("case-63", "case", "", "训练案例 63", "案例 63 的家族为 Google。", "local", "原文证据。"),
            ("case-630", "case", "", "训练案例 630", "案例 630 的家族为 Moonshot。", "source-630", "第二段原文。"),
            ("formula", "fact", "", "评分公式", "联合得分等于 0.6 乘检测分，加上 0.4 乘溯源分。", "local", "评分记录。"),
            ("backbone", "fact", "", "默认检测器的基础模型", "默认检测器选用 MapleLM。", "local", "模型记录。"),
            ("optimizer", "fact", "", "默认检测器的训练设置", "默认检测器的优化器为 SGD。", "local", "训练记录。"),
            ("learning-rate", "fact", "", "四段模型的学习率", "四段模型的学习率为 0.003。", "local", "四段训练记录。"),
        ]
        with patch("qa.index.documents", return_value=iter(docs)):
            build("unused", folder)
        cls.index = EvidenceIndex(folder)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_case_followup_and_unknown_id(self):
        row = answer(self.index, QuoteFirst(), "案例63是什么家族？")
        self.assertTrue(row["verified"])
        self.assertEqual(answer(self.index, QuoteFirst(), "那它是哪一家的？", [row])["citation"], "case-63")
        self.assertEqual(answer(self.index, QuoteFirst(), "案例999的家族？", [row])["answer"], REFUSAL)

    def test_case_lists_keep_mention_order_and_ignore_unrelated_numbers(self):
        self.assertEqual(case_numbers("第 630 号样本和 ID:００６３、72、630 与 #4"), [630, 63, 72, 4])
        self.assertEqual(case_numbers("样本63，2026 年采集的吗？"), [63])
        self.assertEqual(case_numbers("样本 63 和 93% 的文本有什么区别？"), [63])
        self.assertEqual(case_numbers("四段采样共 64 个 token，头尾各取 16 个吗？"), [])

    def test_multiple_cases_preserve_missing_slots_and_followup_positions(self):
        generator = QuoteFirst()
        row = answer(self.index, generator, "样本 999、630、63 和 630 各是哪家？")
        items = row["cases"]
        self.assertEqual([item["id"] for item in items], [999, 630, 63])
        self.assertEqual([item["citation"] for item in items], ["", "case-630", "case-63"])
        self.assertTrue(items[0]["missing"])
        self.assertIn("999", items[0]["answer"])
        self.assertEqual(items[0]["prompt_tokens"], 0)
        self.assertEqual((items[1]["url"], items[1]["excerpt"]), ("source-630", "第二段原文。"))
        self.assertEqual(row["retrieved"], ["case-630", "case-63"])
        self.assertEqual(answer(self.index, generator, "那第二个呢？", [row])["citation"], "case-630")
        self.assertEqual(answer(self.index, generator, "最后一条的家族呢？", [row])["citation"], "case-63")
        for question in ("第一个呢？", "第 4 个呢？", "那它呢？"):
            self.assertEqual(answer(self.index, generator, question, [row])["answer"], REFUSAL)
        self.assertEqual(answer(self.index, generator, "样本 63 和 630 的作者姓名？")["answer"], REFUSAL)
        self.assertEqual(answer(self.index, generator, "样本 63、630 的标注", improved=False).get("cases"), None)

    def test_a_mismatched_quote_only_invalidates_its_own_case(self):
        generator = QuoteFirst()
        wrong = self.index.lookup("case-63")["answer"]
        with patch.object(generator, "choose", return_value=(0, wrong, 14)):
            result = answer(self.index, generator, "案例 63 与 630 的标注？")
        first, second = result["cases"]
        self.assertEqual(first["citation"], "case-63")
        self.assertFalse(second["verified"])
        self.assertFalse(second["missing"])
        self.assertEqual((second["citation"], second["excerpt"], second["url"]), ("", "", ""))
        self.assertNotIn("Google", second["answer"])
        self.assertFalse(result["verified"])
        self.assertEqual(result["prompt_tokens"], 28)

    def test_followup_overrides_previous_split(self):
        row = answer(self.index, QuoteFirst(), "测试 A 的联合得分？")
        self.assertEqual(row["citation"], "a")
        self.assertEqual(answer(self.index, QuoteFirst(), "那换成 B 呢？", [row])["citation"], "b")
        self.assertFalse(retrieve(self.index, "测试 B 四段模型误报几篇？", [], "", True))

    def test_switches_preserve_the_metric_through_a_refusal_and_a_topic_change(self):
        history = []
        for question, expected in [
            ("测试 B 漏检了多少篇纯机器文本？", "b-misses"),
            ("那换成 A 呢？", ""),
            ("验证集呢？", ""),
            ("回到测试Ｂ呢？", "b-misses"),
            ("那测试 B 的字符基线总分是多少？", "b"),
            ("再看 A 呢？", "a"),
        ]:
            with self.subTest(question=question):
                row = answer(self.index, QuoteFirst(), question, history)
                self.assertEqual(row["citation"], expected)
                self.assertEqual(row["verified"], bool(expected))
                history.append(row)

    def test_switch_needs_a_scoped_subject_and_keeps_evidence_attributes(self):
        cases = [
            [],
            [{"question": "样本 63 属于哪一家？", "citation": "case-63"}],
            [{"question": "测试 B 的样本 999 属于哪一家？", "citation": ""}],
            [{"question": "测试 B 的累计下载量是多少？", "citation": ""}],
            [{"question": "材料中测试 B 的结果如何？", "citation": "note-0-10"}],
            [{"question": "测试 B 有几篇没认出来？", "citation": "b-misses"}],
        ]
        for history in cases:
            with self.subTest(history=history):
                self.assertEqual(retrieve(self.index, "那么，如果换成测试 A 呢？", history, "", True), [])

        history = [{"question": "测试 A 漏检了几篇纯机器文本？", "citation": ""}]
        self.assertEqual(retrieve(self.index, "那 B 呢？", history, "", True)[0]["id"], "b-misses")

    def test_personal_notes_offsets_and_quote_verification(self):
        notes = "其他内容。\n  档案批次代号是青竹。"
        query = "材料的档案批次代号是什么？"
        hit = note_hits(query, notes)[0]
        _, lo, hi = hit["id"].split("-")
        self.assertEqual(notes[int(lo):int(hi)], hit["answer"])
        row = answer(self.index, QuoteFirst(), query, notes=notes)
        self.assertEqual(row["answer"], hit["answer"])
        generator = QuoteFirst()
        generator.choose = lambda prompt, passages: (0, "未经证实的内容", 20)
        self.assertEqual(answer(self.index, generator, query, notes=notes)["answer"], REFUSAL)

    def test_named_identifier_must_belong_to_the_same_record(self):
        question = "请问根据材料，A-7 探头的出厂编码是多少？"
        distractors = "A-7 探头的出厂编码是什么？A-7 探头已入库，XA-7 探头的出厂编码为 Q-11。A-7 探头的送检编码为 K-05。"
        target = "Ａ-７ 探头的出厂编码：B-42。"
        notes = distractors + "\n  " + target
        row = answer(self.index, QuoteFirst(), question, notes=notes)
        start = notes.index(target)
        self.assertEqual((row["answer"], row["citation"]), (target, f"note-{start}-{start + len(target)}"))
        generator = QuoteFirst()
        with patch.object(generator, "choose", side_effect=AssertionError("拒答不应调用模型")):
            for text in (distractors, notes + "\nA-7 探头的出厂编码是 B-43。", notes + "\nA-7 探头的出厂编码是 b-42。"):
                row = answer(self.index, generator, question, notes=text)
                self.assertEqual((row["answer"], row["citation"]), (REFUSAL, ""))

    def test_calculation_separates_missing_citation_and_wrong_answer(self):
        turns = [
            {"expected": "a", "citation": "a", "correct": True, "verified": True, "retrieved": ["a"]},
            {"expected": "b", "citation": "", "correct": False, "verified": False, "retrieved": []},
            {"expected": "", "citation": "a", "correct": False, "verified": True, "retrieved": ["a"]},
        ]
        metrics = measure(turns)
        self.assertEqual(metrics["citation_micro_f1"], 0.5)
        self.assertEqual(metrics["unsupported_per_answer"], 0.5)
        self.assertEqual(metrics["answer_accuracy"], 1 / 3)

    def test_fact_fields_select_evidence_and_use_the_values_in_the_index(self):
        for question, citation, fact in [
            ("联合评估中分类和来源各乘什么系数？", "formula", "0.6"),
            ("默认的检测器用什么模型？", "backbone", "MapleLM"),
            ("默认检测器用什么优化器？", "optimizer", "SGD"),
        ]:
            with self.subTest(question=question):
                row = answer(self.index, QuoteFirst(), question)
                self.assertEqual(row["citation"], citation)
                self.assertIn(fact, row["answer"])
                self.assertTrue(row["verified"])
        # A relevant field can occur below the original top-k cutoff.
        ranked = self.index.ranked("默认检测器的基础模型", True, kind="fact", limit=1)
        self.assertEqual(ranked[0]["id"], "backbone")
        filtered = self.index.ranked("默认检测器的基础模型", True, kind="fact", limit=1,
                                     required_fields=(("优化器",),))
        self.assertEqual(filtered[0]["id"], "optimizer")

    def test_configuration_fields_require_one_matching_source_and_respect_notes(self):
        for question in ("默认检测器的学习率是多少？", "默认检测器的优化器和学习率是什么？"):
            row = answer(self.index, QuoteFirst(), question)
            self.assertEqual((row["answer"], row["citation"], row["prompt_tokens"]), (REFUSAL, "", 0))
        notes = "默认检测器的学习率为 0.025。"
        row = answer(self.index, QuoteFirst(), "补充材料里默认检测器的学习率是多少？", notes=notes)
        self.assertEqual((row["answer"], row["citation"]), (notes, f"note-0-{len(notes)}"))
