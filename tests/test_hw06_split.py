"""在仓库根目录运行 python -m unittest discover -s tests -p test_hw06_split.py。"""

import unittest

from RAG.RAG.steps.step2_my_split import overlap_spans, split_text


class SplitTextTests(unittest.TestCase):
    def test_blank_input_has_no_chunks(self):
        for text in ("", " \t\n  ", "\r\n\r\n　"):
            with self.subTest(text=text):
                self.assertEqual(split_text(text, 50, 5), [])

    def test_short_paragraph_keeps_sentence_punctuation_and_single_newlines(self):
        self.assertEqual(
            split_text("  甲。乙！\n丙\n  \n\n 丁  ", 50, 0),
            ["甲。乙！\n丙\n丁"],
        )

    def test_minimum_size_includes_the_joining_newline(self):
        text = "甲" * 23 + "\n\n" + "乙" * 26
        self.assertEqual(split_text(text, 0, 0), ["甲" * 23 + "\n" + "乙" * 26])
        self.assertEqual(split_text(text + "乙", 1, -3), ["甲" * 23, "乙" * 27])

    def test_long_paragraph_splits_after_each_supported_terminator(self):
        for stop in "。！？!?；;….":
            with self.subTest(stop=stop):
                first, second = "甲" * 30 + stop, "乙" * 20
                self.assertEqual(split_text(first + second, 50, 0), [first, second])

    def test_overflow_carries_the_previous_suffix(self):
        first, second = "甲" * 35 + "上下文", "乙" * 30
        chunks = split_text(first + "\n\n" + second, 50, 3)
        self.assertEqual(chunks, [first, "上下文\n" + second])
        self.assertEqual(overlap_spans(chunks, 3), ["[35,38)->[0,3)"])

    def test_carry_overflow_emits_full_chunk_then_reuses_remainder(self):
        first, second = "甲" * 45, "乙" * 47
        self.assertEqual(
            split_text(first + "\n\n" + second + "\n\n丙", 50, 10),
            [first, "甲" * 10 + "\n" + "乙" * 39, "乙" * 8 + "\n丙"],
        )

    def test_long_unbroken_text_uses_size_minus_overlap_stride(self):
        text = "".join(chr(0x4E00 + i) for i in range(75))
        self.assertEqual(
            split_text(text, 50, 10),
            [text[:50], text[40:50] + "\n" + text[40:]],
        )
        self.assertEqual(split_text(text, 50, 0), [text[:50], text[50:]])

    def test_overlap_at_or_above_size_is_capped_and_progresses(self):
        text = "甲" * 50 + "乙"
        capped = split_text(text, 50, 49)
        for overlap in (50, 500):
            with self.subTest(overlap=overlap):
                self.assertEqual(split_text(text, 50, overlap), capped)
        self.assertTrue(all(0 < len(chunk) <= 50 for chunk in capped))
        self.assertTrue(capped[-1].endswith("乙"))

    def test_spans_require_suffix_prefix_alignment_and_respect_the_cap(self):
        chunks = ["甲乙丙丁", "乙丙丁", "戊丁"]
        self.assertEqual(overlap_spans(chunks, 3), ["[1,4)->[0,3)", "-"])
        self.assertEqual(overlap_spans(["甲甲甲", "甲甲甲"], 2), ["[1,3)->[0,2)"])
        self.assertEqual(overlap_spans(chunks, 0), ["-", "-"])
        self.assertEqual(overlap_spans(["甲"], 3), [])


if __name__ == "__main__":
    unittest.main()
