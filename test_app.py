import tempfile
import unittest
from pathlib import Path
import app


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.orig_state = app.STATE
        self.orig_custom = app.CUSTOM_PATH
        self.tmp = tempfile.TemporaryDirectory()
        app.STATE = Path(self.tmp.name)
        app.CUSTOM_PATH = app.STATE / 'custom_facts.json'

    def tearDown(self):
        app.STATE = self.orig_state
        app.CUSTOM_PATH = self.orig_custom
        self.tmp.cleanup()

    def test_empty_v1_and_frozen_base(self):
        m = app.active()
        self.assertEqual(m['version'], 1)
        self.assertEqual(m['base_hash'], app.BASE_HASH)
        self.assertEqual(app.evaluate(m)['total'], 0)
        self.assertEqual(app.answer(m, 'What is MLOps?')[1], 'Frozen base')
        self.assertEqual(app.answer(m, 'When is the internship?')[1], 'Unknown')

    def test_feed_and_pointwise_answer(self):
        notice = (
            'Dear Students of V semester CSE/ISE,\n\n'
            'The Department of Training & Placement is organizing a Technical Mock Interview '
            'conducted by industry experts from Tata Elxsi.\n\n'
            '▪️Company: Tata Elxsi\n'
            '▪️Date: 12 December 2026 (Saturday)\n\n'
            'We request you to take this opportunity seriously and prepare these topics:\n'
            '📌Programming: C, Java or Python.\n'
            '📌DBMS: SQL queries, joins, normalization and keys.'
        )
        self.assertTrue(app.feed_paragraph(notice))
        m = app.active()
        self.assertEqual(m['version'], 1)
        self.assertEqual(m['base_hash'], app.BASE_HASH)
        self.assertEqual(app.evaluate(m)['correct'], 1)

        ans_dept, src = app.answer(m, 'To which dept is the interview?')
        self.assertEqual(src, 'Memory v1')
        self.assertIn('CSE/ISE', ans_dept)

        ans_topics, _ = app.answer(m, 'What topics should I prepare?')
        self.assertIn('• Programming:', ans_topics)
        self.assertIn('• DBMS:', ans_topics)

        ans_dbms, _ = app.answer(m, 'What should I prepare for DBMS?')
        self.assertEqual(ans_dbms, '• DBMS: SQL queries, joins, normalization and keys.')

    def test_unfeed_and_clear(self):
        self.assertTrue(app.feed_paragraph('Summer internships start in June. Stipend is 15000.'))
        key = next(iter(app.load_custom()))
        self.assertTrue(app.unfeed_fact(key))
        self.assertEqual(app.evaluate(app.active())['total'], 0)

        self.assertTrue(app.feed_paragraph('Hostel gates close at 10 PM daily.'))
        self.assertTrue(app.clear_memory())
        self.assertEqual(app.evaluate(app.active())['total'], 0)


if __name__ == '__main__':
    unittest.main()
