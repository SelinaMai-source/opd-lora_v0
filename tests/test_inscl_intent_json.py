import json
import unittest

from baselines.inscl.intent_tags import validate_intents


class IntentSchemaTests(unittest.TestCase):
    def test_accepts_english_skills(self):
        value = [{"tag": "Grammar Analysis", "explanation": "Analyze a part of speech in a sentence."}]
        self.assertEqual(validate_intents(json.dumps(value)), value)

    def test_rejects_pos_labels_truncation_and_duplicate_tags(self):
        tag = {"tag": "Grammar Analysis", "explanation": "Identify the skill required."}
        for value in ('[{"tag":"JJR","explanation":"A comparative adjective."}]',
                      '[{"tag":"Grammar Analysis","explanation":"A partial',
                      json.dumps([tag, tag])):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_intents(value)
