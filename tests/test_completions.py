"""Offline checks for servers that expose only Chat Completions."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from streamlit_openai import Chat


def chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


class CompletionsTests(TestCase):
    def setUp(self):
        client = patch("streamlit_openai.chat.openai.OpenAI")
        self.client = client.start().return_value
        self.addCleanup(client.stop)
        render = patch.object(Chat.Section, "stream")
        render.start()
        self.addCleanup(render.stop)

    def test_chat_only_server(self):
        chat = Chat(model="org/local", chat_completions=True, instructions="Translate")
        self.assertFalse(chat.accept_file)
        self.client.containers.create.assert_not_called()
        create = self.client.chat.completions.create
        create.side_effect = [
            iter([chunk(None), chunk("你"), chunk("好"), SimpleNamespace(choices=[])]),
            iter([chunk("Bye")]),
        ]
        chat.add_section("user", [chat.create_block("text", "Hello")])
        chat.respond("Hello")
        self.assertEqual(chat.last_section.last_block.content, "你好")
        chat.summarize()
        chat.respond("Goodbye")
        self.assertEqual(create.call_count, 2)
        self.assertEqual(create.call_args.kwargs["model"], "org/local")
        self.assertTrue(create.call_args.kwargs["stream"])
        self.assertEqual(create.call_args.kwargs["messages"], [
            {"role": "system", "content": "Translate"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "你好"},
            {"role": "user", "content": "Goodbye"},
        ])
        self.client.responses.create.assert_not_called()

    def test_interrupted_stream_is_not_replayed(self):
        def broken():
            yield chunk("partial")
            raise RuntimeError("offline")

        chat = Chat(chat_completions=True)
        create = self.client.chat.completions.create
        create.return_value = broken()
        with self.assertRaisesRegex(RuntimeError, "offline"):
            chat.respond("Hi")
        self.assertEqual(chat._input, [])
        create.assert_called_once()
        self.client.responses.create.assert_not_called()

    def test_files_are_rejected_before_upload(self):
        with self.assertRaises(ValueError):
            Chat(chat_completions=True, uploaded_files=["local.txt"])
        chat = Chat(chat_completions=True)
        with self.assertRaises(ValueError):
            chat.handle_files([object()])
        self.client.files.create.assert_not_called()

    def test_default_still_uses_responses(self):
        chat = Chat()
        self.client.responses.create.return_value = []
        chat.respond("Hi")
        self.client.containers.create.assert_called_once()
        self.client.responses.create.assert_called_once()
        self.client.chat.completions.create.assert_not_called()

    def test_no_text_or_tools(self):
        with self.assertRaises(ValueError):
            Chat(chat_completions=True, functions=[object()])
        chat = Chat(chat_completions=True)
        self.client.chat.completions.create.return_value = iter([chunk(None)])
        with self.assertRaisesRegex(RuntimeError, "no text"):
            chat.respond("Hi")
        self.assertEqual(chat._input, [])
        self.assertIsNone(chat.last_section)
