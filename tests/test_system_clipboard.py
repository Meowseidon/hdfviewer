import ctypes
import sys
import unittest
from unittest.mock import Mock, patch

import system_clipboard


@unittest.skipUnless(sys.platform == "win32", "Windows clipboard API")
class SystemClipboardTests(unittest.TestCase):
    def setUp(self):
        self.user = Mock()
        self.kernel = Mock()
        self.buffer = ctypes.create_string_buffer(256)
        self.kernel.GlobalAlloc.return_value = 123
        self.kernel.GlobalLock.return_value = ctypes.addressof(self.buffer)
        self.user.OpenClipboard.return_value = True
        self.user.EmptyClipboard.return_value = True
        self.user.SetClipboardData.return_value = 123
        self.user.GetClipboardData.return_value = 123
        self.user.IsClipboardFormatAvailable.return_value = True
        for name, value in (("_user32", self.user), ("_kernel32", self.kernel)):
            mock = patch.object(system_clipboard, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_publish_uses_window_owner_and_only_private_format(self):
        widget = Mock()
        widget.winfo_id.return_value = 456

        self.assertTrue(system_clipboard.set_payload("HDF token 中文", widget))

        self.user.OpenClipboard.assert_called_once_with(456)
        self.user.SetClipboardData.assert_called_once_with(system_clipboard._clipboard_format, 123)
        self.assertEqual(self.buffer.raw.decode("utf-16-le").split("\x00")[0], "HDF token 中文")
        self.kernel.GlobalFree.assert_not_called()
        widget.clipboard_append.assert_not_called()

    def test_native_failure_does_not_publish_token_as_text(self):
        widget = Mock()
        widget.winfo_id.return_value = 456
        self.user.SetClipboardData.return_value = 0

        self.assertFalse(system_clipboard.set_payload("internal token", widget))

        self.kernel.GlobalFree.assert_called_once_with(123)
        self.user.CloseClipboard.assert_called_once()
        widget.clipboard_clear.assert_not_called()
        widget.clipboard_append.assert_not_called()

    def test_allocation_failure_leaves_clipboard_untouched(self):
        self.kernel.GlobalAlloc.return_value = 0

        with self.assertRaises(OSError):
            system_clipboard._set_windows_payload("token", 456)

        self.user.OpenClipboard.assert_not_called()
        self.user.EmptyClipboard.assert_not_called()

    def test_read_checks_allocation_and_terminator_before_decoding(self):
        raw = "token 中文\x00".encode("utf-16-le")
        ctypes.memmove(self.buffer, raw, len(raw))
        self.kernel.GlobalSize.return_value = len(raw)
        self.assertEqual(system_clipboard.get_payload(), "token 中文")

        # A foreign private-format allocation can be malformed. No unbounded
        # wstring_at read, out-of-bounds access, or text fallback is allowed.
        for size in (0, 1, 3, system_clipboard.MAX_PAYLOAD_BYTES + 2):
            self.kernel.GlobalSize.return_value = size
            self.assertIsNone(system_clipboard.get_payload())
        self.kernel.GlobalSize.return_value = 4
        ctypes.memmove(self.buffer, b"a\x00b\x00", 4)
        self.assertIsNone(system_clipboard.get_payload())


if __name__ == "__main__":
    unittest.main()
