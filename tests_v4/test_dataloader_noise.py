import contextlib
import io
import sys
import types
import unittest

from cyststar_v4 import dataloader_noise


class _MultiProcessingDataLoaderIter:
    """Stand-in whose ``__del__`` has the same qualified name as torch's iterator."""

    def __init__(self, message):
        self.message = message

    def __del__(self):
        raise AssertionError(self.message)


class OtherIterator:
    def __del__(self):
        raise AssertionError(dataloader_noise.MESSAGE)


def stderr_while_deleting(factory):
    """Create an object, drop it (running its ``__del__``), and return what Python printed to stderr."""
    stream = io.StringIO()
    with contextlib.redirect_stderr(stream):
        item = factory()
        del item
    return stream.getvalue()


def known_noise():
    return _MultiProcessingDataLoaderIter(dataloader_noise.MESSAGE)


class DataLoaderNoiseTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, sys, 'unraisablehook', sys.unraisablehook)

    def test_known_message_is_hidden_only_after_install(self):
        self.assertIn('can only test a child process', stderr_while_deleting(known_noise))
        self.assertTrue(dataloader_noise.install())
        self.assertEqual(stderr_while_deleting(known_noise), '')

    def test_other_unraisable_exceptions_still_print(self):
        dataloader_noise.install()
        self.assertIn('something else', stderr_while_deleting(lambda: _MultiProcessingDataLoaderIter('something else')))
        self.assertIn(dataloader_noise.MESSAGE, stderr_while_deleting(OtherIterator))

    def test_message_named_only_in_err_msg_is_recognised(self):
        def args(err_msg, exc):
            return types.SimpleNamespace(exc_type=type(exc), exc_value=exc, exc_traceback=None, err_msg=err_msg,
                                         object=None)

        named = 'Exception ignored while calling deallocator <function _MultiProcessingDataLoaderIter.__del__ at 0x1>'
        self.assertTrue(dataloader_noise.is_forked_teardown_noise(args(named, AssertionError(dataloader_noise.MESSAGE))))
        self.assertFalse(dataloader_noise.is_forked_teardown_noise(args(named, AssertionError('other'))))
        self.assertFalse(dataloader_noise.is_forked_teardown_noise(args(None, AssertionError(dataloader_noise.MESSAGE))))

    def test_install_is_idempotent(self):
        self.assertTrue(dataloader_noise.install())
        hook = sys.unraisablehook
        self.assertFalse(dataloader_noise.install())
        self.assertIs(sys.unraisablehook, hook)


if __name__ == '__main__':
    unittest.main()
