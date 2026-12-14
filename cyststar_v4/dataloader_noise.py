"""Hide one harmless PyTorch DataLoader message in Colab logs.

On Linux, DataLoader workers are forked from the training process. Each worker inherits a copy of everything the
parent still holds, including an older DataLoader iterator that is waiting for garbage collection. When a worker
collects that copy, the iterator's ``__del__`` tries to check the old worker processes. Only their parent may do that,
so Python prints ``Exception ignored in: <function _MultiProcessingDataLoaderIter.__del__ ...>`` followed by
``AssertionError: can only test a child process``.

The parent still shuts its own workers down, so training is unaffected. In the 2026-11-12 CCN run, every refiner epoch
saw all 5,892 patches while the message repeated.

``install()`` drops exactly that message and passes every other unraisable exception to the previous hook. Forked
workers inherit ``sys.unraisablehook``, so one call in the notebook before training covers them. The frozen v2/v3 code
is not touched.
"""
import sys

OWNER = '_MultiProcessingDataLoaderIter.__del__'
MESSAGE = 'can only test a child process'


def is_forked_teardown_noise(unraisable):
    """True only for the inherited-iterator teardown assertion described above.

    Python up to 3.13 passes the failing ``__del__`` as ``object`` (Colab's 3.13 log shows "Exception ignored in:
    <function _MultiProcessingDataLoaderIter.__del__ ...>"). Newer versions may name it in ``err_msg`` instead, with
    ``object`` None, so both are accepted.
    """
    exc = unraisable.exc_value
    if not isinstance(exc, AssertionError) or MESSAGE not in str(exc):
        return False
    owner = getattr(unraisable.object, '__func__', unraisable.object)
    return getattr(owner, '__qualname__', None) == OWNER or OWNER in (unraisable.err_msg or '')


def install():
    """Install the filter once per process. Return False when it is already installed."""
    previous = sys.unraisablehook
    if getattr(previous, 'hides_forked_teardown_noise', False):
        return False

    def hook(unraisable):
        if not is_forked_teardown_noise(unraisable):
            previous(unraisable)

    hook.hides_forked_teardown_noise = True
    sys.unraisablehook = hook
    return True
