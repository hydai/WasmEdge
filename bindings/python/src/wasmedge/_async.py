# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Completion and cancellation of native executor invocations."""

from __future__ import annotations

import asyncio
import ctypes as ct
import weakref
from collections.abc import Generator
from concurrent.futures import CancelledError, Future, wait
from contextlib import ExitStack
from functools import cache, partial
from threading import Lock, Thread
from typing import TYPE_CHECKING, Generic, TypeVar

from ._bridge import _Slot, _Slots
from ._capi import Result, String, WasmEdgeError, _ExecutionInterrupted

if TYPE_CHECKING:
    from ._embedding import Function


_T = TypeVar("_T")


class _AsyncAPI:
    def __init__(self, bridge):
        ptr = ct.c_void_p
        u32 = ct.c_uint32
        self.start = bridge.lib.wepy_async_invoke
        self.start.argtypes = (ptr, ptr, _Slots, u32)
        self.start.restype = ptr
        self.run_module = bridge.lib.wepy_async_run_module
        self.run_module.argtypes = (ptr, ptr, String, _Slots, u32)
        self.run_module.restype = ptr
        self.get = bridge.lib.wepy_async_get
        self.get.argtypes = (ptr, _Slots, u32)
        self.get.restype = u32
        declare = bridge.runtime.declare
        self.wait = declare("AsyncWait", None, ptr)
        self.wait_for = declare("AsyncWaitFor", ct.c_bool, ptr, ct.c_uint64)
        self.return_count = declare("AsyncGetReturnsLength", u32, ptr)
        self.cancel = declare("AsyncCancel", None, ptr)
        self.delete = declare("AsyncDelete", None, ptr)


_async_api = cache(_AsyncAPI)


class _Pending:
    def __init__(self, api, store, executor, exclusive_executor, cancel_cleanup):
        self.store = weakref.ref(store) if store is not None else None
        self.api = api
        self.executor = executor
        self.exclusive_executor = exclusive_executor
        self.cancel_cleanup = cancel_cleanup
        self.future = Future()
        self.future.set_running_or_notify_cancel()
        self.lock = Lock()
        self.launched = False
        self.native = None
        self.requested = False
        self.finished = False
        self.return_count = 0

    def cancel(self) -> bool:
        with self.lock:
            if self.requested or self.finished:
                return False
            if self.native:
                if self.api.wait_for(self.native, 0):
                    return False
                self.api.cancel(self.native)
            self.requested = True
            return True

    def collect(self, resources, prepare):
        with self.lock:
            if not self.launched:
                return
        try:
            with resources:
                with self.lock:
                    if self.requested:
                        raise CancelledError()
                start, count, decode = prepare(resources)
                outputs = (_Slot * count)()
                with self.lock:
                    if self.requested:
                        raise CancelledError()
                    native = start()
                    if not native:
                        raise WasmEdgeError(
                            "invoke asynchronously", "native allocation failed"
                        )
                    self.native = native
                try:
                    status = Result(self.api.get(native, outputs, len(outputs)))
                    return_count = self.api.return_count(native)
                finally:
                    self.api.wait(native)
                    with self.lock:
                        self.native = None
                        self.finished = True
                    self.api.delete(native)
                    if self.requested and self.cancel_cleanup is not None:
                        self.cancel_cleanup(self.executor)
                result = decode(status, outputs)
        except BaseException as exc:
            with self.lock:
                self.finished = True
            if self.requested and isinstance(exc, _ExecutionInterrupted):
                exc = CancelledError()
            self.future.set_exception(exc)
        else:
            self.return_count = return_count
            self.future.set_result(result)

    def check_wait(self):
        store = self.store() if self.store is not None else None
        if store is None or not store._in_callback() or self.future.done():
            return
        frames = store._callback_thread.frames
        if self.exclusive_executor in frames or any(
            self.executor == store._api.frame_executor(frame)
            for frame in frames.values()
        ):
            from ._embedding import StoreBusyError

            raise StoreBusyError(
                "wait for call", "a callback cannot wait on its own call"
            )


class AsyncCall(Generic[_T]):
    """An awaitable invocation of a Wasm function in a native worker."""

    def __init__(self):
        raise TypeError("start an AsyncCall with Function.call_async()")

    @classmethod
    def _start(cls, function: Function, args: tuple) -> AsyncCall[object]:
        store = function._store
        resources = ExitStack()
        try:
            execution = function._execution
            executor = resources.enter_context(
                store._function_executor(execution, asynchronous=True)
            )
            signature = function._signature()
            params = store._bridge.encode_arguments(store, signature, args)
            resources.enter_context(store._route_callbacks(executor, execution))
            api = _async_api(store._bridge)
            plan = (
                partial(api.start, executor, function._handle, params, len(params)),
                len(signature.results),
                partial(store._bridge.decode_results, store),
            )
            primary = execution.executor if execution else store._executor
            stats = execution.statistics if execution else store._statistics
            pooled = primary in store._vm_executors and stats is not None
            return cls._launch(
                resources.pop_all(),
                api,
                store,
                lambda _: plan,
                executor=executor,
                cancel_cleanup=store._drain_interruption if pooled else None,
            )
        finally:
            resources.close()

    @classmethod
    def _launch(
        cls, resources, api, store, prepare, *,
        executor=None, exclusive_executor=None, cancel_cleanup=None,
    ):
        state = None
        try:
            state = _Pending(api, store, executor, exclusive_executor, cancel_cleanup)
            call = cls.__new__(cls)
            call._state = state
            worker = Thread(
                target=state.collect,
                args=(resources, prepare),
                name="wasmedge-async",
                daemon=False,
            )
            with state.lock:
                worker.start()
                state.launched = True
        except BaseException:
            if state is None or not state.launched:
                resources.close()
            else:
                state.cancel()
            raise
        return call

    def __del__(self) -> None:
        state = getattr(self, "_state", None)
        if state is not None:
            state.cancel()

    def __copy__(self):
        raise TypeError("AsyncCall cannot be copied")

    def __deepcopy__(self, memo):
        return self.__copy__()

    def done(self) -> bool:
        """Return whether the result is ready and the store has been released."""
        return self._state.future.done()

    def cancel(self) -> bool:
        """Request cooperative cancellation. Return whether a new request was made."""
        return self._state.cancel()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait up to timeout seconds. Return whether the call completed."""
        self._state.check_wait()
        done, _ = wait((self._state.future,), timeout=timeout)
        return bool(done)

    def result(self, timeout: float | None = None) -> _T:
        """Return the result or raise the execution error or TimeoutError."""
        self._state.check_wait()
        return self._state.future.result(timeout=timeout)

    def return_count(self, timeout: float | None = None) -> int:
        """Wait for completion. Return the number of Wasm values, or zero on failure."""
        if not self.wait(timeout):
            raise TimeoutError()
        return self._state.return_count

    async def _await_result(self) -> _T:
        self._state.check_wait()
        try:
            return await asyncio.wrap_future(self._state.future)
        except asyncio.CancelledError:
            self.cancel()
            raise

    def __await__(self) -> Generator[object, None, _T]:
        return self._await_result().__await__()
