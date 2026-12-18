"""QQ C2C cumulative Markdown frames. One instance per reply segment."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any, cast

Post = Callable[[dict[str, Any]], Awaitable[tuple[int, Any]]]
# Local safety margins measured from receipt, not guaranteed platform limits.
OPEN_BEFORE = 285
SEAL_AT = 290
MAX_CHARS = 4000
INTERVAL = 1.0


class UnconfirmedDeliveryError(RuntimeError):
    """A write may have succeeded. Retrying the answer could duplicate it."""


class ReplyStream:
    def __init__(self, message_id: str, sequence: int, received: float, post: Post):
        self.message_id = message_id
        self.sequence = sequence
        self.received = received
        self.post = post
        self.buffer = ""
        self.visible = ""
        self._id: str | None = None
        self._index = 0
        self._next = 0.0
        self._rejected = self._uncertain = self._closed = False
        self._lock = asyncio.Lock()
        self._timer: asyncio.Task[None] | None = None

    async def _write(self, text: str, *, done: bool) -> None:
        loop = asyncio.get_running_loop()
        if done:
            await asyncio.sleep(max(0, self._next - loop.time()))
        frame = {
            "input_mode": "replace", "input_state": 10 if done else 1,
            "content_type": "markdown", "content_raw": text,
            "msg_id": self.message_id, "event_id": self.message_id,
            "msg_seq": self.sequence, "index": self._index,
        }
        if self._id:
            frame["stream_msg_id"] = self._id
        # Set this before awaiting I/O. Cancellation can hide a successful POST.
        self._uncertain = True
        try:
            async with asyncio.timeout(5):
                status, body = await self.post(frame)
        except Exception:
            return
        if not self._index and status in {400, 401, 403, 404, 405, 413, 415, 422, 429}:
            self._rejected, self._uncertain = True, False
            return
        receipt = cast(dict[str, Any], body).get("id") if isinstance(body, dict) else None
        if (not 200 <= status < 300 or not isinstance(receipt, str)
                or not re.fullmatch(r"\S{1,512}", receipt)
                or self._id and receipt != self._id):
            return
        self._id = receipt
        self.visible = text
        self._index += 1
        self._next = loop.time() + INTERVAL
        self._closed, self._uncertain = done, False

    async def append(self, delta: str) -> None:
        async with self._lock:
            now = asyncio.get_running_loop().time()
            if self._closed or self._uncertain or self._rejected or now >= self.received + OPEN_BEFORE:
                return
            self.buffer = (self.buffer + delta).lstrip()[:MAX_CHARS]
            text = self.buffer.rstrip()
            if now < self._next or not text or text == self.visible:
                return
            await self._write(text, done=False)
            if self._index == 1 and not self._uncertain:
                self._timer = asyncio.create_task(self._seal_later())

    async def _seal_later(self) -> None:
        await asyncio.sleep(max(0, self.received + SEAL_AT - asyncio.get_running_loop().time()))
        await self.seal()

    def _disarm(self) -> None:
        if self._timer and self._timer is not asyncio.current_task():
            self._timer.cancel()
        self._timer = None

    async def _seal(self) -> None:
        self._disarm()
        if self.visible and not self._closed and not self._uncertain:
            await self._write(self.visible, done=True)

    async def seal(self) -> None:
        """On a tool boundary or cancellation, freeze only acknowledged text."""
        async with self._lock:
            await self._seal()

    async def finish(self, answer: str) -> str:
        """Return only the text that still needs ordinary delivery."""
        async with self._lock:
            self._disarm()
            if self._uncertain:
                raise UnconfirmedDeliveryError("QQ stream receipt missing or invalid")
            if not self.visible:
                return answer
            if not answer.startswith(self.visible):
                await self._seal()
                raise UnconfirmedDeliveryError("QQ stream prefix differs from final answer")
            if not self._closed:
                await self._write(answer[:MAX_CHARS], done=True)
            if not self._closed:
                raise UnconfirmedDeliveryError("QQ stream completion unconfirmed")
            return answer[len(self.visible):]
