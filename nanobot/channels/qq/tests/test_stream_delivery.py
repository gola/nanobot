import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from nanobot.bus.events import OutboundMessage
from nanobot.bus.outbound_events import StreamDeltaEvent, StreamedResponseEvent, StreamEndEvent
from nanobot.bus.queue import MessageBus
from nanobot.bus.runtime_events import RuntimeEventContext, TurnCompleted
from nanobot.channels.manager import ChannelManager
from nanobot.channels.qq import streaming
from nanobot.channels.qq.runtime import QQ_AVAILABLE, QQChannel, QQConfig
from nanobot.config.schema import Config

pytestmark = pytest.mark.skipif(not QQ_AVAILABLE, reason="requires qq-botpy")


@pytest.fixture
def channel(monkeypatch):
    monkeypatch.setattr(streaming, "INTERVAL", 0)
    channel = QQChannel(QQConfig(allow_from=["*"], streaming=True, ack_message=""), MessageBus())
    http = SimpleNamespace(check_session=AsyncMock(), is_sandbox=True, _headers={}, _session=MagicMock())
    api = SimpleNamespace(_http=http, post_c2c_message=AsyncMock(), post_group_message=AsyncMock())
    channel._client = SimpleNamespace(api=api, close=AsyncMock())
    http._session.post.return_value.__aenter__.return_value = SimpleNamespace(
        status=200, json=AsyncMock(return_value={"id": "bubble"}),
    )
    return channel


async def inbound(channel, message_id="request", text="hello", *, group=False, guild_dm=False, attachments=None):
    await channel._on_message(SimpleNamespace(
        id=message_id, content=text, group_openid="group",
        author=SimpleNamespace(user_openid="user", member_openid="member"),
        attachments=attachments or [],
    ), is_group=group, guild_dm=guild_dm)
    return await asyncio.wait_for(channel.bus.consume_inbound(), timeout=1)


def envelope(msg, event, content=None):
    return OutboundMessage(channel="qq", chat_id=msg.chat_id, metadata=msg.metadata,
                           event=event, content=event.content if content is None else content)


async def dispatch(channel, message, tmp_path):
    for part in await channel.prepare_reply(message, workspace=tmp_path, media_dir=tmp_path):
        await ChannelManager._send_once(channel, part)


async def test_opt_in_only_for_supported_direct_text(channel):
    assert not QQConfig().streaming
    channel.config.streaming = False
    assert "_wants_stream" not in (await inbound(channel)).metadata
    channel.config.streaming = True
    channel._handle_attachments = AsyncMock(return_value=([], [], []))
    for i, kwargs in enumerate([{"group": True}, {"guild_dm": True}, {"text": "/help"}, {"attachments": [object()]}]):
        assert "_wants_stream" not in (await inbound(channel, str(i), **kwargs)).metadata
    assert (await inbound(channel, "supported")).metadata["_wants_stream"]
    channel._client.api._http = None
    assert "_wants_stream" not in (await inbound(channel, "unsupported")).metadata


async def test_direct_stream_and_canonical_final_once(channel, tmp_path):
    msg = await inbound(channel)
    for event in [StreamDeltaEvent("A", "s"), StreamEndEvent(resuming=True, merge_next=True, stream_id="s"),
                  StreamDeltaEvent("B", "s"), StreamEndEvent(stream_id="s")]:
        await dispatch(channel, envelope(msg, event), tmp_path)
    final = envelope(msg, StreamedResponseEvent(), "ABC")
    await dispatch(channel, final, tmp_path)
    await dispatch(channel, final, tmp_path)
    calls = channel._client.api._http._session.post.call_args_list
    assert all(call.args[0] == "https://sandbox.api.sgroup.qq.com/v2/users/user/stream_messages" for call in calls)
    assert all(call.kwargs["allow_redirects"] is False for call in calls)
    frames = [call.kwargs["json"] for call in calls]
    assert [f["content_raw"] for f in frames] == ["A", "AB", "ABC"]
    assert [f["input_state"] for f in frames] == [1, 1, 10]
    assert len({f["msg_seq"] for f in frames}) == 1
    channel._client.api.post_c2c_message.assert_not_awaited()
    assert not channel._streams


async def test_tool_boundary_and_concurrent_turns(channel, tmp_path):
    one, two = await inbound(channel, "one"), await inbound(channel, "two")
    await dispatch(channel, envelope(one, StreamDeltaEvent("checking", "stage")), tmp_path)
    await dispatch(channel, envelope(one, StreamEndEvent(stream_id="stage", resuming=True)), tmp_path)
    await dispatch(channel, envelope(two, StreamDeltaEvent("B", "second")), tmp_path)
    await dispatch(channel, envelope(one, StreamDeltaEvent("A", "first")), tmp_path)
    await dispatch(channel, envelope(one, StreamedResponseEvent(), "Answer"), tmp_path)
    await dispatch(channel, envelope(two, StreamedResponseEvent(), "Body"), tmp_path)
    frames = [c.kwargs["json"] for c in channel._client.api._http._session.post.call_args_list]
    assert [(f["msg_id"], f["content_raw"]) for f in frames if f["input_state"] == 10] == [
        ("one", "checking"), ("one", "Answer"), ("two", "Body"),
    ]
    assert len({f["msg_seq"] for f in frames}) == 3
    assert not channel._streams


@pytest.mark.parametrize("status", [403, 500, 200])
async def test_manager_never_retries_uncertain_frames_or_repeats_final(channel, tmp_path, status):
    manager = ChannelManager(Config(), channel.bus, config_path=tmp_path / "config.json")
    msg = await inbound(channel)
    api = channel._client.api
    post = api._http._session.post
    post.return_value.__aenter__.return_value = SimpleNamespace(status=status, json=AsyncMock(return_value={}))
    await manager._send_with_retry(channel, envelope(msg, StreamDeltaEvent("A", "s")))
    final = envelope(msg, StreamedResponseEvent(), "Answer")
    parts = await channel.prepare_reply(final, workspace=tmp_path, media_dir=tmp_path)
    for part in parts:
        await manager._send_with_retry(channel, part)
        await manager._send_with_retry(channel, part)
    post.assert_called_once()
    if status == 403:
        api.post_c2c_message.assert_awaited_once()
        assert api.post_c2c_message.await_args.kwargs["content"] == "Answer"
    else:
        api.post_c2c_message.assert_not_awaited()


async def test_cancel_closes_only_visible_prefix_in_fifo_order(channel, tmp_path):
    msg = await inbound(channel)
    await channel.bus.publish_event(StreamDeltaEvent("Hello", "s"), channel="qq", chat_id="user", metadata=msg.metadata)
    ctx = RuntimeEventContext("qq", "user", "test", metadata=msg.metadata)
    await channel._turn_completed(TurnCompleted(ctx, outcome="cancelled"))
    assert channel.bus.outbound_size == 2
    await dispatch(channel, await channel.bus.consume_outbound(), tmp_path)
    await ChannelManager._send_once(channel, await channel.bus.consume_outbound())
    assert not channel._streams
    assert not channel._reply_images
    await dispatch(channel, envelope(msg, StreamedResponseEvent(), "late answer"), tmp_path)
    assert channel._client.api._http._session.post.call_args.kwargs["json"]["input_state"] == 10
    channel._client.api.post_c2c_message.assert_not_awaited()


async def test_ordinary_delivery_of_tail_and_media(channel, tmp_path):
    msg = await inbound(channel)
    await dispatch(channel, envelope(msg, StreamDeltaEvent("Hello", "s")), tmp_path)
    await channel._streams["user", "request"][1].seal()
    channel._send_media = AsyncMock(return_value=True)
    final = envelope(msg, StreamedResponseEvent(), "Hello world")
    final.media = ["file.png"]
    await dispatch(channel, final, tmp_path)
    channel._send_media.assert_awaited_once()
    assert channel._client.api.post_c2c_message.await_args.kwargs["content"] == "world"


async def test_agent_to_dispatcher_confirms_one_bubble(channel, tmp_path):
    from agent.session_helpers import make_agent_loop, run_session

    from nanobot.providers.base import LLMResponse

    async def generate(*, on_content_delta, **kwargs):
        await on_content_delta("Hel")
        await on_content_delta("lo")
        return LLMResponse(content="Hello", tool_calls=[])

    bus = channel.bus
    manager = ChannelManager(Config(), bus, config_path=tmp_path / "config.json")
    manager.channels["qq"] = channel
    provider = MagicMock(chat_stream_with_retry=generate)
    provider.get_default_model.return_value = "test-model"
    loop = make_agent_loop(bus=bus, provider=provider, workspace=tmp_path, model="test-model")
    loop.tools.get_definitions = MagicMock(return_value=[])
    unsubscribe = bus.subscribe(channel._turn_completed, TurnCompleted)
    dispatcher = asyncio.create_task(manager._dispatch_outbound())
    try:
        await run_session(loop, await inbound(channel))
        async with asyncio.timeout(3):
            while manager.has_pending_delivery:
                await asyncio.sleep(0.01)
    finally:
        unsubscribe()
        dispatcher.cancel()
        await asyncio.gather(dispatcher, return_exceptions=True)
    frames = [c.kwargs["json"] for c in channel._client.api._http._session.post.call_args_list]
    assert [f["content_raw"] for f in frames if f["input_state"] == 10] == ["Hello"]
    channel._client.api.post_c2c_message.assert_not_awaited()
    assert not channel._streams
