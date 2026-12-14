#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for multi-part ``model_turn`` handling in GeminiLiveLLMService.

A single ``model_turn`` can carry several parts, for example a thought part
ahead of an audio part. These tests drive ``_handle_msg_model_turn`` with real
``google.genai`` message types and assert that every part reaches the pipeline.
"""

import pytest
from google.genai.types import Blob, Content, LiveServerContent, LiveServerMessage, Part

from pipecat.frames.frames import (
    LLMTextFrame,
    LLMThoughtTextFrame,
    TTSAudioRawFrame,
)
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

PCM = b"\x01\x02" * 240


def _make_service() -> GeminiLiveLLMService:
    """Construct a service with a captured frame sink. ``__init__`` does no I/O."""
    service = GeminiLiveLLMService(api_key="test-key")

    pushed = []

    async def _capture(frame, direction=None):
        pushed.append(frame)

    async def _noop(*args, **kwargs):
        pass

    service.push_frame = _capture  # type: ignore[method-assign]
    service.stop_ttfb_metrics = _noop  # type: ignore[method-assign]
    service.pushed_frames = pushed  # type: ignore[attr-defined]
    return service


def _audio_part(data: bytes = PCM, mime_type: str | None = None) -> Part:
    return Part(inline_data=Blob(mime_type=mime_type or "audio/pcm;rate=24000", data=data))


def _model_turn(*parts: Part) -> LiveServerMessage:
    return LiveServerMessage(
        server_content=LiveServerContent(model_turn=Content(role="model", parts=list(parts)))
    )


def _of_type(service, frame_type) -> list:
    return [f for f in service.pushed_frames if isinstance(f, frame_type)]


@pytest.mark.asyncio
async def test_audio_after_thought_part_is_not_dropped():
    service = _make_service()

    await service._handle_msg_model_turn(
        _model_turn(Part(thought=True, text="Thinking..."), _audio_part())
    )

    assert [f.text for f in _of_type(service, LLMThoughtTextFrame)] == ["Thinking..."]
    audio = _of_type(service, TTSAudioRawFrame)
    assert len(audio) == 1
    assert audio[0].audio == PCM
    assert bytes(service._bot_audio_buffer) == PCM


@pytest.mark.asyncio
async def test_every_audio_part_is_emitted_in_order():
    service = _make_service()
    first, second = b"\x01\x00" * 10, b"\x02\x00" * 10

    await service._handle_msg_model_turn(_model_turn(_audio_part(first), _audio_part(second)))

    assert [f.audio for f in _of_type(service, TTSAudioRawFrame)] == [first, second]


@pytest.mark.asyncio
async def test_unusable_part_does_not_stop_later_parts():
    service = _make_service()

    await service._handle_msg_model_turn(
        _model_turn(
            _audio_part(mime_type="audio/unknown"),
            _audio_part(data=b""),
            Part(text="hello"),
            _audio_part(),
        )
    )

    assert [f.text for f in _of_type(service, LLMTextFrame)] == ["hello"]
    assert [f.audio for f in _of_type(service, TTSAudioRawFrame)] == [PCM]
