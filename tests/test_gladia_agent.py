import asyncio
import contextlib
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from livekit import rtc
from livekit.agents import stt
from livekit.plugins.gladia import STT as GladiaSTT
from prometheus_client import CollectorRegistry

from metrics import SttMetrics
from providers.gladia import GladiaConfig, GladiaSttAgent
from tests.test_provider_errors import _handshake_error, _init_failure


def _make_agent(interim_results=None, **kwargs):
    config = GladiaConfig(api_key="fake-key", interim_results=interim_results, **kwargs)
    with patch("providers.gladia.GladiaSTT", spec=GladiaSTT):
        agent = GladiaSttAgent(config)
    return agent


def _make_track_subscribed_args(source=rtc.TrackSource.SOURCE_MICROPHONE):
    mock_track = MagicMock()
    mock_publication = MagicMock()
    mock_publication.source = source
    mock_participant = MagicMock()
    return mock_track, mock_publication, mock_participant


def _make_agent_with_room(interim_results=None, participants=None, **kwargs):
    """Create an agent with a mocked room containing the given participants."""
    agent = _make_agent(interim_results=interim_results, **kwargs)
    mock_room = MagicMock()
    participants = participants or {}
    mock_room.remote_participants = participants
    agent.room = mock_room
    return agent


def _make_participant(identity, audio_track=None):
    """Create a mock RemoteParticipant with an optional audio track."""
    participant = MagicMock(spec=rtc.RemoteParticipant)
    participant.identity = identity
    pubs = {}
    if audio_track:
        pub = MagicMock()
        pub.source = rtc.TrackSource.SOURCE_MICROPHONE
        pub.track = audio_track
        pub.track.kind = rtc.TrackKind.KIND_AUDIO
        pubs["audio"] = pub
    participant.track_publications = pubs
    return participant


class TestSanitizeLocale:
    def test_strips_region_from_bcp47_locale(self):
        agent = _make_agent()
        assert agent._sanitize_locale("en-US") == "en"
        assert agent._sanitize_locale("pt-BR") == "pt"
        assert agent._sanitize_locale("zh-CN") == "zh"
        assert agent._sanitize_locale("fr-FR") == "fr"

    def test_returns_language_code_unchanged_when_no_region(self):
        agent = _make_agent()
        assert agent._sanitize_locale("en") == "en"
        assert agent._sanitize_locale("de") == "de"

    def test_lowercases_language_code(self):
        agent = _make_agent()
        assert agent._sanitize_locale("EN-US") == "en"
        assert agent._sanitize_locale("PT") == "pt"

    def test_returns_none_for_auto(self):
        agent = _make_agent()
        assert agent._sanitize_locale("auto") is None
        assert agent._sanitize_locale("Auto") is None
        assert agent._sanitize_locale("AUTO") is None

    def test_returns_none_for_auto_with_region_suffix(self):
        # Defensive: BBB doesn't currently emit this, but the check must run on
        # the post-split token so "auto-XX" can't slip through to Gladia.
        agent = _make_agent()
        assert agent._sanitize_locale("auto-XX") is None
        assert agent._sanitize_locale("AUTO-FOO") is None


class TestStopTranscriptionForUser:
    def test_cancels_task_and_removes_from_processing_info(self):
        agent = _make_agent()
        mock_task = MagicMock()
        agent.processing_info["user_123"] = {
            "task": mock_task,
            "stream": MagicMock(),
            "metrics_locale": "en-US",
        }

        agent.stop_transcription_for_user("user_123")

        mock_task.cancel.assert_called_once()
        assert "user_123" not in agent.processing_info

    def test_no_op_when_user_not_in_processing_info(self):
        agent = _make_agent()
        # Should not raise even if user_id is unknown
        agent.stop_transcription_for_user("unknown_user")


class TestUpdateLocaleForUser:
    def test_updates_locale_in_participant_settings(self):
        agent = _make_agent()
        agent.participant_settings["user_1"] = {"locale": "en", "provider": "gladia"}

        agent.update_locale_for_user("user_1", "fr")

        assert agent.participant_settings["user_1"]["locale"] == "fr"

    def test_restarts_the_session_when_transcription_is_active(self):
        """A locale change restarts the session; see update_locale_for_user()."""
        mock_track = MagicMock()
        mock_track.kind = rtc.TrackKind.KIND_AUDIO
        participant = _make_participant("user_1", audio_track=mock_track)
        agent = _make_agent_with_room(participants={"pid": participant})
        agent.participant_settings["user_1"] = {"locale": "en-US", "provider": "gladia"}
        agent.processing_info["user_1"] = {
            "stream": MagicMock(),
            "task": MagicMock(),
            "track_sid": mock_track.sid,
            "metrics_locale": "en-US",
        }

        with (
            patch.object(agent, "stop_transcription_for_user") as mock_stop,
            patch.object(agent, "start_transcription_for_user") as mock_start,
        ):
            agent.update_locale_for_user("user_1", "de-DE")

        mock_stop.assert_called_once_with("user_1")
        mock_start.assert_called_once_with("user_1", "de-DE", "gladia")

    def test_does_not_restart_when_no_active_transcription(self):
        agent = _make_agent()
        agent.participant_settings["user_1"] = {"locale": "en", "provider": "gladia"}

        # update_locale_for_user should not raise when no active stream
        agent.update_locale_for_user("user_1", "fr")
        assert agent.participant_settings["user_1"]["locale"] == "fr"

    def test_no_op_in_settings_when_user_not_in_participant_settings(self):
        agent = _make_agent()
        # Should not raise or create settings entry
        agent.update_locale_for_user("unknown_user", "en")
        assert "unknown_user" not in agent.participant_settings


class TestOnParticipantDisconnected:
    def test_stops_transcription_and_keeps_settings(self):
        agent = _make_agent()
        agent.participant_settings["user_1"] = {"locale": "en", "provider": "gladia"}
        mock_task = MagicMock()
        agent.processing_info["user_1"] = {
            "task": mock_task,
            "stream": MagicMock(),
            "metrics_locale": "en-US",
        }

        mock_participant = MagicMock()
        mock_participant.identity = "user_1"

        agent._on_participant_disconnected(mock_participant)

        mock_task.cancel.assert_called_once()
        assert "user_1" not in agent.processing_info
        assert agent.participant_settings["user_1"] == {
            "locale": "en",
            "provider": "gladia",
        }

    def test_no_op_for_unknown_participant(self):
        agent = _make_agent()
        mock_participant = MagicMock()
        mock_participant.identity = "ghost_user"

        agent._on_participant_disconnected(mock_participant)

        assert "ghost_user" not in agent.participant_settings


class TestOnTrackSubscribed:
    def test_skips_non_microphone_tracks(self):
        agent = _make_agent()
        agent.participant_settings["user_1"] = {"locale": "en-US", "provider": "gladia"}
        mock_track, mock_publication, mock_participant = _make_track_subscribed_args(
            source=rtc.TrackSource.SOURCE_CAMERA
        )
        mock_participant.identity = "user_1"

        with patch.object(agent, "start_transcription_for_user") as mock_start:
            agent._on_track_subscribed(mock_track, mock_publication, mock_participant)
            mock_start.assert_not_called()

    def test_skips_transcription_when_no_settings(self):
        """Regression: must not raise when no settings exist for the participant."""
        agent = _make_agent()
        mock_track, mock_publication, mock_participant = _make_track_subscribed_args()
        mock_participant.identity = "user_no_settings"

        with patch.object(agent, "start_transcription_for_user") as mock_start:
            agent._on_track_subscribed(mock_track, mock_publication, mock_participant)
            mock_start.assert_not_called()

    def test_skips_transcription_when_locale_missing(self):
        """Regression: must not raise when provider is set but locale is absent."""
        agent = _make_agent()
        agent.participant_settings["user_1"] = {"provider": "gladia"}  # no locale
        mock_track, mock_publication, mock_participant = _make_track_subscribed_args()
        mock_participant.identity = "user_1"

        with patch.object(agent, "start_transcription_for_user") as mock_start:
            agent._on_track_subscribed(mock_track, mock_publication, mock_participant)
            mock_start.assert_not_called()

    def test_skips_transcription_when_provider_missing(self):
        """Regression: must not raise when locale is set but provider is absent."""
        agent = _make_agent()
        agent.participant_settings["user_1"] = {"locale": "en-US"}  # no provider
        mock_track, mock_publication, mock_participant = _make_track_subscribed_args()
        mock_participant.identity = "user_1"

        with patch.object(agent, "start_transcription_for_user") as mock_start:
            agent._on_track_subscribed(mock_track, mock_publication, mock_participant)
            mock_start.assert_not_called()

    def test_starts_transcription_when_locale_and_provider_present(self):
        agent = _make_agent()
        agent.participant_settings["user_1"] = {"locale": "en-US", "provider": "gladia"}
        mock_track, mock_publication, mock_participant = _make_track_subscribed_args()
        mock_participant.identity = "user_1"

        with patch.object(agent, "start_transcription_for_user") as mock_start:
            agent._on_track_subscribed(mock_track, mock_publication, mock_participant)
            mock_start.assert_called_once_with("user_1", "en-US", "gladia")


class TestStartTranscriptionForUser:
    def test_logs_error_when_participant_not_found(self, caplog):
        """Participant not in room → error log, no stream created."""
        agent = _make_agent_with_room(participants={})

        with caplog.at_level(logging.ERROR):
            agent.start_transcription_for_user("missing_user", "en-US", "gladia")

        assert "missing_user" not in agent.processing_info
        assert any("not found" in r.message for r in caplog.records)

    def test_logs_warning_when_no_audio_track(self, caplog):
        """Participant exists but has no audio track → warning, no stream."""
        participant = _make_participant("user_1", audio_track=None)
        agent = _make_agent_with_room(participants={"pid": participant})

        with caplog.at_level(logging.WARNING):
            agent.start_transcription_for_user("user_1", "en-US", "gladia")

        assert "user_1" not in agent.processing_info
        assert any("no audio track" in r.message for r in caplog.records)

    def test_skips_when_already_processing(self, caplog):
        """Already running → skip, existing task untouched."""
        mock_track = MagicMock()
        mock_track.kind = rtc.TrackKind.KIND_AUDIO
        participant = _make_participant("user_1", audio_track=mock_track)
        agent = _make_agent_with_room(participants={"pid": participant})

        existing_task = MagicMock()
        agent.processing_info["user_1"] = {"task": existing_task, "stream": MagicMock()}

        with caplog.at_level(logging.DEBUG):
            agent.start_transcription_for_user("user_1", "en-US", "gladia")

        # Existing task should not have been replaced
        assert agent.processing_info["user_1"]["task"] is existing_task

    async def test_creates_stream_and_task_on_success(self):
        """Happy path: participant with audio track → stream + task created."""
        mock_track = MagicMock()
        mock_track.kind = rtc.TrackKind.KIND_AUDIO
        participant = _make_participant("user_1", audio_track=mock_track)
        agent = _make_agent_with_room(participants={"pid": participant})

        with patch("providers.base.rtc.AudioStream"):
            agent.start_transcription_for_user("user_1", "en-US", "gladia")

            assert "user_1" in agent.processing_info
            info = agent.processing_info["user_1"]
            assert "stream" in info
            assert "task" in info
            # Settings should be persisted
            assert agent.participant_settings["user_1"]["locale"] == "en-US"
            assert agent.participant_settings["user_1"]["provider"] == "gladia"

            # Cancel the background task so it doesn't leak after the patch exits
            info["task"].cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await info["task"]

    async def test_sanitizes_locale_before_creating_stream(self):
        """Locale 'pt-BR' should be sanitized to 'pt' for Gladia."""
        mock_track = MagicMock()
        mock_track.kind = rtc.TrackKind.KIND_AUDIO
        participant = _make_participant("user_1", audio_track=mock_track)
        agent = _make_agent_with_room(participants={"pid": participant})

        with patch("providers.base.rtc.AudioStream"):
            agent.start_transcription_for_user("user_1", "pt-BR", "gladia")
            agent.stt.stream.assert_called_once_with(language="pt")

            # Cancel the background task to avoid leaking past the patch
            agent.processing_info["user_1"]["task"].cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await agent.processing_info["user_1"]["task"]

    async def test_omits_language_param_for_auto_locale(self):
        """Locale 'auto' should call stream() with no language param for Gladia auto-detection."""
        mock_track = MagicMock()
        mock_track.kind = rtc.TrackKind.KIND_AUDIO
        participant = _make_participant("user_1", audio_track=mock_track)
        agent = _make_agent_with_room(participants={"pid": participant})

        with patch("providers.base.rtc.AudioStream"):
            agent.start_transcription_for_user("user_1", "auto", "gladia")
            agent.stt.stream.assert_called_once_with()

            agent.processing_info["user_1"]["task"].cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await agent.processing_info["user_1"]["task"]


class TestRunTranscriptionPipeline:
    async def test_cancellation_cleans_up_processing_info(self):
        """CancelledError should be caught and processing_info entry removed."""
        agent = _make_agent()
        mock_participant = MagicMock(spec=rtc.RemoteParticipant)
        mock_participant.identity = "user_1"
        mock_track = MagicMock()

        # Simulate an audio stream that raises CancelledError immediately
        mock_audio_stream = AsyncMock()
        mock_audio_stream.__aiter__.side_effect = asyncio.CancelledError

        mock_stt_stream = AsyncMock()
        mock_stt_stream.end_input = MagicMock()
        mock_stt_stream.__aiter__.return_value = iter([])

        agent.processing_info["user_1"] = {
            "stream": mock_stt_stream,
            # The keys the pipeline's cleanup reads; see _release_session_slot().
            "task": asyncio.current_task(),
            "metrics_locale": "en-US",
        }

        with patch("providers.base.rtc.AudioStream", return_value=mock_audio_stream):
            await agent._run_transcription_pipeline(
                mock_participant, mock_track, mock_stt_stream, "pt-BR"
            )

        assert "user_1" not in agent.processing_info

    async def test_emits_final_transcript_event(self):
        """FINAL_TRANSCRIPT events from STT should be emitted."""
        agent = _make_agent()
        mock_participant = MagicMock(spec=rtc.RemoteParticipant)
        mock_participant.identity = "user_1"
        mock_track = MagicMock()

        # Empty audio stream (finishes immediately)
        mock_audio_stream = AsyncMock()
        mock_audio_stream.__aiter__.return_value = iter([])

        # STT stream that yields one FINAL_TRANSCRIPT event
        mock_event = MagicMock()
        mock_event.type = stt.SpeechEventType.FINAL_TRANSCRIPT
        mock_stt_stream = AsyncMock()
        mock_stt_stream.end_input = MagicMock()
        mock_stt_stream.__aiter__.return_value = iter([mock_event])

        emitted = []
        agent.on("final_transcript", lambda **kw: emitted.append(kw))

        with patch("providers.base.rtc.AudioStream", return_value=mock_audio_stream):
            await agent._run_transcription_pipeline(
                mock_participant, mock_track, mock_stt_stream, "pt-BR"
            )
            await asyncio.sleep(0)

        assert len(emitted) == 1
        assert emitted[0]["participant"] is mock_participant
        assert emitted[0]["event"] is mock_event

    async def test_emits_interim_transcript_when_enabled(self):
        """INTERIM_TRANSCRIPT events should be emitted only when interim_results is set
        and the participant asked for partial utterances."""
        agent = _make_agent(interim_results=True)
        agent.participant_settings["user_1"] = {"partial_utterances": True}
        mock_participant = MagicMock(spec=rtc.RemoteParticipant)
        mock_participant.identity = "user_1"
        mock_track = MagicMock()

        mock_audio_stream = AsyncMock()
        mock_audio_stream.__aiter__.return_value = iter([])

        mock_event = MagicMock()
        mock_event.type = stt.SpeechEventType.INTERIM_TRANSCRIPT
        mock_stt_stream = AsyncMock()
        mock_stt_stream.end_input = MagicMock()
        mock_stt_stream.__aiter__.return_value = iter([mock_event])

        emitted = []
        agent.on("interim_transcript", lambda **kw: emitted.append(kw))

        with patch("providers.base.rtc.AudioStream", return_value=mock_audio_stream):
            await agent._run_transcription_pipeline(
                mock_participant, mock_track, mock_stt_stream, "pt-BR"
            )
            await asyncio.sleep(0)

        assert len(emitted) == 1

    async def test_suppresses_interim_transcript_when_disabled(self):
        """INTERIM_TRANSCRIPT should NOT be emitted when interim_results is off."""
        agent = _make_agent(interim_results=False)
        mock_participant = MagicMock(spec=rtc.RemoteParticipant)
        mock_participant.identity = "user_1"
        mock_track = MagicMock()

        mock_audio_stream = AsyncMock()
        mock_audio_stream.__aiter__.return_value = iter([])

        mock_event = MagicMock()
        mock_event.type = stt.SpeechEventType.INTERIM_TRANSCRIPT
        mock_stt_stream = AsyncMock()
        mock_stt_stream.end_input = MagicMock()
        mock_stt_stream.__aiter__.return_value = iter([mock_event])

        emitted = []
        agent.on("interim_transcript", lambda **kw: emitted.append(kw))

        with patch("providers.base.rtc.AudioStream", return_value=mock_audio_stream):
            await agent._run_transcription_pipeline(
                mock_participant, mock_track, mock_stt_stream, "pt-BR"
            )
            await asyncio.sleep(0)

        assert len(emitted) == 0

    async def test_generic_exception_cleans_up_processing_info(self):
        """Unexpected exceptions should be caught and processing_info cleaned up."""
        agent = _make_agent()
        mock_participant = MagicMock(spec=rtc.RemoteParticipant)
        mock_participant.identity = "user_1"
        mock_track = MagicMock()

        mock_audio_stream = AsyncMock()
        mock_audio_stream.__aiter__.side_effect = RuntimeError("boom")

        mock_stt_stream = AsyncMock()
        mock_stt_stream.end_input = MagicMock()
        mock_stt_stream.__aiter__.return_value = iter([])

        agent.processing_info["user_1"] = {
            "stream": mock_stt_stream,
            # The keys the pipeline's cleanup reads; see _release_session_slot().
            "task": asyncio.current_task(),
            "metrics_locale": "en-US",
        }

        with patch("providers.base.rtc.AudioStream", return_value=mock_audio_stream):
            await agent._run_transcription_pipeline(
                mock_participant, mock_track, mock_stt_stream, "pt-BR"
            )

        assert "user_1" not in agent.processing_info


class TestEnergyFilterIsIgnored:
    def test_the_setting_never_reaches_the_plugin(self):
        config = GladiaConfig(api_key="fake-key", energy_filter=True)
        with patch("providers.gladia.GladiaSTT", spec=GladiaSTT) as stt:
            GladiaSttAgent(config)

        assert "energy_filter" not in stt.call_args.kwargs

    def test_setting_it_logs_a_warning(self, caplog):
        config = GladiaConfig(api_key="fake-key", energy_filter=True)
        with (
            patch("providers.gladia.GladiaSTT", spec=GladiaSTT),
            caplog.at_level(logging.WARNING),
        ):
            GladiaSttAgent(config)

        assert any("GLADIA_ENERGY_FILTER" in r.message for r in caplog.records)

    @pytest.mark.parametrize("value", [None, False])
    def test_unset_or_false_logs_nothing(self, caplog, value):
        config = GladiaConfig(api_key="fake-key", energy_filter=value)
        with (
            patch("providers.gladia.GladiaSTT", spec=GladiaSTT),
            caplog.at_level(logging.WARNING),
        ):
            GladiaSttAgent(config)

        assert not any("GLADIA_ENERGY_FILTER" in r.message for r in caplog.records)


class TestPipelineAudioFormat:
    async def test_reads_audio_in_the_format_gladia_sends(self):
        agent = _make_agent(sample_rate=8000, channels=1)
        mock_participant = MagicMock(spec=rtc.RemoteParticipant)
        mock_participant.identity = "user_1"
        mock_track = MagicMock()

        mock_audio_stream = AsyncMock()
        mock_audio_stream.__aiter__.return_value = iter([])
        mock_stt_stream = AsyncMock()
        mock_stt_stream.end_input = MagicMock()
        mock_stt_stream.__aiter__.return_value = iter([])

        with patch(
            "providers.base.rtc.AudioStream", return_value=mock_audio_stream
        ) as audio_stream:
            await agent._run_transcription_pipeline(
                mock_participant, mock_track, mock_stt_stream, "pt-BR"
            )

        audio_stream.assert_called_once_with(
            mock_track, sample_rate=8000, num_channels=1, frame_size_ms=100
        )


class TestCleanup:
    async def test_cleanup_stops_all_active_transcriptions(self):
        """_cleanup() should cancel all active tasks."""
        agent = _make_agent()
        tasks = {}
        for uid in ("user_1", "user_2", "user_3"):
            # Real tasks: _cleanup waits for the pipelines it cancels.
            task = agent._spawn_pipeline(asyncio.Event().wait())
            agent.processing_info[uid] = {
                "task": task,
                "stream": MagicMock(),
                "started": True,
                "metrics_locale": "en-US",
            }
            tasks[uid] = task

        await agent._cleanup()

        for uid, task in tasks.items():
            assert task.cancelled()
            assert uid not in agent.processing_info


def _make_metered_agent(**config_kwargs):
    """Returns (agent, registry). Mirrors _make_agent but injects a registry."""
    registry = CollectorRegistry()
    config = GladiaConfig(api_key="fake-key", **config_kwargs)
    with patch("providers.gladia.GladiaSTT", spec=GladiaSTT):
        agent = GladiaSttAgent(config, metrics=SttMetrics(registry))
    return agent, registry


class TestProviderCapabilities:
    def test_provider_name(self):
        agent, _ = _make_metered_agent()
        assert agent.provider_name == "gladia"

    def test_reports_confidence(self):
        agent, _ = _make_metered_agent()
        assert agent.reports_confidence is True

    def test_translation_enabled_is_false_by_default(self):
        agent, _ = _make_metered_agent()
        assert agent.translation_enabled is False

    def test_translation_enabled_follows_config(self):
        agent, _ = _make_metered_agent(
            translation_enabled=True, translation_target_languages=["pt"]
        )
        assert agent.translation_enabled is True


class TestProviderErrors:
    def _agent(self, region=None):
        registry = CollectorRegistry()
        # Real plugin STT: its emitter delivers the events.
        # region is passed explicitly: another test module loads .env, which can
        # set GLADIA_REGION.
        agent = GladiaSttAgent(
            GladiaConfig(api_key="fake-key", region=region),
            metrics=SttMetrics(registry),
        )
        return agent, registry

    def _errors(self, registry, region="eu-west"):
        return {
            (s.labels["phase"], s.labels["reason"], s.labels["recoverable"]): s.value
            for metric in registry.collect()
            if metric.name == "bbb_stt_provider_errors"
            for s in metric.samples
            if s.name == "bbb_stt_provider_errors_total"
            and s.labels["provider"] == "gladia"
            and s.labels["region"] == region
        }

    def _emit(self, agent, error, recoverable):
        agent.stt.emit(
            "error",
            stt.STTError(
                timestamp=0.0, label="gladia", error=error, recoverable=recoverable
            ),
        )

    def test_labels_the_configured_region(self):
        agent, registry = self._agent(region="us-west")

        self._emit(agent, _handshake_error(503), recoverable=False)

        assert self._errors(registry, region="us-west") == {
            ("connect", "http_5xx", "false"): 1.0
        }

    def test_counts_each_retried_attempt_apart_from_the_last(self):
        agent, registry = self._agent()

        for _ in range(3):
            self._emit(agent, _init_failure(401), recoverable=True)
        self._emit(agent, _init_failure(401), recoverable=False)

        assert self._errors(registry) == {
            ("connect", "auth", "true"): 3.0,
            ("connect", "auth", "false"): 1.0,
        }
