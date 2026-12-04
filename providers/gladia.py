import functools
import logging
import os
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal

from livekit.agents import APIError, stt
from livekit.plugins.gladia import STT as GladiaSTT

from config import (
    _get_bool_env,
    _get_float_env,
    _get_json_env,
    _get_list_env,
    _get_map_env,
)
from metrics import (
    DISCARD_LOW_CONFIDENCE,
    EVENT_TYPE_FINAL,
    EVENT_TYPE_INTERIM,
    PROVIDER_ERROR_CONNECTION,
    PROVIDER_ERROR_HTTP_5XX,
    PROVIDER_ERROR_TIMEOUT,
    SttMetrics,
)
from providers.base import BaseSttAgent, BaseSttConfig
from providers.errors import classify_provider_error

# Mirrors the plugin's default region.
DEFAULT_REGION = "eu-west"

# Errors a region outage causes. Auth, 4xx and rate-limit errors would fail
# in any region.
FAILOVER_REASONS = frozenset(
    {PROVIDER_ERROR_HTTP_5XX, PROVIDER_ERROR_CONNECTION, PROVIDER_ERROR_TIMEOUT}
)


def _region_failed(error: BaseException) -> bool:
    _, reason = classify_provider_error(error)
    # A 5xx counts as the region's, even on the session request, which names
    # the region. If api.gladia.io itself failed, failover costs one attempt.
    if reason == PROVIDER_ERROR_HTTP_5XX:
        return True

    # Any other session-request failure (the plugin wraps it in an APIError)
    # happens at api.gladia.io, which every region shares.
    seen = []
    while error is not None and error not in seen:
        if isinstance(error, APIError):
            return False
        seen.append(error)
        error = error.__cause__
    return reason in FAILOVER_REASONS


DEFAULT_TRANSLATION_LANG_MAP = "de:de-DE,en:en-US,es:es-ES,fr:fr-FR,hi:hi-IN,it:it-IT,ja:ja-JP,pt:pt-BR,ru:ru-RU,zh:zh-CN"


# This is a mapping of the Gladia STT plugin configuration options to environment variables.
# The plugin uses the defaults if the environment variables are not set.
# See https://github.com/livekit/livekit-agents/blob/main/livekit/plugins/gladia/stt.py
@dataclass
class GladiaConfig(BaseSttConfig):
    api_key: str | None = field(default_factory=lambda: os.getenv("GLADIA_API_KEY"))
    min_confidence_interim: float = field(
        default_factory=lambda: _get_float_env(
            "GLADIA_MIN_CONFIDENCE_INTERIM",
            _get_float_env("GLADIA_MIN_CONFIDENCE", 0.1),
        )
    )
    min_confidence_final: float = field(
        default_factory=lambda: _get_float_env(
            "GLADIA_MIN_CONFIDENCE_FINAL",
            _get_float_env("GLADIA_MIN_CONFIDENCE", 0.1),
        )
    )
    model: str | None = field(default_factory=lambda: os.getenv("GLADIA_MODEL", None))
    base_url: str | None = field(
        default_factory=lambda: os.getenv("GLADIA_BASE_URL", None)
    )
    interim_results: bool | None = field(
        default_factory=lambda: _get_bool_env("GLADIA_INTERIM_RESULTS", None)
    )
    languages: List[str] | None = field(
        default_factory=lambda: _get_list_env("GLADIA_LANGUAGES", None)
    )
    code_switching: bool | None = field(
        default_factory=lambda: _get_bool_env("GLADIA_CODE_SWITCHING", False)
    )
    sample_rate: int = field(
        default_factory=lambda: int(os.getenv("GLADIA_SAMPLE_RATE", 16000))
    )
    bit_depth: int = field(
        default_factory=lambda: int(os.getenv("GLADIA_BIT_DEPTH", 16))
    )
    channels: int = field(default_factory=lambda: int(os.getenv("GLADIA_CHANNELS", 1)))
    encoding: Literal["wav/pcm", "wav/alaw", "wav/ulaw"] = field(
        default_factory=lambda: os.getenv("GLADIA_ENCODING", "wav/pcm")
    )
    endpointing: float | None = field(
        default_factory=lambda: _get_float_env("GLADIA_ENDPOINTING", 0.01)
    )
    maximum_duration_without_endpointing: float | None = field(
        default_factory=lambda: _get_float_env(
            "GLADIA_MAXIMUM_DURATION_WITHOUT_ENDPOINTING", None
        )
    )
    region: str | None = field(default_factory=lambda: os.getenv("GLADIA_REGION", None))
    # Not a plugin option. Regions to try, in order, when `region` is down.
    # Off by default: failover sends audio to other regions.
    fallback_regions: List[str] | None = field(
        default_factory=lambda: _get_list_env("GLADIA_FALLBACK_REGIONS", None)
    )
    region_retry_after_s: float = field(
        default_factory=lambda: _get_float_env("GLADIA_REGION_RETRY_AFTER_S", 60.0)
    )
    # Never passed to the plugin: the agent reads it only to log a warning (see GladiaSttAgent).
    energy_filter: bool | None = field(
        default_factory=lambda: _get_bool_env("GLADIA_ENERGY_FILTER", None)
    )

    translation_enabled: bool | None = field(
        default_factory=lambda: _get_bool_env("GLADIA_TRANSLATION_ENABLED", None)
    )
    translation_target_languages: List[str] | None = field(
        default_factory=lambda: _get_list_env(
            "GLADIA_TRANSLATION_TARGET_LANGUAGES", None
        )
    )
    translation_model: str | None = field(
        default_factory=lambda: os.getenv("GLADIA_TRANSLATION_MODEL", None)
    )
    translation_match_original_utterances: bool | None = field(
        default_factory=lambda: _get_bool_env(
            "GLADIA_TRANSLATION_MATCH_ORIGINAL_UTTERANCES", None
        )
    )
    translation_lipsync: bool | None = field(
        default_factory=lambda: _get_bool_env("GLADIA_TRANSLATION_LIPSYNC", None)
    )
    translation_context_adaptation: bool | None = field(
        default_factory=lambda: _get_bool_env(
            "GLADIA_TRANSLATION_CONTEXT_ADAPTATION", None
        )
    )
    translation_context: str | None = field(
        default_factory=lambda: os.getenv("GLADIA_TRANSLATION_CONTEXT", None)
    )
    translation_informal: bool | None = field(
        default_factory=lambda: _get_bool_env("GLADIA_TRANSLATION_INFORMAL", None)
    )

    translation_lang_map: Dict[str, str] = field(
        default_factory=lambda: _get_map_env(
            "GLADIA_TRANSLATION_LANG_MAP", DEFAULT_TRANSLATION_LANG_MAP
        )
    )

    custom_vocabulary: List[Any] | None = field(
        default_factory=lambda: _get_json_env("GLADIA_CUSTOM_VOCABULARY")
    )
    custom_spelling: Dict[str, List[str]] | None = field(
        default_factory=lambda: _get_json_env("GLADIA_CUSTOM_SPELLING")
    )

    pre_processing_audio_enhancer: bool = field(
        default_factory=lambda: _get_bool_env(
            "GLADIA_PRE_PROCESSING_AUDIO_ENHANCER", True
        )
    )
    pre_processing_speech_threshold: float | None = field(
        default_factory=lambda: _get_float_env(
            "GLADIA_PRE_PROCESSING_SPEECH_THRESHOLD", 0.7
        )
    )

    def to_stt_kwargs(self):
        # Exclude None values so defaults are used by the plugin
        data = {
            "api_key": self.api_key,
            "model": self.model,
            "base_url": self.base_url,
            "interim_results": self.interim_results,
            "languages": self.languages,
            "code_switching": self.code_switching,
            "sample_rate": self.sample_rate,
            "bit_depth": self.bit_depth,
            "channels": self.channels,
            "encoding": self.encoding,
            "endpointing": self.endpointing,
            "maximum_duration_without_endpointing": self.maximum_duration_without_endpointing,
            "region": self.region,
            "translation_enabled": self.translation_enabled,
            "translation_target_languages": self.translation_target_languages,
            "translation_model": self.translation_model,
            "translation_match_original_utterances": self.translation_match_original_utterances,
            "translation_lipsync": self.translation_lipsync,
            "translation_context_adaptation": self.translation_context_adaptation,
            "translation_context": self.translation_context,
            "translation_informal": self.translation_informal,
            "custom_vocabulary": self.custom_vocabulary,
            "custom_spelling": self.custom_spelling,
            "pre_processing_audio_enhancer": self.pre_processing_audio_enhancer,
            "pre_processing_speech_threshold": self.pre_processing_speech_threshold,
        }
        return {k: v for k, v in data.items() if v is not None}


gladia_config = GladiaConfig()


class GladiaSttAgent(BaseSttAgent):
    provider_name = "gladia"

    def __init__(self, config: GladiaConfig, metrics: SttMetrics | None = None):
        super().__init__(config, metrics)
        if config.energy_filter:
            # In livekit-plugins-gladia 1.4.2 the filter sends stop_recording
            # when audio resumes after 1.5 s of quiet, and on Gladia that ends
            # the session.
            logging.warning(
                "GLADIA_ENERGY_FILTER is not supported and is ignored: it ends "
                "transcription at the speaker's first pause of 1.5 s or longer."
            )
        self.region = config.region or DEFAULT_REGION
        self.regions = list(
            dict.fromkeys([self.region, *filter(None, config.fallback_regions or [])])
        )
        self._stts = {}
        for region in self.regions:
            region_stt = GladiaSTT(**{**config.to_stt_kwargs(), "region": region})
            region_stt.on("error", functools.partial(self._on_stt_error, region))
            self._stts[region] = region_stt
        self.stt = self._stts[self.region]
        if config.fallback_regions and len(self.regions) == 1:
            logging.warning(
                f"GLADIA_FALLBACK_REGIONS names no region other than {self.region}: "
                "region failover is off."
            )
        # Failed region -> time.monotonic() at which it may be tried again.
        self._region_retry_at: Dict[str, float] = {}
        # Stream -> regions its session has tried, in order; the last is the
        # stream's own. An attempt can take longer to fail than
        # region_retry_after_s, so the skip alone could send a session back to
        # a region it already tried.
        self._stream_regions = weakref.WeakKeyDictionary()
        # Set by a failover for _create_stt_stream() to pick up.
        self._failover_regions: tuple[str, ...] | None = None

    def _on_stt_error(self, region: str, error: stt.STTError) -> None:
        # The SDK's retried session-init failures show only here; the pipeline
        # sees just the final error.
        phase, reason = classify_provider_error(error.error)
        self.metrics.provider_error(
            self.provider_name,
            phase,
            reason,
            region=region,
            recoverable=error.recoverable,
        )

    def _available_region(self, tried: tuple[str, ...] = ()) -> str | None:
        now = time.monotonic()
        for region in self.regions:
            if region not in tried and self._region_retry_at.get(region, 0.0) <= now:
                return region
        return None

    def _after_connect_failure(self, user_id: str, stream, error: Exception) -> None:
        tried = self._stream_regions.get(stream)
        if tried is None or not _region_failed(error):
            return

        _, reason = classify_provider_error(error)
        region = tried[-1]
        retry_after = self.config.region_retry_after_s
        self._region_retry_at[region] = time.monotonic() + retry_after
        next_region = self._available_region(tried)
        settings = self.participant_settings.get(user_id, {})
        locale, provider = settings.get("locale"), settings.get("provider")
        if next_region is None or self._shutdown.is_set() or not (locale and provider):
            return

        logging.warning(
            f"Gladia region {region} failed ({reason}): restarting {user_id}'s "
            f"transcription in {next_region}. New sessions skip {region} for "
            f"{retry_after:g} s."
        )
        self._failover_regions = (*tried, next_region)
        try:
            self.start_transcription_for_user(user_id, locale, provider)
        finally:
            # _create_stt_stream() clears it, so still set means no stream opened.
            restarted = self._failover_regions is None
            self._failover_regions = None
        if restarted:
            self.metrics.region_failover(self.provider_name, region, next_region)

    @property
    def reports_confidence(self) -> bool:
        return True

    @property
    def translation_enabled(self) -> bool:
        return bool(self.config.translation_enabled)

    @property
    def translation_lang_map(self) -> Dict[str, str]:
        return self.config.translation_lang_map

    def _create_stt_stream(self, locale: str | None) -> stt.SpeechStream:
        tried = self._failover_regions
        self._failover_regions = None
        if tried is None:
            # Every region failed recently: still try the configured one.
            tried = (self._available_region() or self.region,)
        region_stt = self._stts[tried[-1]]
        # A None locale ("auto") omits the language so Gladia auto-detects.
        if locale is None:
            stream = region_stt.stream()
        else:
            stream = region_stt.stream(language=locale)
        self._stream_regions[stream] = tried
        return stream

    def _audio_stream_options(self) -> dict:
        # The plugin sends 100 ms chunks, so 100 ms frames add no delay.
        return {
            "sample_rate": self.config.sample_rate,
            "num_channels": self.config.channels,
            "frame_size_ms": 100,
        }

    def _should_emit(self, event: stt.SpeechEvent) -> bool:
        if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
            min_confidence = self.config.min_confidence_final
            event_type = EVENT_TYPE_FINAL
        elif event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
            min_confidence = self.config.min_confidence_interim
            event_type = EVENT_TYPE_INTERIM
        else:
            return True

        for alt in event.alternatives:
            if alt.confidence < min_confidence:
                logging.debug(
                    f"Discarding transcript: low confidence "
                    f"({alt.confidence} < {min_confidence})."
                )
                self.metrics.transcript_discarded(
                    self.provider_name, event_type, DISCARD_LOW_CONFIDENCE
                )
                return False

        return True
