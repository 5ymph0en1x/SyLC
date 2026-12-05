# -*- coding: utf-8 -*-
"""Pure policy for HDMI / S-PDIF audio bitstream passthrough.

No Qt and no mpv in here: these helpers only decide WHAT to ask of mpv and how
to read what mpv reports, so they can be unit-tested without a sound card.

Facts this policy is built on -- measured against the bundled mpv-2.dll
(v0.39.0) on an audio-only core (vid=no), the configuration SyLC's native
MVC/HEVC/2D->3D paths use:

* With ``audio-spdif`` set, mpv selects a pass-through "decoder" and opens the
  WASAPI endpoint in exclusive mode by itself. When the endpoint accepts the
  format the clock (``time-pos``) advances exactly as with PCM.
* When the endpoint REFUSES the format, mpv logs an error, falls back to the
  PCM decoder internally... and then sits there: no audio output is opened and
  ``time-pos`` stays frozen until something restarts playback. Because SyLC's
  video is slaved to that clock, a refused bitstream would freeze the picture.
  A zero-length relative seek restarts it in ~20 ms. The player therefore owns
  the fallback (see AudioPassthroughMixin) instead of trusting mpv's.
* That internal fallback is sticky for the current file, but the NEXT file
  would attempt and stall again. A refused codec is therefore dropped from the
  list for the rest of the session.
* ``audio-spdif`` changed at runtime is NOT applied to the playing track: only
  a fresh track selection (or a new file) re-selects the decoder.
* A lavfi filter (the VU meter's astats) cannot process a bitstream; mpv
  disables it with an error and leaves it inert in the chain (seeks and the
  bitstream are unaffected). The mixin re-arms it as soon as a PCM output is
  reported.
* With its default driver list, mpv answers a WASAPI refusal by probing its
  other audio drivers (OpenAL, then SDL) with the bitstream. They cannot carry
  it either, and opening/closing them back to back deadlocks mpv's core about
  one start in four (native stacks: core thread parked inside the fallback
  driver; every synchronous mpv call from the GUI then never returns). While
  passthrough is on the driver list is therefore pinned to WASAPI, the only
  Windows driver able to bitstream -- see ao_option().
"""

import sys

# Codecs offered to the receiver, in mpv's ``--audio-spdif`` vocabulary.
# 'dts-hd' also covers plain DTS; 'dts' (core only) is the fallback rung used
# when the output refuses DTS-HD (S/PDIF, ARC).
PASSTHROUGH_CODECS = ('ac3', 'eac3', 'dts-hd', 'truehd')

# mpv sample-format name (audio-params/format) -> --audio-spdif token.
_FORMAT_TOKEN = {
    'spdif-ac3': 'ac3',
    'spdif-eac3': 'eac3',
    'spdif-dts': 'dts',
    'spdif-dtshd': 'dts-hd',
    'spdif-truehd': 'truehd',
}


def is_bitstream_format(fmt):
    """True when an mpv sample-format name denotes a compressed bitstream."""
    return isinstance(fmt, str) and fmt.startswith('spdif-')


def format_of(params):
    """Sample-format name out of an mpv ``audio-params``-style node, or None."""
    if isinstance(params, dict):
        fmt = params.get('format')
        return fmt if isinstance(fmt, str) else None
    return None


def token_for_format(fmt):
    """The --audio-spdif token a bitstream sample format was selected by."""
    return _FORMAT_TOKEN.get(fmt)


def spdif_option(enabled, refused=()):
    """Value for mpv's ``audio-spdif`` option.

    ``refused`` holds the tokens this session's output has already turned
    down. DTS degrades one rung at a time: DTS-HD refused -> offer the DTS
    core; core refused as well -> decode DTS to PCM.
    """
    if not enabled:
        return ''
    refused = set(refused or ())
    tokens = [t for t in ('ac3', 'eac3') if t not in refused]
    if 'dts-hd' not in refused:
        tokens.append('dts-hd')
    elif 'dts' not in refused:
        tokens.append('dts')
    if 'truehd' not in refused:
        tokens.append('truehd')
    return ','.join(tokens)


def ao_option(enabled):
    """Value for mpv's ``ao`` (audio driver list) option.

    Off: '' -- mpv's own probing order, the historical behaviour. On: WASAPI
    alone, so a refused bitstream fails cleanly instead of being offered to
    drivers that cannot carry it (module docstring: the deadlock that causes).
    PCM is unaffected: WASAPI is already mpv's first choice on Windows.
    """
    if enabled and sys.platform == 'win32':
        return 'wasapi'
    return ''


def is_refusal_message(level, prefix, text):
    """True for the mpv log lines that mean "the output turned the bitstream down".

    Only error-level lines are requested from mpv, so this runs a handful of
    times per session at most. The caller still confirms against the live
    decoder format before acting: the second pattern also fires when a PCM
    output cannot be opened.
    """
    if level not in ('error', 'fatal'):
        return False
    text = text or ''
    if 'Passthrough format unsupported' in text:
        return True
    return (prefix or '').startswith('ao') and 'Failed to initialize audio driver' in text


__all__ = [
    'PASSTHROUGH_CODECS', 'ao_option', 'format_of', 'is_bitstream_format',
    'is_refusal_message', 'spdif_option', 'token_for_format',
]
