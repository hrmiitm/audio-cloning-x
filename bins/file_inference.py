"""Offline file conversion with quiet joins for sources over the model's window limit."""

import numpy as np

OFFLINE_MAX_SECONDS = 30  # Maximum duration of one semantic encoder pass.


def convert_offline_array(convert_window, wav, sample_rate, hop_length, progress=None):
    """Convert a mono waveform and return exactly the original sample count.

    The callback converts one hop-aligned window to an array of the same length.
    """
    sample_count = len(wav)
    if not sample_count:
        raise ValueError("source audio is empty")
    padding = -sample_count % hop_length
    if padding:
        wav = np.pad(wav, (0, padding))
    if len(wav) <= OFFLINE_MAX_SECONDS * sample_rate:
        return convert_window(wav)[:sample_count]

    # Choose the quietest two adjacent hops around each cut. Keep up to 1.6 s of
    # context on either side, then crossfade only the hop centered on the cut.
    min_hops = 16 * sample_rate // hop_length
    max_hops = 20 * sample_rate // hop_length
    context = round(1.6 * sample_rate / hop_length) * hop_length
    if not 0 < min_hops < max_hops or context < hop_length:
        raise ValueError("hop length is too large for offline conversion")
    frames = wav.reshape(-1, hop_length)
    cuts = [0]
    while len(wav) - cuts[-1] > max_hops * hop_length:
        first = cuts[-1] // hop_length + min_hops
        stop = cuts[-1] // hop_length + max_hops
        hop_power = np.square(frames[first - 1:stop]).mean(axis=1)
        energy = hop_power[:-1] + hop_power[1:]
        cuts.append((first + int(energy.argmin())) * hop_length)
    cuts.append(len(wav))

    half_hop = hop_length // 2
    fade_in = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, hop_length))).astype(wav.dtype)
    fade_out = 1 - fade_in
    result = np.empty_like(wav)
    for left, right in zip(cuts, cuts[1:]):
        start = max(0, left - context)
        end = min(len(wav), right + context)
        window = wav[start:end]
        converted = convert_window(window)
        if converted.shape != window.shape:
            raise RuntimeError("model changed the length of an offline audio window")
        write_start = left - half_hop if left else 0
        write_end = right + hop_length - half_hop if right < len(wav) else right
        section = converted[write_start - start:write_end - start]
        if left:
            fade_end = write_start + hop_length
            result[write_start:fade_end] *= fade_out
            result[write_start:fade_end] += section[:hop_length] * fade_in
            result[fade_end:write_end] = section[hop_length:]
        else:
            result[:write_end] = section
        if progress:
            progress(min(right / sample_count, 1.0))
    return result[:sample_count]
