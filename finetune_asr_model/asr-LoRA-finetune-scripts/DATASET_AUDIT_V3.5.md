# Dataset readiness audit (2026-08-16)

## Measured inventory

The audit inspected the JSONL and WAV headers under `Datasets/` without changing
the raw data.

| Source | Clips | Hours | Primary label | Notes |
|---|---:|---:|---|---|
| Children_Voice | 256 | 1.04 | Vietnamese | Long, clean-looking clips; 16 kHz mono |
| English_Everyday_Conversation | 10,726 | 17.00 | English | 16 kHz mono; repeated short phrases |
| First_ElevenLab | 7,718 | 12.09 | EN/VI | Synthetic/TTS source; 16 kHz mono |
| LibriSpeech | 5,000 | 17.78 | English | Read speech; 16 kHz mono |
| Negative_Samples | 1,000 | 1.55 | None/empty | 500 noise, 500 digital-zero silence; 16 kHz mono |
| Second_elevenlabs_ds | 2,749 | 6.52 | Vietnamese | Synthetic/TTS source; 16 kHz mono |
| ambient_noise_audio | 288 | 0.41 | None/empty | 221 filenames are `ambient_crowd`; review required |
| audio_MDD | 4,266 | 4.91 | Vietnamese | Speaker-like filename IDs; wide level/clipping range |
| vietnamese-english-voice | 8,436 | 18.91 | EN/VI | One speaker; 22.05/24 kHz; restricted commercial use |
| vinhdq17_data | 8,090 | 36.32 | Vietnamese | 48 kHz stereo media; source metadata missing from JSONL |
| **Total** | **48,529** | **116.52** | 22,242 EN / 24,999 VI / 1,288 None | Before content deduplication |

All 47,529 referenced WAVs exist and their headers decode. Four
`vinhdq17_data` clips exceed the preparer's 30-second limit (maximum 44.029 s).
The resampling collator converts non-16 kHz/stereo sources to 16 kHz mono at
training time.

## Integrity findings

- 321 exact-audio duplicate groups (321 extra files) were found; none crossed
  dataset directories.
- 201 exact-audio groups (402 rows) in `vinhdq17_data` have conflicting
  transcripts. The preparer discards all members of each conflicting group.
- 120 additional exact duplicate files have identical labels and are reduced to
  one row.
- After rejecting the four long clips and deduplicating safely, 48,002 examples
  remain. The immutable dataset fingerprint is
  `e70b1aaa0175f9b07161ad3f960e0f01dde6c577d56a57095cc580d84df6175d`.
- A verified 5%/5% reference split (including the owner-reviewed crowd clips) wrote
  42,820 train, 2,672 validation, and 2,510 test rows. The validation and test
  splits each contain 64 negatives. This is useful for regression checks but is
  still too small to substantiate a 1% hallucination claim.
- There are 1,590 extra rows with an exact repeated non-empty transcript. These
  are not automatically errors: several are different speakers reading the same
  prompt and remain useful. Exact waveform duplication is the dedup boundary.
- `audio_MDD/test_data.jsonl` contains 421 audio paths but no transcripts. It is
  excluded by default and cannot support WER/CER until labeled.
- 43,259 source rows lack usable group metadata and therefore use utterance-level
  split fallback. Add speaker/session/video IDs before claiming source-isolated
  validation.

## Acoustic observations

Header-level and sampled PCM checks show heterogeneous loudness and recording
formats. In a deterministic sample, median RMS ranged from about -14.5 dBFS
(`First_ElevenLab`) to -26.7 dBFS (`audio_MDD`). Some sampled `audio_MDD` clips
had substantial clipping. This variation can be useful, but the most clipped or
mislabeled cases should be reviewed with listening and alignment checks.

The audit cannot establish transcript correctness, speech presence inside
`ambient_crowd`, consent, or licensing from waveform statistics. Those require
human/source review.

The added `Negative_Samples` data contains 500 noise clips (0.778 hours) and
500 silence clips (0.767 hours), ranging from about 1 to 10 seconds. All 500
silence waveforms are exact digital zero rather than microphone room tone. One
silence file duplicates another and is removed automatically. Keep these clips
for empty-buffer behavior, but add independent real-device silence, room tone,
gain hiss, start/stop artifacts, and packet gaps for production evaluation.

## Readiness decision

**Conditional no-go for a production claim; go for a bounded research pilot
after the negative clips and licenses are reviewed.** The added negatives make
the pilot materially better, but they lack source metadata and include
digital-zero silence. Production microphone coverage, real silence diversity,
source/speaker isolation, and an independently labeled test set remain
inadequate. Collect those before treating lower loss or same-source validation
as an improvement.
