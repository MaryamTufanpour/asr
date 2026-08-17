# Automatic Speech Recognition (ASR) System

The Automatic Speech Recognition (ASR) System is an AI-powered solution that converts spoken language into text. Beyond standalone transcription, it's integrated with the liveness-detection system to support **active liveness** — challenging a user to speak a prompted phrase in real time, so the system can verify a live, present speaker rather than a recording or replay.


> Fine-tuned and deployed a production speech-recognition system by adapting a large pretrained speech foundation model with a lightweight, parameter-efficient adapter — reaching strong transcription accuracy at a fraction of full fine-tuning's cost — then integrated it into a real-time identity-verification workflow as an active liveness check. **Also ran a rigorous, honestly-reported research investigation into audio-visual sync detection, evaluating both existing open-source models and custom feature-based methods to scope what a production-ready solution would require.**

> This repository documents the system design and approach. Fine-tuned model weights, proprietary evaluation data, and internal deployment configuration are not included, as this work was developed under contract for a commercial identity-verification product.

## Key Features

- **Speech-to-text conversion** — accurately transcribes spoken language, supporting both real-time interaction and batch transcription.
- **Noise-robust performance** — built on a large-scale pretrained speech foundation model, giving strong accuracy even in noisy, uncontrolled audio conditions typical of mobile capture.
- **Real-time processing** — delivers transcription fast enough for interactive, in-flow verification steps.
- **Active liveness integration** — spoken-phrase verification adds a real-time behavioral signal on top of passive video liveness checks.

## System Overview

```mermaid
flowchart LR
    A[Audio Input] --> B[Resample to 16kHz]
    B --> C[Feature Extraction<br/><i>processor</i>]
    C --> D[ASR Model<br/><i>foundation backbone + fine-tuned adapter</i>]
    D --> E[Transcript]
    E --> F{Liveness Workflow}
    F --> G[Match Against<br/>Prompted Phrase]
    G --> H[Active Liveness<br/>Signal]
```

## Modeling Approach

**Parameter-efficient fine-tuning (PEFT).** Rather than fine-tuning an entire speech foundation model, the approach fine-tunes a lightweight adapter on top of a frozen pretrained backbone — a large (~1B parameter) self-supervised speech model, pretrained on a massive multilingual audio corpus, paired with a small (~2.5M parameter) trainable adapter. Training only the adapter is dramatically cheaper than full fine-tuning while still reaching strong, competitive accuracy on the target language — a good example of PEFT/LoRA-style efficiency applied to speech rather than text. Both Meta's MMS architecture and OpenAI's Whisper were evaluated as candidate backbones for this approach.

**Data preparation.** Working from a public, large-scale multilingual speech corpus (Common Voice), the raw dataset needed meaningful cleanup before it was training-ready:

```mermaid
flowchart LR
    A[Raw Corpus] --> B[Drop Non-Text Metadata<br/><i>speaker/demographic columns</i>]
    B --> C[Strip Non-Phonetic Punctuation]
    C --> D[Normalize Orthographic<br/>Character Variants]
    D --> E[Filter Foreign-Script<br/>Sentences]
    E --> F[Filter Over-Long Audio]
    F --> G[Build Character Vocabulary<br/>+ UNK/PAD tokens]
    G --> H[Cleaned, Resampled<br/>Training Set]
```

A character-level vocabulary (plus `UNK`/`PAD` tokens) was built directly from the cleaned corpus and wrapped into a standard tokenizer + feature-extractor + processor pipeline, keeping the approach portable to other target languages with minimal changes.

## Audio-Visual Liveness Research

Alongside the core ASR pipeline, a parallel research track explored whether **audio-visual synchronization** — checking that lip movement matches the spoken audio — could add another layer of anti-replay signal. Two directions were evaluated:

1. **Existing open-source sync models** (SyncNet, VocaLiST) — both showed weak generalization to our capture conditions, and inference latency (particularly for VocaLiST) ruled out real-time deployment as-is.
2. **Feature-based correlation** — directly comparing lip-openness, short-time audio energy, amplitude envelope, and voice-activity-detection signals (WebRTC VAD, Silero VAD) against each other as a lighter-weight synchronization metric.

Neither direction was accurate or fast enough to ship, and that's a useful result in its own right: it scoped what a production-viable audio-visual liveness signal would actually require, and ruled out two plausible-looking approaches before investing further engineering time in them.

## Tech Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `PEFT` · `Wav2Vec2 / MMS` · `Whisper` ·`Common Voice` · `gRPC` · `Docker`


## Demo

**[Live interactive demo ↗](https://maryamtufanpour.github.io/demos/asr.html)** — walks through the audio capture → preprocessing → transcription → active-liveness match flow, step by step.

*The demo uses a synthetic waveform and placeholder transcript — no real audio, personal data, or production model output is shown.*

