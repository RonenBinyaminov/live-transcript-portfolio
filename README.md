# Live Transcript

**Live captions of a call, in Hebrew and English, on my own computer. It tells the speakers apart, and a small helper writes a note when somebody asks a question.**

<p align="center"><img src="docs/images/pane-call.png" width="560" alt="The Transcript pane during a demo call: Ronen, Speaker 1 and Speaker 2, with a Check button on each question and the helper's notes below"></p>

<p align="center"><sub>The call in the pictures is a made-up demo, voiced by text-to-speech.</sub></p>

> This is a portfolio page for a personal project, not a product to install. It explains what I built and shows a part of the code. I planned, tested and measured it myself, and wrote the code with AI coding tools.

## Why I built it

Meeting bots help after a call. I wanted help during it, without a bot in the meeting and without sending the audio to anybody.

- **No bot joins.** It listens to the microphone and to what the PC plays, so it works with any meeting app.
- **No audio leaves the computer.** Speech recognition runs on my own GPU.
- **It sits beside the chat.** The captions are a pane inside the Claude desktop app, and one click hands a question to Claude with the lines around it.

## What it does

### Captions about a second after the words

- **Local speech recognition** with [faster-whisper](https://github.com/SYSTRAN/faster-whisper): the ivrit-ai model for Hebrew, Whisper turbo for English.
- **A language for each side.** When a side switches language, its last lines are decoded again and replaced in place.
- **Hebrew and English in one pane**, each paragraph in its own direction.

### Who said what

The other side is split by voice: Speaker 1, Speaker 2 and so on. A voice keeps its number for the whole call. No names are shown, by design.

A local voice model turns each line into a voice vector and compares it with the voices heard so far.

<p align="center"><img src="docs/images/speaker-split.png" width="480" alt="Flowchart: a line with at least one second of voice becomes a voice vector, joins the closest known voice at similarity 0.45 or more, else becomes a new speaker"></p>

**Measured** against an offline speaker split of a 51 minute recording with several speakers: 0.97 purity, and 94% of the speaker changes were caught. The voice vector takes about 110 ms for a line on two CPU threads, at the same time as the GPU reads the words, so the captions are not slower for it.

### A helper that follows the call

When somebody asks something, the helper writes one or two short notes: what was asked and what to check. A Check button sends the question to Claude with the lines around it.

<p align="center"><img src="docs/images/helper.png" width="560" alt="The helper's notes in Hebrew for the three questions, each with a Check button"></p>

### A screen it can see

I can lock one monitor for one Claude session. It keeps a picture when the screen changes and writes a one-line note for it. Windows such as password managers are blacked out first, and text that looks like a secret is removed.

## How it works

![Architecture: microphone and PC audio go to local transcription and the local speaker split, a local feed drives the Transcript pane and the helper, and only Check and the screen tool reach the Claude session](docs/images/how-it-works.png)

## Privacy

| What | Where it goes | How long |
| --- | --- | --- |
| Call audio | Memory of the local service only | Never written to disk |
| Voice vectors | Memory of the local service only | One call |
| The transcript | A local file for each call | 30 days, then deleted |
| Logs | Local files | Times and numbers only, never text |
| Helper notes and Check | Claude, as text | The last minutes of the call, or up to 12 lines |
| Pictures of the locked screen | Claude, with private windows blacked out | Until I unlock the screen |

## What was hard

- **Two voices that sound alike.** A low limit merged two people into one, a high limit split one person into many. I measured several limits on recordings and chose 0.45.
- **Short lines.** Under one second there is too little voice to recognise, so such a line stays with the previous speaker.
- **Windows sends no audio while nothing plays.** The gaps are filled with silence, so the times of the lines stay true.
- **The GPU falls asleep between sentences.** A tiny pass while somebody speaks keeps it awake, so the next line does not wait.

## The code here

| File | What it shows |
| --- | --- |
| [`src/live_transcript/voices.py`](src/live_transcript/voices.py) | Telling voices apart: audio features in numpy, the voice model, online clustering |
| [`src/live_transcript/segmenter.py`](src/live_transcript/segmenter.py) | Cutting live audio into lines, with the clock kept true |
| [`src/live_transcript/audio.py`](src/live_transcript/audio.py) | Microphone and PC audio on Windows, resampled to 16 kHz |
| [`src/live_transcript/redact.py`](src/live_transcript/redact.py) | Removing secrets from screen text |
| [`tests/`](tests) | Tests for the voice split, the audio and the redaction |

Not here: the app interface, the prompts, the language routing, the models, and an echo filter and a feed format that follow a private project of a colleague.

## Credits

[faster-whisper](https://github.com/SYSTRAN/faster-whisper), [ivrit-ai](https://huggingface.co/ivrit-ai), OpenAI's Whisper, [Silero VAD](https://github.com/snakers4/silero-vad), [WeSpeaker](https://github.com/wenet-e2e/wespeaker)'s ResNet34 (CC BY 4.0, VoxCeleb) through [pyannote](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM), and [ONNX Runtime](https://onnxruntime.ai).

## License

All rights reserved. The code is here to be read, not reused.
