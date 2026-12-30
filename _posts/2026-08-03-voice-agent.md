---
title: 'Building a Desktop Voice Agent'
date: 2026-08-03
permalink: /blog/voice-agent/
toc_left: true
tags:
  - voice
  - agents
  - llm-systems
excerpt: "A self-hosted voice agent that operates my Mac: how it's put together, the choices behind each part, why interruptions are the hard part, where the latency goes, and the loop I'm building to improve it."
---

I built a voice agent that operates my Mac end to end. You talk to it the way you'd talk to a
person, interrupting it and correcting yourself mid-sentence, and it turns that into real actions:
searching flights against my calendar, building Spotify playlists, drafting Gmail replies, and
shopping on real websites by reading the screen.

Under the hood it's a full stack. Echo cancellation and a staged interruption detector let you cut
it off without it cutting itself off. Whisper, Kokoro and a 32B vision model run self-hosted on one
GPU. An intent parser splits one sentence into several tasks, and anything that spends money or
sends a message needs a spoken yes. Around the agent I built an evaluation setup that checks
results in the real world, an Opus 5 judge tested against my own labels, and a self-improving loop
that diagnoses failures, patches them and keeps only what scores better. I've also started
training: DPO on the vision model's dead clicks moved held-out preference accuracy from 0.55 to
0.77.

Here's how each part works and why I built it that way.

<div class="feature-card">
  <span class="feature-card__eyebrow">Demo</span>
  <span class="feature-card__title">Speech in, real work out, including an interruption handled mid-sentence</span>
  <p>Screen recording of the end-to-end flow.</p>
  <a class="demo-link" href="https://drive.google.com/file/d/1VYD-pNZ1JQjTf9YcGA3C4L3KdG8Uwdwj/view?usp=sharing" target="_blank" rel="noopener">Watch the demo</a>
</div>

## Architecture

```mermaid
%%{init: {'flowchart':{'curve':'basis','nodeSpacing':46,'rankSpacing':56,'padding':14}}}%%
flowchart TB

  subgraph SERVE["&nbsp;&nbsp;SERVING&nbsp;&nbsp;&nbsp;1.4 s p50 · end of speech to first audio&nbsp;&nbsp;"]
    direction LR
    MIC(["mic"])
    AEC["AEC3<br><span style='font-size:11px'>cancel own voice</span>"]
    VAD["Silero VAD<br><span style='font-size:11px'>speech probability</span>"]
    STT["Whisper<br><span style='font-size:11px'>self-hosted</span>"]
    PARSE["intent parser<br><b>Haiku 4.5</b><br><span style='font-size:11px'>one call → task list</span>"]
    API["deterministic<br><span style='font-size:11px'>calendar · Gmail<br>Notion · Spotify</span>"]
    VIS["vision policy<br><b>Qwen2.5-VL</b><br><span style='font-size:11px'>DOM + screen</span>"]
    TTS["Kokoro<br><span style='font-size:11px'>streamed</span>"]
    SPK(["speaker"])

    MIC --> AEC --> VAD --> STT --> PARSE
    PARSE --> API
    PARSE --> VIS
    API --> TTS
    VIS --> TTS
    TTS --> SPK
    SPK -. "own voice re-enters" .-> MIC
  end

  subgraph LOOP["&nbsp;&nbsp;IMPROVING&nbsp;&nbsp;&nbsp;offline · no latency budget&nbsp;&nbsp;"]
    direction LR
    RUN["agent run<br><span style='font-size:11px'>transcript · world state</span>"]
    SCORE["judge<br><b>Opus 5</b><br><span style='font-size:11px'>+ deterministic rewards</span>"]
    ORCH["orchestrator<br><span style='font-size:11px'>selects the evidence</span>"]
    RSCH["researcher<br><span style='font-size:11px'>diagnose → patch</span>"]
    RERUN["re-run same task<br><span style='font-size:11px'>the score decides</span>"]

    RUN --> SCORE --> ORCH --> RSCH --> RERUN
    RERUN -. "keep · revert · refused · discard" .-> RUN
  end

  SERVE ==> LOOP


  class PARSE,VIS,SCORE,RSCH model

```

There are two halves. The **serving path** is what runs while you talk, and every step has to be
fast. The **improvement loop** runs offline, so speed doesn't matter there. The loop only works
because the serving path logs what was said, which tasks the agent picked out, and what each
action actually did. That gives a judge something concrete to score.

| Part | What I used | Why |
|---|---|---|
| Speech to text | Whisper large-v3 | open weights, so it runs on my GPU and can transcribe during the end-of-turn wait instead of after it |
| Text to speech | Kokoro | streams in chunks, so playback starts before synthesis finishes |
| Screen understanding | Qwen2.5-VL-32B (AWQ) | decent at pointing to coordinates, and AWQ fits on one 80 GB card with room to serve |
| Intent parsing | Claude Haiku 4.5 | follows the output schema via `tool_choice`, and returns `null` instead of making up a value |
| Judge | Opus 5 | a tier above the model it grades, so it isn't scoring its own style |
| Echo cancellation | WebRTC AEC3 | the only one of three I tested that left no speech-like residue |
| Voice activity | Silero VAD | gives a speech probability per frame instead of a raw volume threshold |

## Design choices

### Where intent parsing runs

I first tried a local 32B model for parsing, since the GPU was already serving the vision model. It
kept breaking the schema. If you didn't say a date, it filled in today's date. If you didn't say
one-way or return, it picked one. Haiku 4.5 followed the schema and returned `null` for anything
you didn't say.

I expected the local model to be much faster, but it took 1.5–2 s per call, only 100–400 ms quicker
than Haiku. A few hundred milliseconds isn't worth wrong bookings, so parsing goes to Haiku and
vision stays local.

### One utterance, many tasks

The obvious approach is to classify each transcript into one intent. Real speech breaks that fast:

> "Find me a flight to Denver on the 23rd — no wait, the 30th, and put on some music."

That has a correction and a second request. A single-intent classifier has to drop one of them. So I
parse each utterance into a **list of tasks**, each with its intent, parameters and dependencies.

<figure class="diagram">
<svg viewBox="0 0 720 214" role="img" aria-labelledby="parse-t">
  <title id="parse-t">One utterance under a single-intent classifier and under a task list</title>
  <g font-family="Inter, system-ui, sans-serif" fill="currentColor">

    <rect x="60" y="8" width="600" height="32" rx="7" fill="var(--d-fill)" stroke="var(--d-line)"/>
    <text x="360" y="28" font-size="11" font-style="italic" text-anchor="middle">"a flight to Denver on the 23rd — no wait, the 30th, and put on some music"</text>

    <path d="M300 40 L300 54 L180 54 L180 68" fill="none" stroke="var(--d-line)"/>
    <path d="M420 40 L420 54 L540 54 L540 68" fill="none" stroke="var(--d-line)"/>
    <polygon points="180,74 176,64 184,64" fill="var(--d-line)"/>
    <polygon points="540,74 536,64 544,64" fill="var(--d-line)"/>

    <text x="180" y="90" font-size="9.5" font-weight="700" text-anchor="middle" letter-spacing="0.06em" fill="var(--d-muted)">SINGLE INTENT</text>
    <rect x="60" y="100" width="240" height="38" rx="7" fill="var(--d-fill)" stroke="var(--d-warn)"/>
    <text x="180" y="124" font-size="11" text-anchor="middle" font-family="JetBrains Mono, monospace">flight_search</text>
    <text x="180" y="158" font-size="9.5" text-anchor="middle" fill="var(--d-warn)">the correction to the 30th is lost</text>
    <text x="180" y="174" font-size="9.5" text-anchor="middle" fill="var(--d-warn)">the music request is dropped</text>

    <text x="540" y="90" font-size="9.5" font-weight="700" text-anchor="middle" letter-spacing="0.06em" fill="var(--d-muted)">TASK LIST</text>
    <rect x="420" y="100" width="240" height="38" rx="7" fill="var(--d-accent-soft)" stroke="var(--d-accent)"/>
    <text x="540" y="117" font-size="10" text-anchor="middle" font-family="JetBrains Mono, monospace">google_flights_search</text>
    <text x="540" y="131" font-size="9.5" text-anchor="middle" fill="var(--d-good)">depart_date: 2026-08-30</text>
    <rect x="420" y="146" width="240" height="30" rx="7" fill="var(--d-accent-soft)" stroke="var(--d-accent)"/>
    <text x="540" y="166" font-size="10" text-anchor="middle" font-family="JetBrains Mono, monospace">spotify_play</text>

    <text x="540" y="198" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">correction resolved inside the parse</text>
  </g>
</svg>
</figure>

Corrections and compound requests get resolved inside the parse, so nothing downstream needs special
cases. Routing works the same way: more keywords didn't fix misroutes, more context did. The router
sees the last eight turns from both sides, plus preferences saved across sessions.

### Never guess a missing value

If you didn't give a value, the parser returns `null`. "Book me a flight to Denver" should get a
question about the date, not a search for tomorrow.

<figure class="diagram">
<svg viewBox="0 0 700 182" role="img" aria-labelledby="guess-t">
  <title id="guess-t">Guessing a missing field versus returning null</title>
  <g font-family="Inter, system-ui, sans-serif" fill="currentColor">
    <text x="170" y="14" font-size="9.5" font-weight="700" text-anchor="middle" letter-spacing="0.06em" fill="var(--d-warn)">GUESSING</text>
    <text x="530" y="14" font-size="9.5" font-weight="700" text-anchor="middle" letter-spacing="0.06em" fill="var(--d-good)">REFUSING TO GUESS</text>

    <rect x="40" y="26" width="260" height="34" rx="7" fill="var(--d-fill)" stroke="var(--d-warn)"/>
    <text x="170" y="47" font-size="10.5" text-anchor="middle" font-family="JetBrains Mono, monospace">depart_date: "tomorrow"</text>
    <rect x="400" y="26" width="260" height="34" rx="7" fill="var(--d-fill)" stroke="var(--d-good)"/>
    <text x="530" y="47" font-size="10.5" text-anchor="middle" font-family="JetBrains Mono, monospace">depart_date: null</text>

    <line x1="170" y1="60" x2="170" y2="76" stroke="var(--d-line)"/><polygon points="170,82 166,72 174,72" fill="var(--d-line)"/>
    <line x1="530" y1="60" x2="530" y2="76" stroke="var(--d-line)"/><polygon points="530,82 526,72 534,72" fill="var(--d-line)"/>

    <text x="170" y="100" font-size="10.5" text-anchor="middle">searches a date the user never gave</text>
    <text x="530" y="100" font-size="10.5" text-anchor="middle">asks for the missing date</text>

    <line x1="170" y1="110" x2="170" y2="126" stroke="var(--d-line)"/><polygon points="170,132 166,122 174,122" fill="var(--d-line)"/>
    <line x1="530" y1="110" x2="530" y2="126" stroke="var(--d-line)"/><polygon points="530,132 526,122 534,122" fill="var(--d-line)"/>

    <rect x="40" y="140" width="260" height="32" rx="7" fill="var(--d-fill)" stroke="var(--d-warn)"/>
    <text x="170" y="160" font-size="10.5" text-anchor="middle" fill="var(--d-warn)">plausible, and wrong</text>
    <rect x="400" y="140" width="260" height="32" rx="7" fill="var(--d-fill)" stroke="var(--d-good)"/>
    <text x="530" y="160" font-size="10.5" text-anchor="middle" fill="var(--d-good)">correct search</text>
  </g>
</svg>
</figure>

Asking costs one extra turn. A guessed date looks completely valid, which makes it worse than an
obvious error. The same rule holds outside parsing: if a calendar lookup fails, the agent says it
failed instead of reporting an empty day.

### Picking the voice

I needed TTS that sounds natural and is fast enough to stream. I started with **Piper**, which runs
on-device and is tiny. Tuning its prosody didn't help much, so the limit was the model itself. Then
I tried **Kokoro** on the GPU:

<figure class="diagram">
<svg viewBox="0 0 700 110" role="img" aria-labelledby="tts-t">
<title id="tts-t">Warm synthesis latency, Kokoro on GPU vs Piper on-device</title>
<g font-family="Inter, system-ui, sans-serif" fill="currentColor">
<line x1="190.0" y1="8" x2="190.0" y2="84" stroke="var(--d-line)" opacity="0.35"/>
<text x="190.0" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">0</text>
<line x1="271.8" y1="8" x2="271.8" y2="84" stroke="var(--d-line)" opacity="0.35"/>
<text x="271.8181818181818" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">100</text>
<line x1="353.6" y1="8" x2="353.6" y2="84" stroke="var(--d-line)" opacity="0.35"/>
<text x="353.6363636363636" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">200</text>
<line x1="435.5" y1="8" x2="435.5" y2="84" stroke="var(--d-line)" opacity="0.35"/>
<text x="435.4545454545455" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">300</text>
<line x1="517.3" y1="8" x2="517.3" y2="84" stroke="var(--d-line)" opacity="0.35"/>
<text x="517.2727272727273" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">400</text>
<line x1="599.1" y1="8" x2="599.1" y2="84" stroke="var(--d-line)" opacity="0.35"/>
<text x="599.090909090909" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">500</text>
<text x="650" y="100" font-size="9.5" text-anchor="start" fill="var(--d-muted)">ms</text>
<text x="178" y="26" font-size="11.5" text-anchor="end">Kokoro (GPU)</text>
<rect x="258.7" y="14" width="36.0" height="16" rx="3" fill="var(--d-accent)" opacity="1"/>
<text x="302.72727272727275" y="26" font-size="11" text-anchor="start" font-weight="600">84–128 ms</text>
<text x="178" y="62" font-size="11.5" text-anchor="end">Piper (on-device)</text>
<rect x="303.7" y="50" width="300.3" height="16" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="612.0" y="62" font-size="11" text-anchor="start">139–506 ms</text>
</g>
</svg>
<figcaption>Warm latency per call. Kokoro ran on the GPU with vLLM capped at 60% utilisation. Its first call takes about 1,370 ms, but after that it's faster than Piper's best case.</figcaption>
</figure>

On the GPU Kokoro was fast enough for real-time streaming. The lesson for me was that a benchmark is
only true for one setup. When resources move around, it's worth retesting things you ruled out
before.

### DOM or vision

For the browser, I use the **DOM when the action is already known** and **vision when it needs a
decision**. Opening Google, searching YouTube or clicking a known button doesn't need a vision call.
Picking the right product from a results page, or the right size, does.

<figure class="diagram">
<svg viewBox="0 0 700 162" role="img" aria-labelledby="dom-t">
  <title id="dom-t">Deterministic actions routed to the DOM, decisions routed to vision</title>
  <g font-family="Inter, system-ui, sans-serif" fill="currentColor">
    <text x="170" y="14" font-size="9.5" font-weight="700" text-anchor="middle" letter-spacing="0.06em" fill="var(--d-muted)">DETERMINISTIC</text>
    <text x="530" y="14" font-size="9.5" font-weight="700" text-anchor="middle" letter-spacing="0.06em" fill="var(--d-muted)">NEEDS A DECISION</text>

    <g font-size="10.5" text-anchor="middle">
      <text x="170" y="38">Open Google</text>
      <text x="170" y="56">Search YouTube</text>
      <text x="170" y="74">Click a known element</text>
      <text x="530" y="38">Find the right product</text>
      <text x="530" y="56">Choose the correct size</text>
      <text x="530" y="74">Identify an item on screen</text>
    </g>

    <line x1="170" y1="86" x2="170" y2="100" stroke="var(--d-line)"/><polygon points="170,106 166,96 174,96" fill="var(--d-line)"/>
    <line x1="530" y1="86" x2="530" y2="100" stroke="var(--d-line)"/><polygon points="530,106 526,96 534,96" fill="var(--d-line)"/>

    <rect x="90" y="114" width="160" height="38" rx="8" fill="var(--d-fill)" stroke="var(--d-line)"/>
    <text x="170" y="132" font-size="11" font-weight="600" text-anchor="middle">DOM</text>
    <text x="170" y="145" font-size="8.5" text-anchor="middle" fill="var(--d-muted)">exact, milliseconds</text>

    <rect x="450" y="114" width="160" height="38" rx="8" fill="var(--d-accent-soft)" stroke="var(--d-accent)"/>
    <text x="530" y="132" font-size="11" font-weight="600" text-anchor="middle">Vision</text>
    <text x="530" y="145" font-size="8.5" text-anchor="middle" fill="var(--d-muted)">screenshot → inference</text>
  </g>
</svg>
</figure>

This keeps most actions fast and saves the expensive vision calls for when they're needed.

### Interruptions

While the agent talks, the mic hears both the agent and you. A plain speech detector treats the
agent's own voice as an interruption. Before I added echo cancellation, it could cut itself off
during its own greeting. A volume threshold can't fix that, because the loudest thing in the room
is often the agent. So detection runs as a chain of checks, and any of them can rule an
interruption out:

<figure class="diagram">
<svg viewBox="0 0 700 126" role="img" aria-labelledby="pipe-t">
  <title id="pipe-t">The staged interruption pipeline</title>
  <g font-family="Inter, system-ui, sans-serif" fill="currentColor">
    <g font-size="9.5" text-anchor="middle">
      <rect x="6" y="26" width="104" height="30" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/><text x="58" y="45">AEC3</text>
      <rect x="124" y="26" width="86" height="30" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/><text x="167" y="45">VAD</text>
      <rect x="224" y="26" width="118" height="30" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/><text x="283" y="45">rolling window</text>
      <rect x="356" y="26" width="106" height="30" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/><text x="409" y="45">energy floor</text>
      <rect x="476" y="26" width="118" height="30" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/><text x="535" y="45">double-talk</text>
      <rect x="608" y="26" width="86" height="30" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/><text x="651" y="45">pause</text>

      <rect x="224" y="86" width="118" height="30" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/><text x="283" y="105">transcript check</text>
      <rect x="356" y="86" width="176" height="30" rx="6" fill="var(--d-accent-soft)" stroke="var(--d-accent)"/><text x="444" y="105">classify and commit</text>
    </g>

    <g stroke="var(--d-line)">
      <line x1="110" y1="41" x2="118" y2="41"/><polygon points="124,41 114,37 114,45" fill="var(--d-line)"/>
      <line x1="210" y1="41" x2="218" y2="41"/><polygon points="224,41 214,37 214,45" fill="var(--d-line)"/>
      <line x1="342" y1="41" x2="350" y2="41"/><polygon points="356,41 346,37 346,45" fill="var(--d-line)"/>
      <line x1="462" y1="41" x2="470" y2="41"/><polygon points="476,41 466,37 466,45" fill="var(--d-line)"/>
      <line x1="594" y1="41" x2="602" y2="41"/><polygon points="608,41 598,37 598,45" fill="var(--d-line)"/>
      <path d="M651 56 L651 70 L283 70 L283 80" fill="none"/><polygon points="283,86 279,76 287,76" fill="var(--d-line)"/>
      <line x1="342" y1="101" x2="350" y2="101"/><polygon points="356,101 346,97 346,105" fill="var(--d-line)"/>
    </g>

    <text x="6" y="16" font-size="9" fill="var(--d-muted)">acoustic — any stage can rule the interruption out</text>
    <text x="224" y="78" font-size="9" fill="var(--d-muted)">needs the transcript</text>
  </g>
</svg>
</figure>

Echo cancellation matters most. I tested three cancellers on audio that contained only the agent's
voice:

<figure class="diagram">
<svg viewBox="0 0 700 118" role="img" aria-labelledby="aec-t">
<title id="aec-t">False speech frames per echo canceller</title>
<g font-family="Inter, system-ui, sans-serif" fill="currentColor">
<text x="178" y="26" font-size="11.5" text-anchor="end">NLMS (hand-built)</text>
<rect x="190" y="14" width="189.0" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="387.0" y="27" font-size="11" text-anchor="start">21 / 50</text>
<text x="178" y="60" font-size="11.5" text-anchor="end">SpeexDSP</text>
<rect x="190" y="48" width="166.5" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="364.5" y="61" font-size="11" text-anchor="start">18–19 / 50</text>
<text x="178" y="94" font-size="11.5" text-anchor="end">WebRTC AEC3</text>
<rect x="190" y="82" width="1.5" height="18" rx="3" fill="var(--d-accent)" opacity="1"/>
<text x="198.0" y="95" font-size="11" text-anchor="start" font-weight="600">0 / 50</text>
</g>
</svg>
<figcaption>50 frames of only the agent's own voice played back into the mic. A false speech frame is one the VAD still marks as speech after cancellation. Fewer is better.</figcaption>
</figure>

NLMS and SpeexDSP removed a lot of energy, but what was left still looked like speech, and that was
enough to trigger the VAD. So the right question isn't how much audio a canceller removes, it's
whether what's left still sounds like a voice.

The pause is reversible, because acoustics alone aren't enough. I compare the transcript with what
the agent was saying at that moment. If it matches, it was just echo, and playback resumes.

### Confirming actions you can't undo

Anything that spends money, sends a message or overwrites data needs a clear spoken yes. Before a
purchase, the agent reads back the item, variant, quantity, total, address and payment method.
"Mhm" or "okay" doesn't count, since those often just mean "I'm listening". Anything said while it's
still reading the summary doesn't count either. If anything is unclear, the action is cancelled.

## Getting the latency down

Voice has no loading spinner, so silence feels like lag. From the end of your speech to the first
audio is about **1.4 s at p50**. Most of that comes from overlapping work:

- Transcription starts during the endpointing wait, not after it.
- TTS streams the first chunk right away. Moving it to the GPU cut time to first audio from ~870 ms
  to ~260 ms.
- Stopping playback when you interrupt takes about 20 ms.

<figure class="diagram">
<svg viewBox="0 0 700 84" role="img" aria-labelledby="ttfa-t">
<title id="ttfa-t">Time to first audio before and after moving synthesis to the GPU</title>
<g font-family="Inter, system-ui, sans-serif" fill="currentColor">
<text x="178" y="26" font-size="11.5" text-anchor="end">synthesis on CPU</text>
<rect x="190" y="14" width="391.5" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="589.5" y="27" font-size="11" text-anchor="start">~870 ms</text>
<text x="178" y="60" font-size="11.5" text-anchor="end">synthesis on GPU</text>
<rect x="190" y="48" width="117.0" height="18" rx="3" fill="var(--d-accent)" opacity="1"/>
<text x="315.0" y="61" font-size="11" text-anchor="start" font-weight="600">~260 ms</text>
</g>
</svg>
<figcaption>Time from the reply text being ready to the first audio chunk playing.</figcaption>
</figure>

When a task is slow, the agent fills the gap so you're never left in silence:

<figure class="diagram">
<svg viewBox="0 0 700 100" role="img" aria-labelledby="tl-t">
<title id="tl-t">What the user hears while a slow task runs</title>
<g font-family="Inter, system-ui, sans-serif" fill="currentColor">
<line x1="40" y1="70" x2="670" y2="70" stroke="var(--d-line)"/>
<line x1="40.0" y1="66" x2="40.0" y2="74" stroke="var(--d-line)"/>
<text x="40.0" y="90" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">0 s</text>
<line x1="145.0" y1="66" x2="145.0" y2="74" stroke="var(--d-line)"/>
<text x="145.0" y="90" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">2 s</text>
<line x1="250.0" y1="66" x2="250.0" y2="74" stroke="var(--d-line)"/>
<text x="250.0" y="90" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">4 s</text>
<line x1="355.0" y1="66" x2="355.0" y2="74" stroke="var(--d-line)"/>
<text x="355.0" y="90" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">6 s</text>
<line x1="460.0" y1="66" x2="460.0" y2="74" stroke="var(--d-line)"/>
<text x="460.0" y="90" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">8 s</text>
<line x1="565.0" y1="66" x2="565.0" y2="74" stroke="var(--d-line)"/>
<text x="565.0" y="90" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">10 s</text>
<line x1="670.0" y1="66" x2="670.0" y2="74" stroke="var(--d-line)"/>
<text x="670.0" y="90" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">12 s</text>
<circle cx="40.0" cy="70" r="5" fill="currentColor"/>
<line x1="40.0" y1="20" x2="40.0" y2="64" stroke="var(--d-line)"/>
<text x="40.0" y="14" font-size="10.5" text-anchor="start">you stop talking</text>
<circle cx="113.5" cy="70" r="5" fill="var(--d-accent)"/>
<line x1="113.5" y1="44" x2="113.5" y2="64" stroke="var(--d-line)"/>
<text x="113.5" y="38" font-size="10.5" text-anchor="middle" font-weight="600">first audio (p50)</text>
<circle cx="223.8" cy="70" r="5" fill="currentColor"/>
<line x1="223.8" y1="20" x2="223.8" y2="64" stroke="var(--d-line)"/>
<text x="223.75" y="14" font-size="10.5" text-anchor="middle">progress update</text>
<circle cx="617.5" cy="70" r="5" fill="currentColor"/>
<line x1="617.5" y1="20" x2="617.5" y2="64" stroke="var(--d-line)"/>
<text x="617.5" y="14" font-size="10.5" text-anchor="middle">another update</text>
</g>
</svg>
<figcaption>1.4 s is the median from the end of your speech to the first audio. When a task is slow, the agent first says something short like "On it", then gives updates at 3.5 s and 11 s, so a slow API call never turns into silence.</figcaption>
</figure>

The biggest remaining cost is vision. Lower screenshot resolution and JPEG quality make it faster,
but also throw away detail the model might need. That trade-off is a good job for the automated
loop.

## Evaluation

I measure two things: whether the agent actually did the task, and whether my judge can tell.

The data is **288 logged turns**, plus live runs on real sites with the same mix of requests:

<figure class="diagram">
<svg viewBox="0 0 700 214" role="img" aria-labelledby="mix-t">
<title id="mix-t">Share of real traffic by intent</title>
<g font-family="Inter, system-ui, sans-serif" fill="currentColor">
<text x="178" y="26" font-size="11.5" text-anchor="end">Browser navigation</text>
<rect x="190" y="14" width="378.0" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="576.0" y="27" font-size="11" text-anchor="start">42%</text>
<text x="178" y="59" font-size="11.5" text-anchor="end">Spotify playlists</text>
<rect x="190" y="47" width="243.0" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="441.0" y="60" font-size="11" text-anchor="start">27%</text>
<text x="178" y="92" font-size="11.5" text-anchor="end">Gmail</text>
<rect x="190" y="80" width="63.0" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="261.0" y="93" font-size="11" text-anchor="start">7%</text>
<text x="178" y="125" font-size="11.5" text-anchor="end">Vision</text>
<rect x="190" y="113" width="63.0" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="261.0" y="126" font-size="11" text-anchor="start">7%</text>
<text x="178" y="158" font-size="11.5" text-anchor="end">Flights</text>
<rect x="190" y="146" width="54.0" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="252.0" y="159" font-size="11" text-anchor="start">6%</text>
<text x="178" y="191" font-size="11.5" text-anchor="end">Q&amp;A, smalltalk, explain</text>
<rect x="190" y="179" width="162.0" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="360.0" y="192" font-size="11" text-anchor="start">~18%</text>
</g>
</svg>
<figcaption>Share of real traffic by intent. The live task set follows the same mix, so it tests what people actually asked for.</figcaption>
</figure>

On top of that there's a browser suite of about 100 tasks in difficulty tiers. They go from clicking
one known control up to constrained shopping: a specific product in a specific size and colour,
added to the cart.

I check results in the real world, not from what the agent says. Is the item really in the cart?
Does the Gmail draft exist when I ask the API? I wrote **156 failure modes** across 10 categories:
target, extent, context, consent, side effects, timing, reporting, recovery, liveness and
fabrication.

The judge is **Opus 5**, a different and stronger model than the Haiku that does the parsing. It
scores each check separately, can abstain when there isn't enough evidence, never sees the expected
answer, and doesn't score turns that have no recorded world state.

My human labels are split 70/30 into dev and held-out sets. This is where I learned the most:

<figure class="diagram">
<svg viewBox="0 0 700 118" role="img" aria-labelledby="judge-t">
<title id="judge-t">Judge agreement with human labels</title>
<g font-family="Inter, system-ui, sans-serif" fill="currentColor">
<text x="178" y="26" font-size="11.5" text-anchor="end">dev set, before spec</text>
<rect x="190" y="14" width="261.0" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="459.0" y="27" font-size="11" text-anchor="start">58%</text>
<text x="178" y="60" font-size="11.5" text-anchor="end">dev set, with spec</text>
<rect x="190" y="48" width="405.0" height="18" rx="3" fill="var(--d-muted)" opacity="0.55"/>
<text x="603.0" y="61" font-size="11" text-anchor="start">90%</text>
<text x="178" y="94" font-size="11.5" text-anchor="end">held-out set, with spec</text>
<rect x="190" y="82" width="252.0" height="18" rx="3" fill="var(--d-accent)" opacity="1"/>
<text x="450.0" y="95" font-size="11" text-anchor="start" font-weight="600">56%  (κ = 0.33)</text>
</g>
</svg>
<figcaption>Agreement between the Opus 5 judge and my labels. The evaluation spec looked like a big win on the labels it was written against, but on the sealed set of nine scenarios it reached only 56%. Only the held-out number drives the loop.</figcaption>
</figure>

The spec mostly taught the judge my dev labels. That's why only the held-out score feeds the loop.

## The self-improving loop

Normally I'd read traces, figure out what broke, patch it and check whether it got better. The loop
does that on its own:

<figure class="diagram">
<svg viewBox="0 0 700 122" role="img" aria-labelledby="loop-t">
  <title id="loop-t">The improvement loop, from a scored run back around to the next round</title>
  <g font-family="Inter, system-ui, sans-serif" fill="currentColor">

    <g font-size="10.5" text-anchor="middle">
      <rect x="0" y="18" width="128" height="46" rx="8" fill="var(--d-fill)" stroke="var(--d-line)"/>
      <text x="64" y="38" font-weight="600">agent run</text>
      <text x="64" y="52" font-size="8.5" fill="var(--d-muted)">+ world state</text>

      <rect x="142" y="18" width="128" height="46" rx="8" fill="var(--d-accent-soft)" stroke="var(--d-accent)"/>
      <text x="206" y="38" font-weight="600">judge</text>
      <text x="206" y="52" font-size="8.5" fill="var(--d-muted)">Opus 5 + rewards</text>

      <rect x="284" y="18" width="128" height="46" rx="8" fill="var(--d-fill)" stroke="var(--d-line)"/>
      <text x="348" y="38" font-weight="600">orchestrator</text>
      <text x="348" y="52" font-size="8.5" fill="var(--d-muted)">picks the evidence</text>

      <rect x="426" y="18" width="128" height="46" rx="8" fill="var(--d-accent-soft)" stroke="var(--d-accent)"/>
      <text x="490" y="38" font-weight="600">researcher</text>
      <text x="490" y="52" font-size="8.5" fill="var(--d-muted)">diagnose → patch</text>

      <rect x="568" y="18" width="132" height="46" rx="8" fill="var(--d-good-soft)" stroke="var(--d-good)"/>
      <text x="634" y="38" font-weight="600">re-run same task</text>
      <text x="634" y="52" font-size="8.5" fill="var(--d-muted)">the score decides</text>
    </g>

    <g stroke="var(--d-line)">
      <line x1="128" y1="41" x2="136" y2="41"/><polygon points="142,41 132,37 132,45" fill="var(--d-line)"/>
      <line x1="270" y1="41" x2="278" y2="41"/><polygon points="284,41 274,37 274,45" fill="var(--d-line)"/>
      <line x1="412" y1="41" x2="420" y2="41"/><polygon points="426,41 416,37 416,45" fill="var(--d-line)"/>
      <line x1="554" y1="41" x2="562" y2="41"/><polygon points="568,41 558,37 558,45" fill="var(--d-line)"/>
    </g>

    <path d="M634 64 L634 96 L64 96 L64 70" fill="none" stroke="var(--d-muted)" stroke-dasharray="3 3"/>
    <polygon points="64,64 60,74 68,74" fill="var(--d-muted)"/>
    <text x="349" y="92" font-size="9" text-anchor="middle" fill="var(--d-muted)">keep · revert · refused · discard — then the next round</text>
  </g>
</svg>
</figure>

The roles stay separate. **Haiku 4.5 + Qwen2.5-VL** are the agent being improved, **Opus 5** judges,
the **orchestrator** decides what evidence the researcher sees, and the **researcher** diagnoses
failures and writes patches.

**Diagnose first.** When I asked the researcher straight for a fix, it gave me several near-identical
patches, each predicting a perfect score. When I made it diagnose first, it found that three
different task failures came from one `(0,0)` click slipping past a fail-safe. Now every patch needs a
written diagnosis and an observation that could prove it wrong.

Each round ends in one of four ways:

<figure class="diagram">
<svg viewBox="0 0 700 166" role="img" aria-labelledby="out-t">
  <title id="out-t">The four round outcomes</title>
  <g font-family="Inter, system-ui, sans-serif" fill="currentColor">
    <g font-size="10.5">
      <rect x="0" y="6" width="700" height="34" rx="7" fill="var(--d-good-soft)" stroke="var(--d-good)"/>
      <text x="18" y="28" font-weight="700" fill="var(--d-good)" font-family="JetBrains Mono, monospace">KEEP</text>
      <text x="120" y="28">the re-run scored higher — the patch stays</text>

      <rect x="0" y="46" width="700" height="34" rx="7" fill="var(--d-fill)" stroke="var(--d-line)"/>
      <text x="18" y="68" font-weight="700" fill="var(--d-muted)" font-family="JetBrains Mono, monospace">REVERT</text>
      <text x="120" y="68">no improvement — the patch is rolled back</text>

      <rect x="0" y="86" width="700" height="34" rx="7" fill="var(--d-fill)" stroke="var(--d-line)"/>
      <text x="18" y="108" font-weight="700" fill="var(--d-muted)" font-family="JetBrains Mono, monospace">REFUSED</text>
      <text x="120" y="108">the patch could not be applied safely</text>

      <rect x="0" y="126" width="700" height="34" rx="7" fill="var(--d-fill)" stroke="var(--d-warn)"/>
      <text x="18" y="148" font-weight="700" fill="var(--d-warn)" font-family="JetBrains Mono, monospace">DISCARD</text>
      <text x="120" y="148">the run was unobservable — run it again, never score it zero</text>
    </g>
  </g>
</svg>
</figure>

The loop can change prompts, policies and training settings. It can't touch the labels, the scorer
or the held-out split.

### Cheap rewards

An LLM judge is too slow and expensive to use as a reward at every RL step. For interruption
recovery I read the reward from what you do next:

<figure class="diagram">
<svg viewBox="0 0 700 194" role="img" aria-labelledby="rew-t">
  <title id="rew-t">Deterministic reward signals read from the following turns</title>
  <g font-family="Inter, system-ui, sans-serif" fill="currentColor">
    <text x="0" y="12" font-size="9.5" font-weight="700" letter-spacing="0.06em" fill="var(--d-muted)">AFTER A RECOVERY, THE USER…</text>
    <g font-size="10.5">
      <rect x="0" y="24" width="700" height="28" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/>
      <text x="16" y="42">repeats the request</text><text x="300" y="42" fill="var(--d-warn)">the recovery lost it</text>

      <rect x="0" y="58" width="700" height="28" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/>
      <text x="16" y="76">interrupts again</text><text x="300" y="76" fill="var(--d-warn)">it did not take</text>

      <rect x="0" y="92" width="700" height="28" rx="6" fill="var(--d-fill)" stroke="var(--d-line)"/>
      <text x="16" y="110">says stop, or no</text><text x="300" y="110" fill="var(--d-warn)">it went somewhere wrong</text>

      <rect x="0" y="126" width="700" height="28" rx="6" fill="var(--d-good-soft)" stroke="var(--d-good)"/>
      <text x="16" y="144">completes the task</text><text x="300" y="144" fill="var(--d-good)">it worked</text>

      <rect x="0" y="160" width="700" height="28" rx="6" fill="var(--d-good-soft)" stroke="var(--d-good)"/>
      <text x="16" y="178">moves on</text><text x="300" y="178" fill="var(--d-good)">nothing to fix</text>
    </g>
  </g>
</svg>
</figure>

Three of those five signals punish being interrupted, which is easy to game: an agent that never
lets you interrupt scores perfectly on all three. So task completion is a **required** term, not a
bonus. A policy that dodges interruptions and finishes nothing still scores badly.

### What I've trained so far

A common vision failure is the **dead click**: the click changes nothing, and the model clicks the
same spot again. These give natural preference pairs: same screen, the useless click versus a better
one. From **232 episodes** I got **133 pairs** on real screens and sites.

I trained a **7B** model instead of the 32B one I serve. DPO needs the policy and a reference model
in memory at once, and that doesn't fit next to the 32B model on one 80 GB GPU. The smaller model is
also much cheaper to iterate on.

<figure class="diagram">
<svg viewBox="0 0 700 110" role="img" aria-labelledby="dpo-t">
<title id="dpo-t">Held-out preference accuracy before and after DPO</title>
<g font-family="Inter, system-ui, sans-serif" fill="currentColor">
<line x1="190.0" y1="8" x2="190.0" y2="84" stroke="var(--d-line)" opacity="0.3"/>
<text x="190.0" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">0.00</text>
<line x1="302.5" y1="8" x2="302.5" y2="84" stroke="var(--d-line)" opacity="0.3"/>
<text x="302.5" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">0.25</text>
<line x1="415.0" y1="8" x2="415.0" y2="84" stroke="var(--d-line)" opacity="0.9" stroke-dasharray="3 3"/>
<text x="415.0" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">0.50</text>
<line x1="527.5" y1="8" x2="527.5" y2="84" stroke="var(--d-line)" opacity="0.3"/>
<text x="527.5" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">0.75</text>
<line x1="640.0" y1="8" x2="640.0" y2="84" stroke="var(--d-line)" opacity="0.3"/>
<text x="640.0" y="100" font-size="9.5" text-anchor="middle" fill="var(--d-muted)">1.00</text>
<text x="419.0" y="16" font-size="9" text-anchor="start" fill="var(--d-muted)">chance</text>
<text x="178" y="34" font-size="11.5" text-anchor="end">7B before DPO</text>
<line x1="354.5" y1="30" x2="516.5" y2="30" stroke="var(--d-muted)" opacity="0.55" stroke-width="2"/>
<line x1="354.5" y1="25" x2="354.5" y2="35" stroke="var(--d-muted)" opacity="0.55" stroke-width="2"/>
<line x1="516.5" y1="25" x2="516.5" y2="35" stroke="var(--d-muted)" opacity="0.55" stroke-width="2"/>
<circle cx="435.5" cy="30" r="5" fill="var(--d-muted)" opacity="0.55"/>
<text x="524.475" y="34" font-size="11" text-anchor="start">0.55</text>
<text x="178" y="68" font-size="11.5" text-anchor="end">7B after DPO</text>
<line x1="456.7" y1="64" x2="618.7" y2="64" stroke="var(--d-accent)" opacity="1" stroke-width="2"/>
<line x1="456.7" y1="59" x2="456.7" y2="69" stroke="var(--d-accent)" opacity="1" stroke-width="2"/>
<line x1="618.7" y1="59" x2="618.7" y2="69" stroke="var(--d-accent)" opacity="1" stroke-width="2"/>
<circle cx="537.7" cy="64" r="5" fill="var(--d-accent)" opacity="1"/>
<text x="626.715" y="68" font-size="11" text-anchor="start" font-weight="600">0.77</text>
</g>
</svg>
<figcaption>How often the model prefers the better action on 22 held-out dead-click pairs. Whiskers show the rough ±0.18 interval you get from only 22 examples. Reward margin went from −0.0006 to +0.0257.</figcaption>
</figure>

## What's next

- **Run the loop across the whole validation set.** Each prompt gets its own loop and budget, so one
  hard task can't eat everyone else's rounds. Every round logs the diagnosis, confidence, patch
  status and re-run result.
- **Close the training loop.** I still start DPO on the vision model by hand. I want the loop to
  propose the training change, run it, and keep or revert it based on the held-out score, then serve
  the tuned adapter so the gain is measured on the live agent.
- **Learn interruption recovery.** What happens after an interruption (resume, recap, restart, drop
  or amend) is still a hardcoded table. It's a good RL target because it runs once per turn, not per
  audio frame, and the next turns already give the reward. The blocker is collecting enough
  episodes.

## Limitations

- The DPO result is small. With 22 held-out examples, each one moves the score by about 4.5 points
  and the interval is roughly ±0.18. Read 0.77 as "clearly moved", not "77% accurate".
- The acoustic tests use synthetic audio. They check the detection logic, not how it behaves with
  real mics, rooms and background noise. The sweep also picks `min_raw_rms=0.003` as best on a test
  set that was built around 0.003, which is circular.
- Self-correction only works inside one utterance. A correction in a later turn creates a duplicate
  task instead of fixing the first one. Vision only captures the main display, so a browser on an
  external monitor gets operated on the wrong screen.
