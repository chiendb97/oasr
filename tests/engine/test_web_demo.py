# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The web demo's streaming flows, in Node against a scripted realtime server.

The page has no build step, so its script runs here as it is served, with as
much of a browser around it as it touches.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest
from helpers import REPO_ROOT

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="the page's script needs Node to run")

#: Loads the page, sends ``chunks`` of audio from a file or a microphone, and
#: prints what its user saw.  The server hears one word a chunk and ends an
#: utterance behind each of ``pauses``; behind chunk ``fails`` it closes the
#: socket, first saying ``error`` if there is one; ``refuses`` is no server.
BROWSER = r"""
const test = JSON.parse(process.argv[1]);
// Long enough for whatever is under way: everything here runs on setImmediate.
const settle = async () => { for (let k = 0; k < 50; k++) await new Promise(setImmediate); };
const seen = { statuses: [], captions: [], sent: [], micLive: false };

const elements = {};
const byId = (id) => (elements[id] ||= {
  textContent: "", files: [], on: {},
  classList: { add() {}, remove() {}, toggle() {} },
  setAttribute() {},
  addEventListener(type, fn) { this.on[type] = fn; },
});
const watch = (id, changed) => {
  let text = "";
  Object.defineProperty(byId(id), "textContent", {
    get: () => text,
    set: (value) => { text = value; changed(value); },
  });
};
const canRecord = () => !byId("record-btn").disabled;
watch("status", (text) => seen.statuses.push([text, byId("committed").textContent, canRecord()]));
watch("partial", (text) => text && seen.captions.push(byId("committed").textContent + text));

class WebSocket extends EventTarget {
  static OPEN = 1;
  readyState = 0;
  heard = [];
  chunks = 0;
  constructor() {
    super();
    setImmediate(() => {
      if (test.refuses) { this.fire("error"); this.close(); }
      else { this.readyState = 1; this.fire("open"); }
    });
  }
  fire(type, data) {
    if (this["on" + type]) this["on" + type]({ data });
    this.dispatchEvent(new Event(type));
  }
  say(event) { this.fire("message", JSON.stringify(event)); }
  complete() {
    const transcript = this.heard.splice(0).join(" ");
    this.say({ type: "conversation.item.input_audio_transcription.completed", transcript });
  }
  send(data) { setImmediate(() => this.readyState === 1 && this.take(data)); }
  take(data) {
    if (typeof data !== "string") {
      const word = `w${++this.chunks}`;
      const delta = (this.heard.length ? " " : "") + word;
      this.heard.push(word);
      this.say({ type: "conversation.item.input_audio_transcription.delta", delta });
      if (test.pauses.includes(this.chunks)) this.complete();
      if (this.chunks !== test.fails) return;
      if (test.error) this.say({ type: "error", error: { message: test.error } });
      this.close();
      return;
    }
    const { type } = JSON.parse(data);
    seen.sent.push(type);
    if (type === "input_audio_buffer.commit") {
      const error = { code: "input_audio_buffer_commit_empty", message: "no audio" };
      if (this.heard.length) this.complete();
      else this.say({ type: "error", error });
    }
    if (type === "input_audio_buffer.clear") this.say({ type: "input_audio_buffer.cleared" });
  }
  close() {
    if (this.readyState === 3) return;
    this.readyState = 3;
    setImmediate(() => this.fire("close"));
  }
}

let microphone = null;
const node = () => ({ gain: {}, connect() {}, disconnect() {} });
class AudioContext {
  sampleRate = 16000;
  decodeAudioData() {
    const samples = new Float32Array(5120 * test.chunks);
    return { sampleRate: 16000, getChannelData: () => samples };
  }
  createMediaStreamSource() { return node(); }
  createGain() { return node(); }
  createScriptProcessor() { return (microphone = node()); }
  resume() {}
  close() {}
}
const getUserMedia = async () => {
  seen.micLive = true;
  return { getTracks: () => [{ stop() { seen.micLive = false; } }] };
};

const page = {
  document: {
    getElementById: byId,
    querySelector: (query) => ({ value: query.includes("mode") ? "streaming" : test.source }),
    querySelectorAll: () => [],
  },
  location: { search: "", protocol: "http:", origin: "http://page" },
  navigator: { mediaDevices: { getUserMedia } },
  fetch: async () => ({ ok: true }),
  setTimeout: setImmediate, // the audio is paced, and need not be here
  URLSearchParams, WebSocket, AudioContext,
};
page.window = page;
require("vm").runInNewContext(require("fs").readFileSync(test.script, "utf8"), page);

(async () => {
  if (test.source === "upload") {
    byId("file-input").files = [{ arrayBuffer: async () => null }];
    await byId("transcribe-btn").on.click();
  } else {
    byId("record-btn").on.click();
    await settle();
    const inputBuffer = { getChannelData: () => new Float32Array(4096) };
    for (let k = 0; k < test.chunks && microphone.onaudioprocess; k++) {
      microphone.onaudioprocess({ inputBuffer });
      await settle();
    }
    seen.hint = byId("rec-hint").textContent; // before the user taps again
    if (seen.hint.startsWith("Recording")) byId("record-btn").on.click();
    await settle();
  }
  seen.transcript = byId("committed").textContent;
  seen.canRecord = canRecord();
  console.log(JSON.stringify(seen));
})();
"""


def show(source: str, **server) -> dict:
    """What the page's user sees of five chunks from *source*, a file or the microphone."""
    test = {"source": source, "chunks": 5, "pauses": [], **server}
    test["script"] = str(REPO_ROOT / "examples" / "web" / "static" / "app.js")
    run = subprocess.run(
        [NODE, "-e", BROWSER, json.dumps(test)], capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


both = pytest.mark.parametrize("source", ["upload", "mic"])


@both
@pytest.mark.parametrize(
    "pauses", [[], [2, 4], [2, 5]], ids=["one utterance", "three", "none left to commit"]
)
def test_the_transcript_is_every_utterance_of_the_recording(source, pauses):
    """The page closed the socket at the first final.  On a server that ends an utterance
    at every pause the rest was lost, while the page still said that it was recording."""
    seen = show(source, pauses=pauses)
    assert seen["transcript"] == "w1 w2 w3 w4 w5"
    # Each caption is the transcript so far: the current utterance, and no other twice.
    assert seen["captions"] == ["w1", "w1 w2", "w1 w2 w3", "w1 w2 w3 w4", "w1 w2 w3 w4 w5"]
    assert seen["sent"][-2:] == ["input_audio_buffer.commit", "input_audio_buffer.clear"]
    done = [transcript for status, transcript, _ in seen["statuses"] if status == "Done."]
    assert done == ["w1 w2 w3 w4 w5"] and seen["statuses"][-1][0] == "Done."
    if source == "mic":
        assert seen["hint"].startswith("Recording"), "the recording ended before the user's tap"
        # No second recording until this one's last words are in: they share a transcript.
        finishing = [can_record for status, _, can_record in seen["statuses"] if "Finish" in status]
        assert finishing == [False]
        assert not seen["micLive"] and seen["canRecord"]


@both
@pytest.mark.parametrize(
    ("error", "status"),
    [(None, "The server closed the connection"), ("too long", "Server error: too long")],
)
def test_a_session_that_ends_early_says_so_and_stops_the_recording(source, error, status):
    seen = show(source, pauses=[2], fails=3, error=error)
    assert seen["transcript"] == "w1 w2"
    assert seen["statuses"][-1][0].startswith(status)
    if source == "mic":
        assert not seen["hint"].startswith("Recording"), "it records into a closed socket"
        assert not seen["micLive"] and seen["canRecord"]


@both
def test_a_server_that_is_not_there_is_named_and_nothing_is_recorded(source):
    seen = show(source, refuses=True)
    assert seen["statuses"][-1][0].startswith("WebSocket error")
    if source == "mic":
        assert not seen["hint"].startswith("Recording")
        assert not seen["micLive"] and seen["canRecord"]
