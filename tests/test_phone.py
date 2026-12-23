"""End-to-end: a full call through Phone with fake audio, STT and TTS."""

import threading
import time
import types

import numpy as np

from cellmate.app import Phone
from cellmate.config import Config
from cellmate.hardware import Event, Inputs
from cellmate.llm import EchoLLM
from cellmate.memory import Memory


class FakeAudio:
    def __init__(self, utterances):
        self.utterances = list(utterances)
        self.played: list[float] = []
        self._abort = threading.Event()
        self.listening = threading.Event()

    def abort(self):
        self._abort.set()

    def clear_abort(self):
        self._abort.clear()

    @property
    def aborted(self):
        return self._abort.is_set()

    def listen(self):
        while not self.utterances:
            self.listening.set()
            if self._abort.wait(0.02):
                return None
        return self.utterances.pop(0)

    def play(self, audio, sr, timer=None):
        if timer:
            timer.mark("audio_start")
        self.played.append(len(audio) / sr)

    def enqueue(self, audio, sr):
        self.played.append(len(audio) / sr)
        return types.SimpleNamespace(started_at=time.monotonic())

    def drain(self):
        pass

    def tone(self, kind):
        self.played.append(kind)


class FakeSTT:
    def __init__(self, texts):
        self.texts = list(texts)

    def transcribe(self, audio, sr):
        return self.texts.pop(0)


class RecordingTTS:
    sample_rate = 16000

    def __init__(self):
        self.spoken = []

    def synthesize(self, text):
        self.spoken.append(text)
        return np.zeros(160, np.float32)


def test_goodbye_for_now_plays_farewell_then_hangs_up(tmp_path):
    audio = FakeAudio([np.ones(16000, np.int16)])
    tts = RecordingTTS()
    memory = Memory(tmp_path / "var")
    phone = Phone(Config(), Inputs(), audio, FakeSTT(["Goodbye for now."]), EchoLLM(), tts, memory)
    phone.pick_up()
    call = phone._call
    if call is not None:
        call.join(3)
    try:
        assert phone._call is None
        assert tts.spoken[-1] == (
            "Thanks for calling I am really glad you called, hope to talk again soon, take care!"
        )
        assert not audio.listening.is_set()
        assert memory.state.calls == 1
    finally:
        phone.close()


def test_voice_erase_requires_code_and_clears_previous_calls(tmp_path):
    speech = np.ones(16000, np.int16)
    audio = FakeAudio([speech] * 5)
    stt = FakeSTT(["Erase all memory.", "Wrong code.", "Hello there.", "erase all memory", "Taco!"])
    tts = RecordingTTS()
    memory = Memory(tmp_path / "var")
    memory.record_call()
    memory.add_session_summary("Previous conversation.")
    unrelated = memory.dir / "service.log"
    unrelated.write_text("service log")
    original_generation = memory.generation
    phone = Phone(Config(), Inputs(), audio, stt, EchoLLM("Still here."), tts, memory)
    phone.pick_up()
    call = phone._call
    if call is not None:
        call.join(3)
    try:
        assert phone._call is None
        assert "Memory erase canceled." in tts.spoken
        assert "Still here." in tts.spoken
        assert tts.spoken.count("Say the code word to confirm erasing all memory.") == 2
        assert tts.spoken[-1] == "Everything has been erased."
        assert memory.generation == original_generation + 1
        assert Memory(memory.dir).is_first_call
        assert memory.state.sessions == []
        assert unrelated.read_text() == "service log"
    finally:
        phone.close()


def test_full_call_lifecycle(tmp_path):
    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    speech = np.ones(16000, np.int16)
    audio = FakeAudio([speech, np.zeros(0, np.int16), speech])
    stt = FakeSTT(["I had a hard day at work", "I want to die"])
    tts = RecordingTTS()
    llm = EchoLLM("That sounds heavy. I'm here with you.")
    mem = Memory(tmp_path / "var")
    inputs = Inputs()
    phone = Phone(cfg, inputs, audio, stt, llm, tts, mem)
    phone._summary_idle_s = 0

    t = threading.Thread(target=phone.run, daemon=True)
    t.start()
    inputs.emit(Event.HOOK_OFF)
    assert audio.listening.wait(3), "call never reached listening"
    time.sleep(0.1)
    inputs.emit(Event.HOOK_ON)
    time.sleep(0.2)

    assert audio.played[0] == "ringback"
    assert "artificial intelligence" in tts.spoken[0]  # first-call disclosure
    assert any("still here" in s for s in tts.spoken)  # no-speech prompt
    assert any("nine. eight. eight" in s for s in tts.spoken)  # crisis script
    assert not phone.in_call

    # summary is written on a background thread
    for _ in range(50):
        if mem.state.calls:
            break
        time.sleep(0.02)
    assert mem.state.calls == 1

    inputs.emit(Event.WIPE)
    inputs.emit(Event.QUIT)
    t.join(2)
    assert mem.state.calls == 0 and mem.state.sessions == []
    assert "wiped" in audio.played


def test_wipe_fences_summary_already_running(tmp_path):
    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    entered, resume, ended = (threading.Event() for _ in range(3))

    class SlowSummary(EchoLLM):
        def complete(self, messages, max_tokens=None):
            entered.set()
            assert resume.wait(3)
            return "SUMMARY: Talked about the garden.\nNOTES:\n- Grows roses."

    audio = FakeAudio([])
    mem = Memory(tmp_path / "var")
    phone = Phone(cfg, Inputs(), audio, FakeSTT([]), SlowSummary(), RecordingTTS(), mem)
    phone._summary_idle_s = 0
    phone.pick_up()
    assert audio.listening.wait(3)
    conv = phone._conv
    conv.history.append({"role": "user", "content": "I grow roses."})
    end = conv.end

    def signal_end():
        try:
            end()
        finally:
            ended.set()

    conv.end = signal_end
    phone.hang_up()
    try:
        assert entered.wait(3)
        phone.wipe()
    finally:
        resume.set()
    assert ended.wait(3)
    reopened = Memory(tmp_path / "var")
    assert reopened.state.calls == 0
    assert reopened.state.sessions == []
    assert reopened.state.profile == []


def test_redial_waits_for_old_capture_owner_and_drops_old_transcript(tmp_path):
    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    entered, resume = threading.Event(), threading.Event()

    class SlowSTT:
        def transcribe(self, audio, sr):
            entered.set()
            assert resume.wait(3)
            return "This belongs to the previous call."

    audio = FakeAudio([np.ones(16000, np.int16)])
    llm = EchoLLM()
    phone = Phone(cfg, Inputs(), audio, SlowSTT(), llm, RecordingTTS(), Memory(tmp_path, "off"))
    phone.pick_up()
    assert entered.wait(3)
    try:
        phone.hang_up()
        phone.pick_up()
        assert audio.aborted
        assert audio.played.count("ringback") == 1
    finally:
        resume.set()
    assert audio.listening.wait(3)
    phone.hang_up()
    assert audio.played.count("ringback") == 2
    assert llm.calls == []


def test_previous_summary_waits_for_redial_to_end(tmp_path, monkeypatch):
    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    waiting, summarizing = threading.Event(), threading.Event()

    class SummaryLLM(EchoLLM):
        def complete(self, messages, max_tokens=None):
            summarizing.set()
            return "SUMMARY: Talked about the garden."

    audio = FakeAudio([])
    mem = Memory(tmp_path / "var")
    llm = SummaryLLM()
    phone = Phone(cfg, Inputs(), audio, FakeSTT([]), llm, RecordingTTS(), mem)
    phone._summary_idle_s = 0.2
    phone.pick_up()
    original_wait_for = phone._idle.wait_for

    def wait_for_idle(predicate):
        if not predicate():
            waiting.set()
        return original_wait_for(predicate)

    monkeypatch.setattr(phone._idle, "wait_for", wait_for_idle)
    from cellmate.conversation import Conversation

    previous = Conversation(cfg, llm, mem, phone.system_prompt)
    previous.history.append({"role": "user", "content": "I grow roses."})
    finished_call = threading.Thread(target=lambda: None)
    finished_call.start()
    worker = threading.Thread(target=phone._end_and_prewarm, args=(previous, finished_call), daemon=True)
    worker.start()
    try:
        assert waiting.wait(3)
        assert not summarizing.is_set()
    finally:
        idle_since = time.monotonic()
        phone.hang_up(save=False)
    worker.join(3)
    assert summarizing.is_set()
    assert time.monotonic() - idle_since >= phone._summary_idle_s
    assert not worker.is_alive()
    assert mem.state.sessions[0]["summary"] == "Talked about the garden."


def test_prompt_is_prewarmed_on_pickup_and_after_summary(tmp_path):
    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    audio = FakeAudio([])
    order = []

    class LoggingLLM(EchoLLM):
        def complete(self, messages, max_tokens=None):
            order.append("summary")
            return super().complete(messages, max_tokens)

        def prewarm(self, messages):
            order.append("prewarm")
            super().prewarm(messages)

    llm = LoggingLLM("Okay.")
    mem = Memory(tmp_path / "var")
    phone = Phone(cfg, Inputs(), audio, FakeSTT([]), llm, RecordingTTS(), mem)
    phone._summary_idle_s = 0

    phone.pick_up()
    assert audio.listening.wait(3)
    for _ in range(50):
        if llm.prewarms:
            break
        time.sleep(0.02)
    assert len(llm.prewarms) == 1 and "You opened this call by saying" in llm.prewarms[0][0]["content"]

    # someone speaks, so a summary is made at hang-up; then the next call's prefix is warmed
    phone._conv.history += [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    phone.hang_up()
    for _ in range(100):
        if len(llm.prewarms) == 2:
            break
        time.sleep(0.02)
    assert len(llm.prewarms) == 2
    assert order == ["prewarm", "summary", "prewarm"]  # re-warm only after the summary evicted the cache
    assert "It is" in llm.prewarms[1][0]["content"]


def test_quick_pickups_rotate_greetings_before_summaries_run(tmp_path, monkeypatch):
    monkeypatch.setattr("cellmate.conversation.random.random", lambda: 0.5)
    cfg = Config()
    cfg.safety.disclose_every_session = False
    mem = Memory(tmp_path / "var")
    phone = Phone(cfg, Inputs(), FakeAudio([]), FakeSTT([]), EchoLLM(), RecordingTTS(), mem)
    phone._summary_idle_s = 60
    try:
        heard = []
        for _ in range(4):
            phone.pick_up()
            heard.append(phone._conv.opening)
            phone.hang_up()
        assert heard[0].startswith("Well, hello there, I'm Sam,")
        assert heard[1:] == [
            "Here's looking at you, kid. What's on your mind?",
            "Well, nobody's perfect. What can I do for you?",
            "Go ahead, make my day. Tell me something interesting.",
        ]
    finally:
        phone.close()
    assert Memory(tmp_path / "var").state.calls == 4


def test_close_saves_a_summary_still_waiting_for_idle(tmp_path):
    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    audio = FakeAudio([])
    mem = Memory(tmp_path / "var")
    llm = EchoLLM("SUMMARY: Talked about the garden.")
    phone = Phone(cfg, Inputs(), audio, FakeSTT([]), llm, RecordingTTS(), mem)
    phone._summary_idle_s = 60
    phone.pick_up()
    assert audio.listening.wait(3)
    phone._conv.history.append({"role": "user", "content": "I grow roses."})
    phone.hang_up()
    assert mem.state.sessions == []

    phone.close()

    assert mem.state.sessions[0]["summary"] == "Talked about the garden."


def test_reply_is_preread_after_it_is_spoken(tmp_path):
    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    order = []

    class LoggingLLM(EchoLLM):
        def stream(self, messages, max_tokens=None):
            order.append("reply")
            yield from super().stream(messages, max_tokens)

        def prewarm(self, messages):
            order.append(("prewarm", messages[-1]["role"]))
            super().prewarm(messages)

    audio = FakeAudio([np.ones(16000, np.int16)])
    llm = LoggingLLM("Mm, okay. Tell me more.")
    phone = Phone(cfg, Inputs(), audio, FakeSTT(["I had a long day"]), llm, RecordingTTS(), Memory(tmp_path / "var"))
    phone.pick_up()
    for _ in range(100):
        if ("prewarm", "assistant") in order:
            break
        time.sleep(0.02)
    phone.hang_up()
    assert ("prewarm", "assistant") in order
    assert order.index("reply") < order.index(("prewarm", "assistant"))


def test_dropped_turn_logs_reason_and_duration_never_words(tmp_path, caplog):
    import logging

    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent

    class DroppingSTT:
        last_drop = None

        def transcribe(self, audio, sr):
            self.last_drop = "only a stock phrase Whisper invents on noise"
            self.heard = "Thanks for watching!"  # what Whisper produced; must never be logged
            return ""

    audio = FakeAudio([np.ones(31680, np.int16)])  # 1.98 s
    phone = Phone(cfg, Inputs(), audio, DroppingSTT(), EchoLLM("Okay."), RecordingTTS(), Memory(tmp_path / "var"))
    with caplog.at_level(logging.INFO):
        phone.pick_up()
        for _ in range(100):
            if any("turn dropped" in r.getMessage() for r in caplog.records):
                break
            time.sleep(0.02)
        phone.hang_up()
    lines = [r.getMessage() for r in caplog.records if "turn dropped" in r.getMessage()]
    assert lines and "stock phrase" in lines[0] and "1.98 s of audio" in lines[0]
    assert all("watching" not in r.getMessage().lower() for r in caplog.records)


def test_voice_failure_ends_the_reply_but_not_the_call(tmp_path, caplog):
    import logging

    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent

    class FlakyTTS(RecordingTTS):
        def synthesize(self, text):
            if len(self.spoken) == 1:  # greeting fine, then the first reply's voice fails
                self.spoken.append("FAILED")
                raise RuntimeError(f"voice crashed on {text!r}")
            return super().synthesize(text)

    speech = np.ones(16000, np.int16)
    audio = FakeAudio([speech, speech])
    stt = FakeSTT(["tell me about my garden", "and the roses"])
    tts = FlakyTTS()
    phone = Phone(cfg, Inputs(), audio, stt, EchoLLM("Lovely. Roses need sun."), tts, Memory(tmp_path / "var"))
    with caplog.at_level(logging.INFO):
        phone.pick_up()
        for _ in range(150):
            if not stt.texts and audio.listening.is_set() and len(tts.spoken) > 2:
                break
            time.sleep(0.02)
        assert phone.in_call  # the call loop is still alive and listening
        phone.hang_up()
    assert stt.texts == []  # the second turn was heard and handled
    assert tts.spoken[1] == "FAILED" and len(tts.spoken) > 2  # and answered aloud
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == ["speech synthesis failed (RuntimeError); ending this reply"]
    assert all("garden" not in r.getMessage() and "Roses" not in r.getMessage() for r in caplog.records)


def test_prompt_is_prewarmed_at_startup_before_ready(tmp_path, caplog):
    import logging

    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    order = []

    class LoggingLLM(EchoLLM):
        def prewarm(self, messages):
            order.append(("prewarm", messages[0]["role"], len(messages)))
            super().prewarm(messages)

    inputs = Inputs()
    phone = Phone(cfg, inputs, FakeAudio([]), FakeSTT([]), LoggingLLM("Okay."), RecordingTTS(), Memory(tmp_path / "var"))
    with caplog.at_level(logging.INFO):
        t = threading.Thread(target=phone.run, daemon=True)
        t.start()
        for _ in range(100):
            if any(r.getMessage().startswith("prompt pre-warmed in") for r in caplog.records):
                break
            time.sleep(0.02)
        inputs.emit(Event.QUIT)
        t.join(3)
    assert order == [("prewarm", "system", 1)]  # the fixed system prompt, before any call
    msgs = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("prompt pre-warmed in") for m in msgs) and "ready (handset down)" in msgs


def test_pickup_during_boot_does_not_submit_a_second_warmup(tmp_path):
    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    started = threading.Event()
    finish = threading.Event()

    class SlowWarm(EchoLLM):
        def prewarm(self, messages):
            super().prewarm(messages)
            started.set()
            assert finish.wait(3)

    inputs, audio, llm = Inputs(), FakeAudio([]), SlowWarm()
    phone = Phone(cfg, inputs, audio, FakeSTT([]), llm, RecordingTTS(), Memory(tmp_path, "off"))
    server = threading.Thread(target=phone.run, daemon=True)
    server.start()
    try:
        assert started.wait(3)
        inputs.emit(Event.HOOK_OFF)
        assert audio.listening.wait(3)
        assert len(llm.prewarms) == 1
    finally:
        inputs.emit(Event.QUIT)
        finish.set()
        server.join(3)
