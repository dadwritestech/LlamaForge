"""Text-to-speech, speech-to-text and the phone's talk loop.

TTS is llama.cpp's llama-tts behind an OpenAI-style /v1/audio/speech (tts.py);
STT is llama.cpp's own audio input behind /v1/audio/transcriptions (stt.py).

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import base64, config, gguf, stt, threading, time, tts

import routes as R


def _openai_err(status, message, kind):
    return status, {"error": {"message": message, "type": kind}}


def _speak(body):
    """-> (status, audio bytes, content type); raises ValueError / TtsError."""
    r = tts.parse_request(body)
    audio = R.TTS.speak(R.cfg(), r)
    return 200, audio, ("audio/pcm" if r["format"] == "pcm" else "audio/wav")


def post_audio_speech(req):
    """POST /v1/audio/speech for clients (Open WebUI, scripts, agents)."""
    if not R._shim_auth_ok(req.headers):
        return _openai_err(401, "invalid key", "authentication_error")
    try:
        return _speak(req.body)
    except ValueError as e:
        return _openai_err(400, str(e), "invalid_request_error")
    except tts.TtsError as e:
        kind = "invalid_request_error" if e.status == 400 else "server_error"
        return _openai_err(e.status, str(e), kind)


def post_tts_speak(req):
    """The panel's own Speak button: same engine, panel-style errors."""
    try:
        return _speak(req.body)
    except ValueError as e:
        raise R.ApiError(400, str(e))
    except tts.TtsError as e:
        raise R.ApiError(e.status, str(e))


def _stt_models():
    """Registry models whose mmproj has an audio encoder."""
    return stt.audio_models(config.read_sections(),
                            kinds=lambda p: gguf.projector_modalities(config._abs(p)))


def _transcribe(audio, fmt, model=None, language=None, prompt="", temperature=0.0):
    """-> (model, text); raises stt.SttError."""
    m = stt.pick_model(R._stt_models(), model)
    status, reply = R._router_openai(stt.chat_body(m, audio, fmt, language, prompt, temperature))
    if status != 200:
        err = reply.get("error") if isinstance(reply, dict) else None
        msg = err.get("message") if isinstance(err, dict) else err
        raise stt.SttError(f"{m} could not transcribe it: {msg or f'router answered {status}'}", 502)
    return m, stt.transcript(reply)


def post_audio_transcriptions(req):
    """POST /v1/audio/transcriptions for the OpenAI SDK, Open WebUI and scripts."""
    if not R._shim_auth_ok(req.headers):
        return _openai_err(401, "invalid key", "authentication_error")
    try:
        if "_multipart" not in req.body:     # server.py lets only an SDK's multipart through
            raise stt.SttError("send the audio as multipart/form-data with a 'file' field")
        r = stt.parse_request(req.body.get("_ctype"), req.body["_multipart"])
        _, text = _transcribe(r["audio"], r["format"], r["model"], r["language"],
                              r["prompt"], r["temperature"])
        body, ctype = stt.respond(text, r["response_format"])
        return 200, body, ctype
    except stt.SttError as e:
        return _openai_err(e.status, str(e), "server_error" if e.status >= 500 else "invalid_request_error")


def _mic_audio(body):
    """-> (audio bytes, format) from the panel's base64 recording; raises SttError."""
    try:
        audio = base64.b64decode(str(body.get("audio") or ""), validate=True)
    except ValueError:
        raise stt.SttError("audio must be base64")
    fmt = stt.sniff_format(audio)
    if not fmt:
        raise stt.SttError("send WAV, MP3 or FLAC audio; llama.cpp decodes only those")
    if len(audio) > stt.MAX_BYTES:
        raise stt.SttError("the recording is too long", 413)
    return audio, fmt


def post_stt_transcribe(req):
    """The panel's mic: {audio: base64 WAV/MP3/FLAC, language?, model?} -> {text, model}."""
    try:
        audio, fmt = _mic_audio(req.body)
        m, text = _transcribe(audio, fmt, req.body.get("model"), req.body.get("language"))
    except stt.SttError as e:
        raise R.ApiError(e.status, str(e))
    return 200, {"text": text, "model": m}


def post_stt_talk(req):
    """Talk mode: {audio, history?, model?} -> {heard, reply, model, hear_s, think_s}.
    The model that heard it answers too, so the router never swaps between the two."""
    try:
        audio, fmt = _mic_audio(req.body)
        t0 = time.monotonic()
        m, heard = _transcribe(audio, fmt, req.body.get("model"))
        t1 = time.monotonic()
        reply = ""
        if heard:
            status, out = R._router_openai(stt.talk_body(m, req.body.get("history"), heard))
            if status != 200:
                err = out.get("error") if isinstance(out, dict) else None
                msg = err.get("message") if isinstance(err, dict) else err
                raise stt.SttError(f"{m} could not answer: {msg or f'router answered {status}'}", 502)
            reply = stt.spoken(out)
    except stt.SttError as e:
        raise R.ApiError(e.status, str(e))
    return 200, {"heard": heard, "reply": reply, "model": m,
                 "hear_s": round(t1 - t0, 2), "think_s": round(time.monotonic() - t1, 2)}


def phone_talk(body):
    """The phone remote's Talk (phone.py, body already sanitized) -> (status, dict).
    Same as the panel's, and the answer is spoken here too when Speak is set up:
    the phone gets base64 WAV in `speech`, or `speech_error` and the text."""
    try:
        _, out = R.post_stt_talk(R.Req(body=body))
    except R.ApiError as e:
        return e.status, {"error": e.message}
    if not out.get("reply") or not tts.status(R.cfg()).get("ready"):
        return 200, out
    t0 = time.monotonic()
    try:
        audio = R.TTS.speak(R.cfg(), tts.parse_request({"input": out["reply"][:tts.MAX_CHARS]}))
    except (ValueError, tts.TtsError) as e:
        out["speech_error"] = str(e).splitlines()[0]
        return 200, out
    out["speech"] = base64.b64encode(audio).decode()
    out["speak_s"] = round(time.monotonic() - t0, 2)
    return 200, out


def get_stt_status(req):
    return 200, {"models": R._stt_models(), "offer": stt.OFFER, "download": R.DOWNLOADS.progress()}


def get_tts_status(req):
    s = tts.status(R.cfg())
    s["busy"] = R.TTS.busy
    s["download"] = R.TTS_DOWNLOADS.progress()
    c = R.cfg()   # /v1/audio/speech asks for the router key when the router is exposed
    s["needs_key"] = c.get("router_host", "127.0.0.1") != "127.0.0.1" and bool(c.get("router_api_key"))
    return 200, s


def post_tts_get(req):
    """Download a catalog speech model (default: Qwen3-TTS 1.7B, Q8_0 + mmproj)."""
    e = tts.catalog_entry(req.body.get("id") or tts.CATALOG[0]["id"])
    if not e:
        raise R.ApiError(400, "unknown speech model")
    c = R.cfg()
    started = R.TTS_DOWNLOADS.start(e["repo"], list(e["files"]),
                                  tts.entry_dir(tts.models_dir(c), e))
    if started and e.get("voice"):
        # A 640 KB clip from another repo: fetched beside the job, best effort.
        def fetch(folder=tts.voices_dir(c), voice=e["voice"]):
            try:
                tts.fetch_voice(folder, voice)
            except Exception:
                pass
        threading.Thread(target=fetch, daemon=True).start()
    return 200, {"started": started}


def post_tts_voice(req):
    import base64, binascii
    try:
        data = base64.b64decode(req.body.get("wav_b64") or "", validate=True)
    except (binascii.Error, ValueError):
        raise R.ApiError(400, "wav_b64 is not base64")
    try:
        tts.save_voice(tts.voices_dir(R.cfg()), req.body.get("name"), data)
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"voices": tts.list_voices(tts.voices_dir(R.cfg()))}


def post_tts_voice_delete(req):
    tts.delete_voice(tts.voices_dir(R.cfg()), req.body.get("name"))
    return 200, {"voices": tts.list_voices(tts.voices_dir(R.cfg()))}
