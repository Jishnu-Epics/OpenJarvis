#!/usr/bin/env python3
"""Hands-free Jarvis for a Mac, in Malayalam or English.

Say "Jarvis ..." and it answers out loud. Speech recognition, the AI model
(through Ollama) and the voice all run on this computer.

Jarvis may open apps and websites, change the volume, control Music, find
files and read battery/disk/memory status by itself. Any other command is
shown on the screen and runs only after you click Allow.

Run:   ~/.openjarvis/.venv/bin/python jarvis_hud.py
Stop:  Ctrl + C
"""
import argparse
import io
import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings
import wave
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

VOICE = "ml_IN-arjun-medium"
VOICE_DIR = Path.home() / ".openjarvis" / "voices"
RECOGNISER = {"ml": "smcproject/vegam-whisper-medium-ml-int8", "en": "base.en"}
PERSONA = {
    "ml": "You are Jarvis, a polite assistant on the user's Mac. The user speaks "
          "Malayalam. Always reply in simple, natural Malayalam script and call the "
          "user സർ.",
    "en": "You are Jarvis, a calm, quietly witty British butler on the user's Mac. "
          "Call the user sir. Reply in English.",
}
RULES = (
    " Your replies are spoken aloud: one to three short sentences, no markdown, lists "
    "or emoji. Use a tool only when the user asks you to do or check something on the "
    "Mac. Never claim you did something unless a tool did it. The user's text comes "
    "from speech recognition and may contain small mistakes. Now: {now}."
)
SAY = {
    "ml": {"open": "{0} തുറക്കുന്നു, സർ.", "no_app": "{0} എന്ന ആപ്പ് കണ്ടെത്തിയില്ല, സർ.",
           "volume": "ശബ്ദം മാറ്റി, സർ.", "done": "ചെയ്തു, സർ.",
           "failed": "ക്ഷമിക്കണം സർ, അത് ചെയ്യാൻ കഴിഞ്ഞില്ല.",
           "cancel": "ശരി സർ, അത് ചെയ്യുന്നില്ല.",
           "blank": "ക്ഷമിക്കണം സർ, എനിക്ക് മനസ്സിലായില്ല."},
    "en": {"open": "Opening {0}, sir.", "no_app": "I could not find an app called {0}, sir.",
           "volume": "Volume changed, sir.", "done": "Done, sir.",
           "failed": "I am sorry sir, that did not work.",
           "cancel": "Very well, sir. I will not run it.",
           "blank": "I am sorry sir, I did not follow that."},
}


def tool(name, description, /, **params):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(params),
                       "properties": {k: {"type": "string", "description": v}
                                      for k, v in params.items()}}}}


TOOLS = [
    tool("open_app", "Open a Mac application", name="English app name, e.g. Safari"),
    tool("open_website", "Open a website or a web search in the browser",
         url="Full https address, e.g. https://www.youtube.com"),
    tool("set_volume", "Set the Mac volume", level="0 to 100, or: up, down, mute"),
    tool("music", "Control the Music app", action="play, pause, next or previous"),
    tool("mac_status", "Read the state of this Mac", what="battery, disk or memory"),
    tool("find_files", "Find files on the Mac by name", name="Part of the file name"),
    tool("run_command", "Run a macOS zsh command, for anything the other tools cannot do. "
         "The user must approve it on the screen", command="The zsh command"),
]
MAX_BODY = 10 * 1024 * 1024
ARGS = None
PENDING = {}
MODELS = {}
LOCK = threading.Lock()


# ---- speech -------------------------------------------------------------

def recogniser(lang):
    if lang not in MODELS:
        from faster_whisper import WhisperModel
        print(f"Loading speech recognition ({lang}); the first time downloads it...")
        MODELS[lang] = WhisperModel(RECOGNISER[lang], device="cpu", compute_type="int8",
                                    cpu_threads=max(4, (os.cpu_count() or 4) // 2))
    return MODELS[lang]


def transcribe(wav, lang):
    with LOCK:
        parts, _ = recogniser(lang).transcribe(
            io.BytesIO(wav), language=lang, beam_size=ARGS.beam, vad_filter=True,
            condition_on_previous_text=False)
        return {"text": "".join(p.text for p in parts).strip()}


def speak(text):
    """Malayalam speech as WAV bytes."""
    with LOCK:
        if "voice" not in MODELS:
            try:
                from piper_tts import PiperVoice
                from piper_tts.download_voices import download_voice
            except ImportError:
                from piper import PiperVoice
                from piper.download_voices import download_voice
            VOICE_DIR.mkdir(parents=True, exist_ok=True)
            download_voice(VOICE, VOICE_DIR)
            MODELS["voice"] = PiperVoice.load(VOICE_DIR / f"{VOICE}.onnx")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            MODELS["voice"].synthesize_wav(text[:1500], out)
        return buf.getvalue()


# ---- the AI model -------------------------------------------------------

def ollama(path, payload=None, timeout=180):
    req = urllib.request.Request(
        ARGS.ollama + path, headers={"Content-Type": "application/json"},
        data=None if payload is None else json.dumps(payload).encode())
    # Never send localhost traffic through a system proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def think(messages, lang, tools=True):
    now = datetime.now().strftime("%A %d %B %Y, %H:%M")
    system = {"role": "system", "content": PERSONA[lang] + RULES.format(now=now)}
    payload = {"model": ARGS.model, "messages": [system] + messages, "think": False,
               "stream": False, "keep_alive": "30m",
               "options": {"temperature": 0.3, "num_predict": 300, "num_ctx": 8192}}
    if tools:
        payload["tools"] = TOOLS
    return ollama("/api/chat", payload)["message"]


# ---- things Jarvis can do on the Mac ------------------------------------

def run(*cmd, timeout=20):
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL, errors="replace")
        return done.returncode == 0, (done.stdout + done.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, "The command took too long and was stopped."
    except OSError as exc:
        return False, str(exc)


def use_tool(name, args, lang):
    """Returns (spoken reply, None) or (None, text for the model to explain)."""
    say = SAY[lang]
    if name == "open_app":
        app = str(args.get("name", "")).strip()
        if not re.fullmatch(r"\w[\w .+&-]{0,40}", app):
            return say["failed"], None
        return say["open" if run("open", "-a", app)[0] else "no_app"].format(app), None
    if name == "open_website":
        url = str(args.get("url", "")).strip()
        parts = urllib.parse.urlparse(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return say["failed"], None
        ok = run("open", url)[0]
        return (say["open"].format(parts.hostname) if ok else say["failed"]), None
    if name == "set_volume":
        level = str(args.get("level", "")).strip().lower().rstrip("%")
        now = "output volume of (get volume settings)"
        if level == "mute":
            script = "set volume with output muted"
        elif level in ("up", "down"):
            sign = "+" if level == "up" else "-"
            script = f"set volume output volume (({now}) {sign} 20) without output muted"
        elif level.isdigit():
            script = f"set volume output volume {min(100, int(level))} without output muted"
        else:
            return say["failed"], None
        return say["volume" if run("osascript", "-e", script)[0] else "failed"], None
    if name == "music":
        action = {"play": "play", "pause": "pause", "next": "next track",
                  "previous": "previous track"}.get(str(args.get("action", "")).lower())
        ok = action and run("osascript", "-e", f'tell application "Music" to {action}')[0]
        return say["done" if ok else "failed"], None
    if name == "mac_status":
        cmd = {"battery": ("pmset", "-g", "batt"), "disk": ("df", "-H", "/"),
               "memory": ("memory_pressure", "-Q")}.get(str(args.get("what", "")).lower())
        return (None, run(*cmd)[1]) if cmd else (say["failed"], None)
    if name == "find_files":
        text = str(args.get("name", "")).strip()
        if not text or text.startswith("-"):
            return say["failed"], None
        found = run("mdfind", "-onlyin", str(Path.home()), "-name", text)[1].splitlines()
        return None, f"{len(found)} files found. First ones:\n" + "\n".join(found[:8])
    return say["failed"], None


def explain(messages, call, output, lang):
    """Let the model put a result into words. It gets no tools here, so text
    inside a file name or command output cannot make it do anything else."""
    reply = think(messages + [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": output[:4000] or "(finished, no output)"}], lang, False)
    return {"text": (reply.get("content") or "").strip() or SAY[lang]["done"]}


def chat(body):
    lang = "en" if body.get("lang") == "en" else "ml"
    messages = [{"role": m["role"], "content": str(m["content"])[:4000]}
                for m in body.get("messages", [])[-8:]
                if m.get("role") in ("user", "assistant")]
    if not messages:
        raise ValueError("No message")
    reply = think(messages, lang)
    calls = reply.get("tool_calls") or []
    if not calls:
        return {"text": (reply.get("content") or "").strip() or SAY[lang]["blank"]}
    call = calls[0]
    name, args = call["function"]["name"], call["function"].get("arguments") or {}
    print(f"  Jarvis: {name} {json.dumps(args, ensure_ascii=False)}")
    if name == "run_command":
        command = str(args.get("command", "")).strip()
        if not command:
            return {"text": SAY[lang]["failed"]}
        PENDING.clear()  # only the newest request can be approved
        key = uuid.uuid4().hex
        PENDING[key] = (messages, call, command, lang)
        return {"confirm": {"id": key, "command": command}}
    spoken, output = use_tool(name, args, lang)
    return {"text": spoken} if spoken else explain(messages, call, output, lang)


def confirm(body):
    item = PENDING.pop(body.get("id"), None)
    if not item:
        raise ValueError("That request has expired")
    messages, call, command, lang = item
    if body.get("allow") is not True:
        return {"text": SAY[lang]["cancel"]}
    shell = "/bin/zsh" if Path("/bin/zsh").exists() else "/bin/sh"
    ok, output = run(shell, "-c", command, timeout=60)
    print(f"  Ran ({'ok' if ok else 'failed'}): {command}")
    return explain(messages, call, ("" if ok else "The command FAILED.\n") + output, lang)


# ---- the local web page -------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, data, ctype="application/json"):
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(raw)

    def trusted(self):
        # Refuse other websites that try to reach this local page.
        hosts = {f"localhost:{ARGS.port}", f"127.0.0.1:{ARGS.port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin is None or origin in {"http://" + h for h in hosts})

    def do_GET(self):
        if not self.trusted():
            return self.reply(403, {"error": "Forbidden"})
        if self.path == "/":
            page = PAGE.replace("__LANG__", ARGS.language)
            return self.reply(200, page.encode(), "text/html; charset=utf-8")
        if self.path == "/api/status":
            try:
                ollama("/api/version", timeout=5)
                return self.reply(200, {"model": ARGS.model})
            except Exception:
                return self.reply(502, {"error": "Ollama is not running. Open the Ollama app."})
        return self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if not self.trusted():
            return self.reply(403, {"error": "Forbidden"})
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_BODY:
            return self.reply(413, {"error": "Bad request size"})
        body = self.rfile.read(size)
        path, _, query = self.path.partition("?")
        try:
            if path == "/api/transcribe":
                return self.reply(200, transcribe(body, "en" if query == "lang=en" else "ml"))
            if path == "/api/speak":
                return self.reply(200, speak(body.decode()), "audio/wav")
            if path == "/api/chat":
                return self.reply(200, chat(json.loads(body)))
            if path == "/api/confirm":
                return self.reply(200, confirm(json.loads(body)))
            return self.reply(404, {"error": "Not found"})
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            return self.reply(502, {"error": f"{exc.code} {detail}"})
        except Exception as exc:
            return self.reply(502, {"error": f"{type(exc).__name__}: {exc}"})


def main():
    global ARGS
    p = argparse.ArgumentParser(description="Hands-free Jarvis")
    p.add_argument("--model", default="qwen3.5:4b")
    p.add_argument("--language", choices=("ml", "en"), default="ml")
    p.add_argument("--beam", type=int, default=2, help="1 is faster, 5 more accurate")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--ollama", default="http://127.0.0.1:11434")
    p.add_argument("--no-browser", action="store_true")
    ARGS = p.parse_args()
    try:
        names = {m["name"] for m in ollama("/api/tags", timeout=5)["models"]}
    except Exception:
        sys.exit("Ollama is not running. Open the Ollama app, then try again.")
    if ARGS.model not in names:
        sys.exit(f"The model is missing. Run this first:  ollama pull {ARGS.model}")
    try:
        import faster_whisper  # noqa: F401
        recogniser(ARGS.language)
        if ARGS.language == "ml":
            print("Loading the Malayalam voice...")
            speak("ശരി")
    except ImportError as exc:
        sys.exit(f"A speech package is missing ({exc.name}). Run:\n  uv pip install --python "
                 "~/.openjarvis/.venv/bin/python faster-whisper piper-tts")
    try:
        web = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
    except OSError:
        sys.exit("Jarvis is already running in another window. Stop it there with Ctrl + C.")
    print("Loading the AI model...")
    try:
        think([{"role": "user", "content": "Hello"}], ARGS.language)
    except Exception as exc:
        print(f"Warning: the model did not answer: {exc}")
    url = f"http://localhost:{ARGS.port}/"
    print(f"Jarvis is ready: {url}\nPress Ctrl + C here to stop.")
    if not ARGS.no_browser:
        webbrowser.open(url)
    try:
        web.serve_forever()
    except KeyboardInterrupt:
        print("\nGoodbye, sir.")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Jarvis</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}
body{margin:0;height:100vh;display:flex;flex-direction:column;align-items:center;
 background:radial-gradient(circle at 50% 42%,#06222e,#02080c 65%);color:#c9f3ff;
 font:16px/1.5 "Avenir Next","Helvetica Neue","Malayalam Sangam MN","Noto Sans Malayalam",sans-serif;overflow:hidden}
canvas{flex:1;min-height:0;width:100%}
#state{letter-spacing:.3em;text-transform:uppercase;font-size:14px;color:#5fdcff}
#you,#say{max-width:760px;width:90%;text-align:center;margin:8px 0 0}
#you{color:#7fa9b8;min-height:24px}
#say{font-size:21px;min-height:96px;max-height:28vh;overflow:auto}
form{display:flex;gap:8px;width:90%;max-width:560px;margin:14px 0 26px}
input{flex:1;background:#041820;border:1px solid #17495c;color:inherit;font:inherit;
 border-radius:8px;padding:10px 14px}
button{background:#0b4a60;border:1px solid #2aa7cf;color:#e6fbff;font:inherit;
 border-radius:8px;padding:10px 18px;cursor:pointer}
button:hover{background:#0f6582}
#ask{display:none;width:90%;max-width:760px;border:1px solid #d9a441;border-radius:8px;
 padding:12px 16px;margin-top:12px;background:#1c1503}
#ask pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:18vh;overflow:auto;
 margin:6px 0 12px;font:14px/1.5 Menlo,monospace;color:#ffe2a8}
:focus-visible{outline:2px solid #5fdcff;outline-offset:2px}
</style></head><body>
<canvas id="c" aria-hidden="true"></canvas>
<div id="state" role="status">Offline</div>
<p id="you"></p><p id="say" aria-live="polite">Click Start, then say &ldquo;Jarvis&rdquo;.</p>
<div id="ask" role="alertdialog" aria-labelledby="askh"><span id="askh"></span><pre id="cmd"></pre>
<button type="button" id="yes"></button> <button type="button" id="no"></button></div>
<form id="f"><button type="button" id="go">Start</button>
<input id="t" placeholder="Or type here" aria-label="Message" autocomplete="off">
<button>Send</button><button type="button" id="lang"></button></form>
<script>
const $=id=>document.getElementById(id);
// The Malayalam recogniser spells "Jarvis" many ways: a short word, ja...s, near the start.
const WAKE={en:/\b(jarvis|jarvis's|jervis|javis|jarves|jarvus|charvis|travis)\b[\s,.!?:;-]*/i,
 ml:/^\s*(?:[^\s]+\s+)?(?:ജ[ാ]?[\u0D00-\u0D7F]{1,7}(?:സ്|സ|ഷ്|സേ)|jarvis)(?=[\s,.!?]|$)[\s,.!?:;-]*/i};
const T={en:{ready:'At your service, sir.',yes:'Yes, sir?',allow:'Allow',deny:'Cancel',
  ask:'Jarvis wants to run this command on your Mac:',say:'I need your permission on the screen, sir.'},
 ml:{ready:'ഞാൻ തയ്യാറാണ്, സർ.',yes:'പറയൂ, സർ.',allow:'അനുവദിക്കുക',deny:'വേണ്ട',
  ask:'ഈ കമാൻഡ് നിങ്ങളുടെ മാക്കിൽ പ്രവർത്തിപ്പിക്കട്ടെ?',say:'ഇത് ചെയ്യാൻ സ്ക്രീനിൽ അനുവാദം തരൂ, സർ.'}};
let lang='__LANG__';
const FOLLOW_MS=8000;
let state='offline',level=0,history=[],awakeUntil=0,busy=false,ctx=null,micOn=false;
const LABEL={offline:'Offline',waiting:'Say "Jarvis"',awake:'Listening',
 hearing:'Hearing you',thinking:'Thinking',speaking:'Speaking'};
function set(s){state=s;$('state').textContent=LABEL[s]}
function idle(){busy=false;set(!micOn?'offline':Date.now()<awakeUntil?'awake':'waiting')}
setInterval(()=>{if(!busy&&state==='awake'&&Date.now()>awakeUntil)set('waiting')},300);

async function post(url,body){
  const r=await fetch(url,{method:'POST',body});
  const d=await r.json();if(!r.ok)throw Error(d.error||r.status);return d}

/* ---- speaking: the Mac's own voices ---- */
function pickVoice(){
  const v=speechSynthesis.getVoices();
  return v.find(x=>/^Daniel/.test(x.name)&&/en.GB/.test(x.lang))
    ||v.find(x=>/en.GB/.test(x.lang)&&x.localService)||v.find(x=>/^en/.test(x.lang))}
if('speechSynthesis' in window)speechSynthesis.getVoices();
let current=null;
function browserVoice(text){
  return new Promise(done=>{
    if(!('speechSynthesis' in window))return done();
    speechSynthesis.cancel();
    const u=current=new SpeechSynthesisUtterance(text);
    const v=pickVoice();if(v){u.voice=v;u.lang=v.lang}
    const t=setTimeout(done,4000+text.length*110);   // browsers can drop onend
    u.onend=u.onerror=()=>{clearTimeout(t);done()};
    speechSynthesis.speak(u)})}
let out=null,playing=null;
async function speak(text){
  $('say').textContent=text;set('speaking');text=text.replace(/[*_#`]/g,'');
  if(lang==='en')return browserVoice(text);
  try{
    const r=await fetch('/api/speak',{method:'POST',body:text});
    if(!r.ok)throw Error((await r.json()).error);
    const buf=await out.decodeAudioData(await r.arrayBuffer());
    await new Promise(done=>{const n=playing=out.createBufferSource();n.buffer=buf;
      n.connect(out.destination);n.onended=done;setTimeout(done,buf.duration*1000+1500);n.start()})
  }catch(e){$('say').textContent=text+'  (Voice problem: '+e.message+')'}}
function unlock(){out=out||new(window.AudioContext||webkitAudioContext)();out.resume()}

function permission(command){
  $('askh').textContent=T[lang].ask;$('cmd').textContent=command;
  $('yes').textContent=T[lang].allow;$('no').textContent=T[lang].deny;
  $('ask').style.display='block';
  return new Promise(done=>{const end=v=>{$('ask').style.display='none';done(v)};
    $('yes').onclick=()=>end(true);$('no').onclick=()=>end(false)})}

async function ask(text){
  busy=true;set('thinking');$('you').textContent=text;$('say').textContent='';
  history.push({role:'user',content:text});
  try{
    let d=await post('/api/chat',JSON.stringify({messages:history,lang}));
    if(d.confirm){
      const choice=permission(d.confirm.command);speak(T[lang].say);
      const allow=await choice;if(playing)try{playing.stop()}catch(e){}
      speechSynthesis.cancel();set('thinking');
      d=await post('/api/confirm',JSON.stringify({id:d.confirm.id,allow}))}
    history.push({role:'assistant',content:d.text});history=history.slice(-10);
    await speak(d.text)
  }catch(e){history.pop();$('say').textContent='Problem: '+e.message}
  await new Promise(r=>setTimeout(r,350));           // let the echo fade
  awakeUntil=Date.now()+FOLLOW_MS;reset();idle()}

async function heard(wav){
  busy=true;const awake=Date.now()<awakeUntil||state==='hearing'&&heardAwake;
  try{
    const {text}=await post('/api/transcribe?lang='+lang,wav);
    const m=WAKE[lang].exec(text);
    const words=(m?text.slice(m.index+m[0].length):text).trim();
    if(!m&&!awake){reset();return idle()}
    if(!/[\p{L}\p{N}]/u.test(words)){
      if(m){await speak(T[lang].yes);await new Promise(r=>setTimeout(r,350));
        awakeUntil=Date.now()+FOLLOW_MS}
      reset();return idle()}
    await ask(words)
  }catch(e){$('say').textContent='Problem: '+e.message;reset();idle()}}

/* ---- listening: record speech until a short silence ---- */
let pre=[],rec=null,quiet=0,noise=.004,heardAwake=false;
function reset(){pre=[];rec=null;quiet=0}
function onAudio(e){
  const x=e.inputBuffer.getChannelData(0);let s=0;
  for(const v of x)s+=v*v;
  const rms=Math.sqrt(s/x.length),dt=x.length/ctx.sampleRate;
  level=Math.max(level*.8,Math.min(1,rms*9));
  if(busy)return;
  const loud=rms>Math.max(.01,noise*3);
  if(!rec){
    pre.push(new Float32Array(x));if(pre.length*dt>.5)pre.shift();
    if(!loud){noise=noise*.97+rms*.03;return}
    rec=pre;pre=[];quiet=0;rec.voiced=dt;
    heardAwake=Date.now()<awakeUntil;set('hearing');return}
  rec.push(new Float32Array(x));
  if(loud){quiet=0;rec.voiced+=dt}else quiet+=dt;
  if(quiet<.8&&rec.length*dt<15)return;
  const take=rec;reset();
  if(take.voiced<.2){noise=Math.min(.05,noise*1.3);return idle()}
  if(take.length*dt>=15)noise=Math.min(.05,noise*1.5);
  set(heardAwake?'thinking':'hearing');heard(wav(take,ctx.sampleRate))}
function wav(parts,rate){
  const n=parts.reduce((a,p)=>a+p.length,0),all=new Float32Array(n);let o=0;
  for(const p of parts){all.set(p,o);o+=p.length}
  const step=rate/16000,len=Math.floor(n/step),b=new DataView(new ArrayBuffer(44+len*2));
  const str=(p,s)=>[...s].forEach((c,i)=>b.setUint8(p+i,c.charCodeAt(0)));
  str(0,'RIFF');b.setUint32(4,36+len*2,true);str(8,'WAVEfmt ');b.setUint32(16,16,true);
  b.setUint16(20,1,true);b.setUint16(22,1,true);b.setUint32(24,16000,true);
  b.setUint32(28,32000,true);b.setUint16(32,2,true);b.setUint16(34,16,true);
  str(36,'data');b.setUint32(40,len*2,true);
  for(let i=0;i<len;i++){                            // average, then downsample
    const a=Math.floor(i*step),z=Math.max(a+1,Math.floor((i+1)*step));let s=0;
    for(let j=a;j<z&&j<n;j++)s+=all[j];
    b.setInt16(44+i*2,Math.max(-1,Math.min(1,s/(z-a)))*32767,true)}
  return new Blob([b],{type:'audio/wav'})}

let stream=null;
$('go').onclick=async()=>{
  unlock();
  if(micOn){micOn=false;stream.getTracks().forEach(t=>t.stop());ctx.close();
    speechSynthesis.cancel();reset();level=0;$('go').textContent='Start';
    if(!busy)idle();return}
  try{
    const s=await(await fetch('/api/status')).json();
    if(s.error)throw Error(s.error);
    stream=await navigator.mediaDevices.getUserMedia({audio:
      {echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
    ctx=new(window.AudioContext||webkitAudioContext)();await ctx.resume();
    const node=ctx.createScriptProcessor(4096,1,1);
    node.onaudioprocess=onAudio;window._node=node;
    ctx.createMediaStreamSource(stream).connect(node);node.connect(ctx.destination);
    micOn=true;$('go').textContent='Stop';busy=true;
    await speak(T[lang].ready);await new Promise(r=>setTimeout(r,350));
    reset();idle()
  }catch(e){$('say').textContent='Problem: '+(e.name==='NotAllowedError'
    ?'the microphone is blocked. Allow it in the browser and in System Settings.':e.message)}};
$('f').onsubmit=e=>{e.preventDefault();const t=$('t').value.trim();
  if(t&&!busy){unlock();$('t').value='';reset();ask(t)}};

function showLang(){$('lang').textContent=lang==='ml'?'English':'മലയാളം';
  document.documentElement.lang=lang}
$('lang').onclick=()=>{if(busy)return;lang=lang==='ml'?'en':'ml';history=[];awakeUntil=0;showLang()};
showLang();

/* ---- the glowing core ---- */
const c=$('c'),g=c.getContext('2d'),calm=matchMedia('(prefers-reduced-motion:reduce)');
let a=0,glow=0;
function draw(ts){
  const d=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;
  if(c.width!==w*d||c.height!==h*d){c.width=w*d;c.height=h*d}
  g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);
  const speed={offline:.1,waiting:.3,awake:.7,hearing:1,thinking:2.6,speaking:1}[state];
  if(!calm.matches)a+=.01*speed;
  const talk=state==='speaking'?.35+.3*Math.abs(Math.sin(ts/130)*Math.sin(ts/310)):0;
  const aim=state==='offline'?.05:Math.max(talk,level,state==='thinking'?.4:.15);
  glow+=(aim-glow)*.15;if(state!=='hearing')level*=.93;
  const R=Math.min(w,h)*.36,hue=state==='thinking'?38:192;
  g.translate(w/2,h/2);
  const col=(l,o)=>`hsla(${hue},95%,${l}%,${o})`;
  const core=R*(.34+glow*.22),gr=g.createRadialGradient(0,0,0,0,0,core*2.1);
  gr.addColorStop(0,col(92,.95));gr.addColorStop(.3,col(62,.75));gr.addColorStop(1,col(50,0));
  g.fillStyle=gr;g.beginPath();g.arc(0,0,core*2.1,0,7);g.fill();
  [[.62,3,3,.8],[.74,1.5,24,.6],[.86,7,5,.35],[1,1.5,2,.8]].forEach(([k,lw,n,o],i)=>{
    g.lineWidth=lw;g.strokeStyle=col(62,o);
    const turn=a*(i%2?-1:1)*(1.6-i*.3),seg=Math.PI*2/n;
    for(let j=0;j<n;j++){g.beginPath();
      g.arc(0,0,R*k,turn+j*seg,turn+j*seg+seg*(n>10?.45:.72));g.stroke()}});
  g.strokeStyle=col(70,.7);g.lineWidth=2;
  for(let j=0;j<72;j++){const t=j/72*Math.PI*2,
    l=R*(.03+glow*.22*Math.abs(Math.sin(j*1.7+ts/170)));
    g.beginPath();g.moveTo(Math.cos(t)*R*1.05,Math.sin(t)*R*1.05);
    g.lineTo(Math.cos(t)*(R*1.05+l),Math.sin(t)*(R*1.05+l));g.stroke()}
  requestAnimationFrame(draw)}
requestAnimationFrame(draw);
</script></body></html>
"""

if __name__ == "__main__":
    main()
