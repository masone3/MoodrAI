"""
Moodr as a local app: the catalogue page plus buttons that use your Spotify login.

    python3 -W ignore serve.py        # then it opens http://127.0.0.1:8765

Only this computer can reach it, and every request must carry a secret that the page itself
holds, so other websites open in your browser can't use your Spotify login through it.
"""
import argparse
import json
import re
import secrets
import tempfile
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from codebase.catalogue import has_file, open_db, set_override
from codebase.catalogue_page import render_page
from codebase.ingest import AUDIO, ingest
from codebase.matching import match_track
from codebase.playlist_classify import classify_playlist
from codebase.suggest import build_suggestions, create_picks_playlist

MAX_UPLOAD = 300 * 1024 * 1024  # one audio file; a 10-minute WAV is about 100 MB
MAX_JSON = 2_000_000

APP_SNIPPET = r"""
<style>
#app-root{margin:0 0 var(--s6)}
.actions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--s3)}
.action{display:flex;flex-direction:column;align-items:flex-start;justify-content:center;
  gap:var(--s1);min-height:96px;padding:var(--s4) var(--s5);border:1px solid var(--line-strong);
  border-radius:var(--r);background:var(--surface);color:var(--fg);font:inherit;text-align:left;
  cursor:pointer;transition:border-color .15s,background .15s}
.action:hover{border-color:var(--fg)}
.action[aria-pressed="true"]{background:var(--ink);color:var(--on-ink);border-color:var(--ink)}
.action-title{font-size:1.125rem;font-weight:600}
.action-sub{font-size:.875rem;opacity:.72}
.picker{display:flex;gap:var(--s2);margin-top:var(--s3)}
.picker select{flex:1;min-width:0}
.status{margin:var(--s3) 0;min-height:1.4em;font-size:.875rem;color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:var(--s2) var(--s4);margin:0 0 var(--s3)}
.chip{display:inline-flex;align-items:center;gap:6px;font-size:.875rem;text-transform:capitalize}
.chip.dashed{padding:1px var(--s2);border:1px dashed var(--line-strong);border-radius:999px;color:var(--muted)}
.result-actions{margin:0 0 var(--s3)}
.addbar{display:flex;flex-wrap:wrap;align-items:center;gap:var(--s2) var(--s3);margin:0 0 var(--s2)}
.addbar .eyebrow{margin:0 var(--s2) 0 0}
.check{display:inline-flex;align-items:center;gap:6px;font-size:.875rem;color:var(--muted)}
select.pin{min-height:28px;padding:0 var(--s2);border-color:var(--line);font-size:.75rem;color:var(--muted)}
.dropveil{position:fixed;inset:0;z-index:10;display:grid;place-items:center;background:var(--bg);opacity:.96}
.dropveil div{padding:var(--s7);border:2px dashed var(--fg);border-radius:var(--r);
  font-size:1.125rem;text-align:center}
@media (max-width:640px){.actions{grid-template-columns:1fr}}
</style>
<script>
const APP_TOKEN = "__TOKEN__";
const MAX_UPLOAD = __MAX_BYTES__;
(function () {
  const api = (path, body) => fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: {"X-Moodr-Token": APP_TOKEN, "Content-Type": "application/json"},
    body: body === undefined ? undefined : JSON.stringify(body)
  }).then(async r => {
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  });

  // ---- a pin control on every song row (wraps the page's own row builder) ----
  const baseRow = row;
  row = function (t) {
    const li = baseRow(t);
    if (!t.file) return li;
    const sel = el("select", "pin");
    sel.setAttribute("aria-label", "Pin “" + t.title + "” to a mood");
    sel.append(new Option("Pin mood…", ""));
    LAYOUT.flat().forEach(m => sel.append(new Option(m, m)));
    if (t.pinned) sel.append(new Option("Let the model decide", "__clear__"));
    sel.onchange = async () => {
      if (!sel.value) return;
      sel.disabled = true;
      try {
        await api("/api/pin", {file: t.file, mood: sel.value === "__clear__" ? null : sel.value});
        location.reload();
      } catch (e) { sel.disabled = false; alert("Could not pin: " + e.message); }
    };
    li.querySelector(".meta").append(sel);
    return li;
  };

  // ---- the two main actions share one playlist picker ----
  const root = $("app-root");
  const action = (title, sub) => {
    const b = el("button", "action");
    b.type = "button";
    b.setAttribute("aria-pressed", "false");
    b.append(el("span", "action-title", title), el("span", "action-sub", sub));
    return b;
  };
  const bClassify = action("Classify my playlist", "See the moods in one of your playlists");
  const bSuggest = action("Songs I might like", "From your library, matched to a playlist's mood");
  const actions = el("div", "actions");
  actions.append(bClassify, bSuggest);
  const picker = el("div", "picker");
  picker.hidden = true;
  const pick = el("select");
  pick.setAttribute("aria-label", "Choose a playlist");
  const go = el("button", "btn primary", "Go");
  go.type = "button";
  picker.append(pick, go);
  const status = el("p", "status");
  status.setAttribute("role", "status");
  const chips = el("div", "chips");
  const resultActions = el("div", "result-actions");
  const result = el("ul", "list");
  root.append(actions, picker, status, chips, resultActions, result);

  let mode = null, playlists = null;

  function reset() {
    chips.replaceChildren();
    resultActions.replaceChildren();
    result.replaceChildren();
  }

  function chipList(counts, cls, prefix) {
    Object.entries(counts).forEach(([m, n]) => {
      const c = el("span", cls);
      c.append(dot(m), prefix + m + " " + n);
      chips.append(c);
    });
  }

  function plainRow(it) {
    const li = el("li", "row");
    const info = el("div", "info");
    info.append(el("div", "title", it.title), el("div", "artist", it.artist));
    const meta = el("div", "meta");
    if (it.status === "estimated") {
      const mo = el("span", "mood");
      mo.append(dot(it.mood), it.mood);
      let why = "estimated from " + it.n + " songs by this artist";
      if (it.albums) why += ", " + it.albums + (it.albums === 1 ? " album" : " albums");
      why += " (" + Math.round(it.share * 100) + "% agree)";
      meta.append(mo, el("span", "pill dashed", why));
    } else if (it.status === "varied") {
      meta.append(el("span", "pill dashed", "this artist's songs vary too much to estimate"));
    } else {
      meta.append(el("span", "mark", "no audio on this machine"));
    }
    li.append(info, meta, el("span", "slot"));
    return li;
  }

  async function choose(m) {
    mode = m;
    bClassify.setAttribute("aria-pressed", String(m === "classify"));
    bSuggest.setAttribute("aria-pressed", String(m === "suggest"));
    go.textContent = m === "classify" ? "Classify" : "Find songs";
    reset();
    if (!playlists) {
      status.textContent = "Loading your playlists… (the first time, Spotify may ask you to log in)";
      try {
        playlists = await api("/api/playlists");
        pick.replaceChildren(...playlists.map(p =>
          new Option(p.name + (p.total != null ? " (" + p.total + ")" : ""), p.id)));
      } catch (e) {
        status.textContent = "Could not load playlists: " + e.message;
        return;
      }
    }
    picker.hidden = false;
    status.textContent = playlists.length ? "Choose a playlist." : "No playlists found in your Spotify library.";
    pick.focus();
  }
  bClassify.onclick = () => choose("classify");
  bSuggest.onclick = () => choose("suggest");

  async function runClassify() {
    status.textContent = "Reading the playlist…";
    go.disabled = true;
    reset();
    try {
      const r = await api("/api/classify", {playlist_id: pick.value});
      chipList(r.counts, "chip", "");
      chipList(r.estimated_counts, "chip dashed", "~");
      const rest = r.total - r.classified - r.estimated;
      status.textContent = r.classified + " of " + r.total + " tracks classified from your audio, " +
        r.estimated + " more estimated from artists you've added (dashed), " + rest + " with neither.";
      result.append(...r.items.map(it => it.status === "classified" ? row(it) : plainRow(it)));
    } catch (e) {
      status.textContent = "Could not classify: " + e.message;
    }
    go.disabled = false;
  }

  async function runSuggest() {
    status.textContent = "Building this playlist's mood profile…";
    go.disabled = true;
    reset();
    try {
      const r = await api("/api/suggest", {playlist_id: pick.value});
      chipList(Object.fromEntries(Object.entries(r.profile).map(([m, s]) => [m, Math.round(s * 100) + "%"])),
               "chip", "");
      const basis = r.basis.classified + " songs you have audio for" +
        (r.basis.estimated ? " and " + r.basis.estimated + " estimated from artists" : "");
      if (!r.picks.length) {
        status.textContent = "Mood profile from " + basis + ". None of the other " + r.candidates +
          " songs in your catalogue fit it yet. Add more songs and try again.";
      } else {
        status.textContent = "Mood profile from " + basis + ". " + r.fitting + " of the other " +
          r.candidates + " songs in your catalogue fit it; here are the best " + r.picks.length + ".";
        const make = el("button", "btn primary", "Create this playlist on Spotify");
        make.type = "button";
        make.onclick = async () => {
          make.disabled = true;
          status.textContent = "Creating the playlist on Spotify…";
          try {
            const c = await api("/api/suggest/create", {playlist_id: pick.value});
            const d = c.created;
            status.textContent = "Created “" + d.name + "” (private): added " + d.added +
              (d.added === 1 ? " song" : " songs") + (d.kept ? ", " + d.kept + " were already in it" : "") + ".";
            resultActions.replaceChildren();
          } catch (e) {
            status.textContent = "Could not create it: " + e.message;
            make.disabled = false;
          }
        };
        resultActions.append(make);
        result.append(...r.picks.map(p => {
          const li = row({...p, borderline: false, match: "matched"});
          li.querySelector(".meta").append(el("span", "pill", Math.round(p.score * 100) + "% fit"));
          return li;
        }));
      }
    } catch (e) {
      status.textContent = "Could not build suggestions: " + e.message;
    }
    go.disabled = false;
  }
  go.onclick = () => (mode === "suggest" ? runSuggest() : runClassify());

  // ---- adding songs: choose files or a folder, or drop them anywhere on the page ----
  const addbar = el("div", "addbar");
  const filesBtn = el("button", "btn", "Choose files");
  const folderBtn = el("button", "btn", "Choose folder");
  const stopBtn = el("button", "btn ghost", "Stop");
  filesBtn.type = folderBtn.type = stopBtn.type = "button";
  stopBtn.hidden = true;
  const filesIn = el("input");
  filesIn.type = "file";
  filesIn.multiple = true;
  filesIn.accept = ".mp3,.wav,audio/mpeg,audio/wav";
  filesIn.hidden = true;
  const folderIn = el("input");
  folderIn.type = "file";
  folderIn.multiple = true;
  folderIn.setAttribute("webkitdirectory", "");
  folderIn.hidden = true;
  const spLabel = el("label", "check");
  const spBox = el("input");
  spBox.type = "checkbox";
  spBox.checked = true;
  spLabel.append(spBox, " Match to Spotify");
  addbar.append(el("span", "eyebrow", "Add songs"), filesBtn, folderBtn, spLabel, stopBtn, filesIn, folderIn);
  const addStatus = el("p", "status",
    "Your audio files stay on this computer. Only the filename, the scores and the Spotify match are saved.");
  addStatus.setAttribute("role", "status");
  document.querySelector(".tools").after(addbar, addStatus);

  const veil = el("div", "dropveil");
  veil.hidden = true;
  veil.append(el("div", undefined, "Drop .mp3 or .wav files, or a whole folder, to add them"));
  document.body.append(veil);

  let busy = false, stopped = false;

  // Read what was dropped. The entries must be captured right away, while the drop event is
  // still running, because the browser invalidates the list once the handler returns.
  function filesFromDrop(dt) {
    const entries = [...dt.items].filter(i => i.kind === "file")
      .map(i => (i.webkitGetAsEntry ? i.webkitGetAsEntry() : null)).filter(Boolean);
    if (!entries.length) return Promise.resolve([...dt.files]);
    return (async () => {
      const out = [];
      const walk = async entry => {
        if (entry.isFile) {
          out.push(await new Promise((res, rej) => entry.file(res, rej)));
        } else if (entry.isDirectory) {
          const reader = entry.createReader();
          let batch;
          do {  // readEntries hands back at most ~100 entries at a time
            batch = await new Promise((res, rej) => reader.readEntries(res, rej));
            for (const e of batch) await walk(e);
          } while (batch.length);
        }
      };
      for (const e of entries) await walk(e);
      return out;
    })();
  }

  async function run(all) {
    const isAudio = f => /\.(mp3|wav)$/i.test(f.name) && !f.name.startsWith(".");
    const byName = new Map();  // the catalogue identifies a song by its filename
    all.filter(isAudio).forEach(f => { if (!byName.has(f.name)) byName.set(f.name, f); });
    if (!byName.size) { addStatus.textContent = "No .mp3 or .wav files in that selection."; return; }
    const names = [...byName.keys()];
    addStatus.textContent = "Checking which of " + names.length + " songs are new…" +
      (spBox.checked ? " (a Spotify login tab may open the first time)" : "");
    const have = new Set((await api("/api/have", {names: names, spotify: spBox.checked})).have);
    const todo = names.filter(n => !have.has(n)).map(n => byName.get(n));
    const t = {added: 0, failed: 0, matchFailed: 0, skipped: names.length - todo.length, errors: []};
    for (let i = 0; i < todo.length && !stopped; i++) {
      const f = todo[i];
      addStatus.textContent = (i + 1) + " of " + todo.length + " · " + f.name;
      if (f.size > MAX_UPLOAD) {
        t.failed++;
        t.errors.push(f.name + ": larger than " + Math.round(MAX_UPLOAD / 1048576) + " MB");
        continue;
      }
      try {
        const r = await fetch("/api/upload?name=" + encodeURIComponent(f.name) +
                              "&spotify=" + (spBox.checked ? 1 : 0), {
          method: "POST",
          headers: {"X-Moodr-Token": APP_TOKEN, "Content-Type": "application/octet-stream"},
          body: f   // streamed from disk, never held in memory
        });
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(j.error || r.statusText);
        t.added += j.added;
        t.failed += j.failed;
        t.matchFailed += j.match_failed;
        if (j.errors && j.errors.length) t.errors.push(j.errors[0]);
      } catch (e) {
        t.failed++;
        t.errors.push(f.name + ": " + e.message);
      }
    }
    let msg = (stopped ? "Stopped early. " : "Done. ") + "Added " + t.added +
      (t.added === 1 ? " song" : " songs");
    if (t.skipped) msg += ", " + t.skipped + " already in the catalogue";
    if (t.failed) msg += ", " + t.failed + " could not be read";
    if (t.matchFailed) msg += ", " + t.matchFailed +
      " not matched to Spotify (python3 rematch_catalogue.py can retry)";
    msg += ".";
    if (t.errors.length) msg += " First problem: " + t.errors[0];
    addStatus.textContent = msg;
    if (t.added > 0) {
      const b = el("button", "btn", "Reload to see them");
      b.type = "button";
      b.onclick = () => location.reload();
      addStatus.append(" ", b);
    }
  }

  async function start(source) {
    if (busy) return;
    busy = true;
    stopped = false;
    [filesBtn, folderBtn].forEach(b => b.disabled = true);
    stopBtn.hidden = false;
    addStatus.textContent = "Reading what you chose…";
    try {
      await run(await source);
    } catch (e) {
      addStatus.textContent = "Something went wrong: " + e.message;
    }
    busy = false;
    stopBtn.hidden = true;
    [filesBtn, folderBtn].forEach(b => b.disabled = false);
  }

  filesBtn.onclick = () => filesIn.click();
  folderBtn.onclick = () => folderIn.click();
  filesIn.onchange = () => { const f = [...filesIn.files]; filesIn.value = ""; start(f); };
  folderIn.onchange = () => { const f = [...folderIn.files]; folderIn.value = ""; start(f); };
  stopBtn.onclick = () => { stopped = true; addStatus.textContent = "Stopping after the current song…"; };

  let depth = 0;
  const hasFiles = e => e.dataTransfer && [...e.dataTransfer.types].includes("Files");
  window.addEventListener("dragenter", e => { if (hasFiles(e)) { depth++; veil.hidden = false; } });
  window.addEventListener("dragleave", e => {
    if (hasFiles(e)) { depth = Math.max(0, depth - 1); if (!depth) veil.hidden = true; }
  });
  window.addEventListener("dragover", e => e.preventDefault());  // otherwise the browser opens the file
  window.addEventListener("drop", e => {
    e.preventDefault();
    depth = 0;
    veil.hidden = true;
    if (hasFiles(e)) start(filesFromDrop(e.dataTransfer));
  });

  render();
})();
</script>
"""


def make_server(db_path=None, spotify_factory=None, predict_fn=None, port=8765):
    token = secrets.token_urlsafe(24)
    lock = threading.Lock()
    classify_lock = threading.Lock()  # one song is classified at a time
    state = {"spotify": None}

    def spotify():
        with lock:  # log in once, on first use
            if state["spotify"] is None:
                state["spotify"] = spotify_factory()
            return state["spotify"]

    def db():
        return open_db(db_path) if db_path else open_db()

    def default_predict(path):
        from codebase.predict import REG, predict_track  # heavy imports, so only when needed
        return predict_track(path, REG)

    predict = predict_fn or default_predict

    def playlists(_body):
        out = []
        for p in spotify().my_playlists():
            total = (p.get("tracks") or p.get("items") or {}).get("total")
            out.append({"id": p["id"], "name": p.get("name", "(unnamed)"), "total": total})
        return out

    def classify(body):
        playlist_id = str(body.get("playlist_id", ""))
        if not re.fullmatch(r"[A-Za-z0-9]{1,64}", playlist_id):
            raise ValueError("that is not a Spotify playlist id")
        tracks = spotify().playlist_tracks(playlist_id)
        conn = db()
        try:
            return classify_playlist(conn, tracks)
        finally:
            conn.close()

    def pin(body):
        file, mood = body.get("file"), body.get("mood")
        if not isinstance(file, str):
            raise ValueError("file is required")
        conn = db()
        try:
            if not set_override(conn, file, mood or None):  # raises ValueError for an unknown mood
                raise ValueError("that song is not in the catalogue")
        finally:
            conn.close()
        return {"ok": True}

    def have(body):
        names = body.get("names")
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError("names must be a list of file names")
        if len(names) > 10000:
            raise ValueError(f"{len(names)} songs at once is too many; choose fewer")
        if body.get("spotify"):
            spotify()  # log in now, so a login problem shows before anything is copied
        conn = db()
        try:
            return {"have": [n for n in names if has_file(conn, n)]}
        finally:
            conn.close()

    def upload(handler, query):
        q = parse_qs(query)
        name = (q.get("name") or [""])[0]
        if (not name or name != Path(name).name or "\\" in name or "\x00" in name
                or name.startswith(".") or Path(name).suffix.lower() not in AUDIO):
            raise ValueError("that is not an .mp3 or .wav file name")
        length = int(handler.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("empty upload")
        if length > MAX_UPLOAD:
            raise ValueError(f"file is larger than {MAX_UPLOAD // 1048576} MB")
        want_match = (q.get("spotify") or ["0"])[0] == "1"

        with tempfile.TemporaryDirectory() as tmp:  # deleted as soon as this song is done
            path = Path(tmp) / name
            remaining = length
            with open(path, "wb") as out:
                while remaining > 0:
                    chunk = handler.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        raise ValueError("the upload was cut off")
                    out.write(chunk)
                    remaining -= len(chunk)
            with classify_lock:
                match = None
                if want_match:
                    client = spotify()
                    match = lambda n: match_track(client, n)
                conn = db()
                try:
                    s = ingest(conn, [path], predict, match)
                finally:
                    conn.close()
        return {k: s[k] for k in ("added", "failed", "match_failed", "skipped_existing", "errors")}

    def suggest_playlist(body, create):
        playlist_id = str(body.get("playlist_id", ""))
        if not re.fullmatch(r"[A-Za-z0-9]{1,64}", playlist_id):
            raise ValueError("that is not a Spotify playlist id")
        client = spotify()
        name = next((p.get("name") for p in client.my_playlists() if p.get("id") == playlist_id), None)
        if not name:
            raise ValueError("that playlist is not in your library")
        tracks = client.playlist_tracks(playlist_id)
        conn = db()
        try:
            out = build_suggestions(conn, tracks)
        finally:
            conn.close()
        out["playlist_name"] = name
        if create and out["picks"]:
            out["created"] = create_picks_playlist(client, name, out["picks"])
        return out

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # keep the terminal quiet

        def _send(self, status, body, ctype="application/json; charset=utf-8"):
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status, obj):
            self._send(status, json.dumps(obj))

        def _guard(self):
            """Only requests addressed to this machine (blocks DNS-rebinding tricks)."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):
                self._json(403, {"error": "bad host"})
                return False
            return True

        def _authed(self):
            given = self.headers.get("X-Moodr-Token", "").encode("utf-8")
            if not secrets.compare_digest(given, token.encode("utf-8")):
                self._json(403, {"error": "missing or wrong token"})
                return False
            return True

        def _run(self, fn, body):
            try:
                self._json(200, fn(body))
            except ValueError as e:
                self._json(400, {"error": str(e)})
            except Exception as e:  # Spotify or database trouble
                traceback.print_exc()
                self._json(500, {"error": f"{type(e).__name__}: {e}"})

        def do_GET(self):
            if not self._guard():
                return
            url = urlsplit(self.path)
            if url.path == "/":
                conn = db()
                try:
                    page = render_page(conn)
                finally:
                    conn.close()
                snippet = (APP_SNIPPET.replace("__TOKEN__", token)
                           .replace("__MAX_BYTES__", str(MAX_UPLOAD)))
                self._send(200, page.replace("</body>", snippet + "</body>", 1),
                           "text/html; charset=utf-8")
            elif url.path == "/api/playlists":
                if self._authed():
                    self._run(playlists, None)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._guard():
                return
            url = urlsplit(self.path)
            if url.path == "/api/upload":  # raw audio bytes, so no JSON body
                if self._authed():
                    self._run(lambda _body: upload(self, url.query), None)
                return
            fn = {"/api/classify": classify, "/api/pin": pin, "/api/have": have,
                  "/api/suggest": lambda b: suggest_playlist(b, False),
                  "/api/suggest/create": lambda b: suggest_playlist(b, True)}.get(url.path)
            if fn is None:
                self._json(404, {"error": "not found"})
                return
            if not self._authed():
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_JSON:
                    self._json(413, {"error": "request too large"})
                    return
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:  # includes malformed JSON
                self._json(400, {"error": "bad request body"})
                return
            self._run(fn, body)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.token = token
    return server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="don't open the browser")
    args = ap.parse_args()

    from codebase.spotify_client import SpotifyClient  # only needed once the server really runs
    server = make_server(spotify_factory=SpotifyClient, port=args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Moodr is running at {url}   (Ctrl+C to stop)")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()