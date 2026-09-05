#!/usr/bin/env python3
"""Dependency-free browser dashboard for UAV localization controls."""

from __future__ import annotations

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from uav_runtime import AtomicConfigStore, RuntimeMetrics


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UAV Localization Control</title>
<style>
:root { color-scheme: dark; font-family: system-ui, sans-serif; }
body { margin: 0; background: #10151c; color: #e7edf4; }
header { padding: 18px 24px; background: #17212b; position: sticky; top: 0; z-index: 2; }
h1 { margin: 0; font-size: 21px; }
#status { color: #82d9a5; margin-top: 5px; }
main { display: grid; grid-template-columns: minmax(300px, 2fr) minmax(260px, 1fr); gap: 18px; padding: 18px; }
.card { background: #17212b; border: 1px solid #293847; border-radius: 10px; padding: 16px; }
.group { display: grid; grid-template-columns: repeat(auto-fit,minmax(220px,1fr)); gap: 10px; margin-bottom: 18px; }
h2 { font-size: 17px; margin: 0 0 12px; color: #8fd3ff; }
label { display: flex; flex-direction: column; gap: 5px; font-size: 13px; color: #b8c7d6; }
input,select,button { font: inherit; color: #eef5fb; background: #0d141b; border: 1px solid #3a4d60; border-radius: 5px; padding: 8px; }
button { cursor: pointer; background: #1769aa; border-color: #2585d2; font-weight: 650; width: 100%; }
button:hover { background: #237cbc; }
.metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.metric { background: #0d141b; border-radius: 6px; padding: 10px; }
.metric b { display: block; font-size: 21px; color: #fff; }
.metric span { font-size: 12px; color: #98aabc; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; color: #c5d2df; font-size: 12px; }
.warning { color: #ffc66d; font-size: 12px; margin-top: 10px; }
@media(max-width:800px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header><h1>UAV Localization Control</h1><div id="status">Connecting…</div></header>
<main>
  <section class="card">
    <form id="controls"></form>
    <button id="save" type="button">Apply on next frame</button>
    <div class="warning">Camera intrinsics, mount rotation and CRS are intentionally locked during flight.</div>
  </section>
  <aside class="card">
    <h2>Live metrics</h2>
    <div class="metrics" id="metrics"></div>
    <h2 style="margin-top:18px">Latest result</h2>
    <pre id="latest">No frames processed</pre>
  </aside>
</main>
<script>
let revision = 0;
let controls = {};
let schema = {};
let enums = {};
const label = name => name.replaceAll("_"," ").replace(/\b\w/g,c=>c.toUpperCase());

function renderControls(doc) {
  revision = doc.revision; controls = doc.controls; schema = doc.schema; enums = doc.enums;
  const groups = {};
  Object.entries(controls).forEach(([name,value]) => {
    const spec = schema[name];
    const group = spec ? spec.group : "Processing";
    (groups[group] ||= []).push([name,value,spec]);
  });
  const form = document.querySelector("#controls");
  form.innerHTML = "";
  Object.entries(groups).forEach(([group,fields]) => {
    const title = document.createElement("h2"); title.textContent = group; form.append(title);
    const container = document.createElement("div"); container.className = "group";
    fields.forEach(([name,value,spec]) => {
      const holder = document.createElement("label"); holder.textContent = label(name);
      let input;
      if (enums[name]) {
        input = document.createElement("select");
        enums[name].forEach(option => {
          const element = document.createElement("option");
          element.value = option; element.textContent = option; element.selected = option === value;
          input.append(element);
        });
      } else if (typeof value === "boolean") {
        input = document.createElement("input"); input.type = "checkbox"; input.checked = value;
      } else {
        input = document.createElement("input"); input.type = "number"; input.value = value;
        if (spec) { input.min = spec.min; input.max = spec.max; input.step = spec.step; }
      }
      input.id = name; input.dataset.kind = typeof value; holder.append(input); container.append(holder);
    });
    form.append(container);
  });
}

async function loadConfig() {
  const response = await fetch("/api/config");
  if (!response.ok) throw new Error(await response.text());
  renderControls(await response.json());
}

async function saveConfig() {
  const changes = {};
  Object.entries(controls).forEach(([name,oldValue]) => {
    const input = document.getElementById(name);
    let value = input.type === "checkbox" ? input.checked :
      (input.dataset.kind === "number" ? Number(input.value) : input.value);
    if (value !== oldValue) changes[name] = value;
  });
  const response = await fetch("/api/config", {
    method: "PUT", headers: {"Content-Type":"application/json"},
    body: JSON.stringify({expected_revision: revision, changes})
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "Update failed");
  renderControls(body);
  document.querySelector("#status").textContent = `Revision ${body.revision} applied`;
  document.querySelector("#save").textContent = `Applied revision ${body.revision}`;
}

async function loadMetrics() {
  const response = await fetch("/api/metrics"); if (!response.ok) return;
  const data = await response.json();
  const values = {
    State: data.state,
    Processed: data.processed,
    Matched: data.matched,
    Dropped: data.dropped,
    "Recent latency": data.mean_recent_latency_seconds == null ? "—" : data.mean_recent_latency_seconds.toFixed(3)+" s"
  };
  document.querySelector("#metrics").innerHTML = Object.entries(values)
    .map(([k,v])=>`<div class="metric"><b>${v}</b><span>${k}</span></div>`).join("");
  document.querySelector("#latest").textContent = data.latest ? JSON.stringify(data.latest,null,2) : "No frames processed";
}

document.querySelector("#save").onclick = () => saveConfig().catch(error => {
  document.querySelector("#status").textContent = error.message;
});
loadConfig().then(()=>document.querySelector("#status").textContent=`Ready · revision ${revision}`)
  .catch(error=>document.querySelector("#status").textContent=error.message);
loadMetrics(); setInterval(loadMetrics,1000);
</script>
</body>
</html>"""


def make_handler(store: AtomicConfigStore, metrics: RuntimeMetrics):
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "UAVControl/1.0"

        def send_json(self, status: int, value: Any) -> None:
            payload = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                payload = DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif path == "/api/config":
                self.send_json(HTTPStatus.OK, store.document())
            elif path == "/api/metrics":
                self.send_json(HTTPStatus.OK, metrics.snapshot())
            elif path == "/api/health":
                self.send_json(HTTPStatus.OK, {"ok": True})
            else:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_PUT(self) -> None:
            if urlparse(self.path).path != "/api/config":
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 65536:
                    raise ValueError("invalid request size")
                request = json.loads(self.rfile.read(length))
                changes = request.get("changes")
                if not isinstance(changes, dict):
                    raise ValueError("'changes' must be an object")
                store.update(changes, request.get("expected_revision"))
                self.send_json(HTTPStatus.OK, store.document())
            except RuntimeError as error:
                self.send_json(HTTPStatus.CONFLICT, {"error": str(error)})
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def create_dashboard_server(
    store: AtomicConfigStore,
    metrics: RuntimeMetrics,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(store, metrics))


def start_dashboard_thread(
    store: AtomicConfigStore,
    metrics: RuntimeMetrics,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = create_dashboard_server(store, metrics, host, port)
    thread = threading.Thread(
        target=server.serve_forever, name="uav-dashboard", daemon=True
    )
    thread.start()
    return server, thread


def main() -> None:
    parser = argparse.ArgumentParser(description="UAV localization dashboard")
    parser.add_argument("--config", default="flight_config.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    store = AtomicConfigStore(args.config)
    metrics = RuntimeMetrics()
    server = create_dashboard_server(store, metrics, args.host, args.port)
    print(f"Dashboard: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
