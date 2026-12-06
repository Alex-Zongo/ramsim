"""Assemble the published architecture page: the existing Architecture page
as one tab, the Vehicle and Primer tabs (vehicle_tab.html) as two more, with the vehicle
report embedded as data.

    PYTHONPATH=src .venv/bin/python -m ramsim.vehicle.report jobys4evtol
    .venv/bin/python research/docs/build_page.py [--report build/report/jobys4evtol.json]

architecture.html is read, never written. Output: build/docs/index.html.
"""
import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def build(arch_html: str, frag: str, data_json: str) -> str:
    style = re.search(r"<style>.*?</style>", frag, re.S).group(0)
    body = frag[frag.index("</style>") + len("</style>"):]
    # The data goes in a <script type="application/json">; only "</" can end it.
    body = body.replace("__VEHICLE_DATA__", data_json.replace("</", "<\\/"))

    out = arch_html.replace("</head>", style + "\n</head>", 1)
    tabbar = ('<nav class="tabbar" aria-label="Sections"><div class="in" role="tablist">'
              '<button role="tab" data-tab="architecture" aria-selected="true">Architecture</button>'
              '<button role="tab" data-tab="vehicle" aria-selected="false">Vehicle</button>'
              '<button role="tab" data-tab="primer" aria-selected="false">Primer</button>'
              '</div></nav>\n<div id="tab-architecture" class="tabpane">')
    out = out.replace('<div class="wrap">', tabbar + '\n<div class="wrap">', 1)
    # close the architecture pane after its .wrap, i.e. before its <script>
    i = out.index("<script>")
    out = out[:i] + "</div><!-- /tab-architecture -->\n" + body + "\n" + out[i:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=os.path.join(ROOT, "build", "report", "jobys4evtol.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "docs", "index.html"))
    a = ap.parse_args()
    with open(os.path.join(HERE, "architecture.html")) as fh:
        arch = fh.read()
    with open(os.path.join(HERE, "vehicle_tab.html")) as fh:
        frag = fh.read()
    with open(a.report) as fh:
        data = fh.read()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write(build(arch, frag, data))
    print("wrote", a.out, "%.0f kB" % (os.path.getsize(a.out) / 1024))


if __name__ == "__main__":
    main()
