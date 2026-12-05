"""Export 3D structural data bundle and build standalone multi-engine HTML pose inspector."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import gemmi
import numpy as np
from rdkit import Chem

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "outputs/figures/supplementary/viewer_3d_data.json"
OUT_HTML = REPO_ROOT / "outputs/figures/supplementary/interactive_6rz4_inspector.html"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bignay_cadd.structure_qc import STANDARD_AA_HEAVY_BONDS

CANDIDATE_CODES = ("PRA", "GLC", "SQU", "VTE", "RHA", "LRG", "STI", "TET", "EPI")


def _r3(vec: Any) -> list[float]:
    """Round a 3-element coordinate sequence to 3 decimal places."""
    return [round(float(vec[0]), 3), round(float(vec[1]), 3), round(float(vec[2]), 3)]


def _pack_mol_sdf(sdf_path: Path) -> dict[str, Any]:
    """Extract heavy-atom symbols, 3D coordinates, and bonds from the top-1 pose of an SDF."""
    mol = Chem.SDMolSupplier(str(sdf_path), removeHs=True)[0]
    if mol is None:
        raise ValueError(f"Could not read molecule from {sdf_path}")
    xyz = np.asarray(mol.GetConformer(0).GetPositions(), dtype=float)
    return {
        "elems": [a.GetSymbol() for a in mol.GetAtoms()],
        "coords": [_r3(row) for row in xyz],
        "bonds": [
            [b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble() == 2)]
            for b in mol.GetBonds()
        ],
    }


def _render_inspector_html(bundle_json: str) -> str:
    """Render the standalone interactive HTML5 Canvas 3D receptor & multi-engine candidate inspector."""
    template = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Human CysLT1R (6RZ4) &amp; Multi-Engine Candidate 3D Pose Inspector</title>
  <style>
    :root {
      --bg: #f8fafc; --card: #ffffff; --fg: #0f172a; --muted: #475569;
      --border: #cbd5e1; --accent: #0072b2; --accent-fg: #ffffff;
    }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 16px; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); }
    .wrap { max-width: 1360px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
    .hdr { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; padding-bottom: 10px; border-bottom: 1px solid var(--border); }
    .hdr h1 { margin: 0; font-size: 18px; font-weight: 700; }
    .hdr p { margin: 3px 0 0; font-size: 12px; color: var(--muted); }
    .btn-row { display: flex; flex-wrap: wrap; gap: 6px; }
    button { padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--fg); font-size: 12px; font-weight: 600; cursor: pointer; }
    button.active { background: var(--accent); color: var(--accent-fg); border-color: var(--accent); }
    .grid { display: grid; grid-template-columns: 1fr 340px; gap: 14px; }
    @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
    .pad { padding: 14px; display: flex; flex-direction: column; gap: 10px; }
    .pad h2 { margin: 0; font-size: 13px; font-weight: 700; }
    .canvas-box { position: relative; width: 100%; height: 590px; background: #ffffff; }
    canvas { width: 100%; height: 100%; display: block; cursor: grab; }
    canvas:active { cursor: grabbing; }
    .legend { padding: 9px 14px; border-top: 1px solid var(--border); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px; font-size: 11.5px; background: #f8fafc; }
    .leg-items { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
    .sw { display: inline-block; width: 12px; height: 5px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
    .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
    select { width: 100%; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border); font-size: 12px; background: #fff; }
    label.chk { display: flex; align-items: center; gap: 7px; font-size: 12px; cursor: pointer; }
    .kv { display: flex; justify-content: space-between; font-size: 11.5px; padding: 2px 0; }
    .kv span:first-child { color: var(--muted); }
    .kv span:last-child { font-family: ui-monospace, monospace; font-weight: 600; }
    .hover-tip { position: absolute; left: 12px; bottom: 12px; padding: 6px 10px; background: rgba(255,255,255,0.95); border: 1px solid var(--border); border-radius: 6px; font-size: 12px; pointer-events: none; display: none; }
    .hint { position: absolute; right: 12px; bottom: 12px; padding: 4px 8px; background: rgba(248,250,252,0.92); border: 1px solid var(--border); border-radius: 5px; font-size: 11px; color: var(--muted); }
    .zoom-btns { position: absolute; right: 12px; top: 12px; display: flex; gap: 5px; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div>
        <h1>Human CysLT1R (6RZ4) &amp; Multi-Engine Candidate 3D Pose Inspector</h1>
        <p>Interactive 3D coordinates for protonated CysLT1R (pH 7.4), crystal KNT (PRA), bridging waters (W:2106, W:2111), and Vina / AutoDock4 / RxDock / +Waters poses</p>
      </div>
      <div class="btn-row">
        <button data-preset="pocket" class="preset-btn active">Orthosteric Pocket</button>
        <button data-preset="waters" class="preset-btn">Bridging Waters</button>
        <button data-preset="full" class="preset-btn">Full 7-TM + 30 Å Box</button>
        <button data-preset="sodium" class="preset-btn">Na+ Dyad (ASH69)</button>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="canvas-box">
          <canvas id="molCanvas"></canvas>
          <div id="hoverInfo" class="hover-tip"></div>
          <div class="zoom-btns">
            <button id="zoomOutBtn">−</button>
            <button id="zoomInBtn">+</button>
          </div>
          <div class="hint">Drag: rotate · Shift+Drag: pan · Scroll: zoom</div>
        </div>
        <div class="legend">
          <div class="leg-items">
            <span><i class="sw" style="background:#111827"></i>Crystal KNT</span>
            <span><i class="sw" style="background:#0072B2"></i>AutoDock Vina</span>
            <span><i class="sw" style="background:#E69F00"></i>AutoDock4</span>
            <span><i class="sw" style="background:#009E73"></i>RxDock</span>
            <span><i class="sw" style="background:#56B4E9"></i>Vina +Waters</span>
            <span><i class="dot" style="background:#0284C7"></i>HOH W:2106 / W:2111</span>
          </div>
          <span id="viewStatus" style="font-family:monospace;color:var(--muted)">Orthosteric Pocket</span>
        </div>
      </div>

      <div style="display:flex;flex-direction:column;gap:12px;">
        <div class="card pad">
          <h2>Candidate &amp; Engine Comparison</h2>
          <label style="font-size:11.5px;color:var(--muted)">Select Compound
            <select id="candSelect"></select>
          </label>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;padding-top:4px;">
            <label class="chk"><input type="checkbox" id="engVina" checked /> Vina (Dry)</label>
            <label class="chk"><input type="checkbox" id="engAd4" checked /> AutoDock4</label>
            <label class="chk"><input type="checkbox" id="engRxdock" checked /> RxDock</label>
            <label class="chk"><input type="checkbox" id="engWaters" /> Vina (+Waters)</label>
          </div>
          <div id="telemetryBox" style="border-top:1px solid var(--border);padding-top:8px;"></div>
        </div>

        <div class="card pad">
          <h2>Receptor &amp; Reference Layers</h2>
          <label class="chk"><input type="checkbox" id="layerCrystal" checked /> Ghosted / Reference Crystal KNT</label>
          <label class="chk"><input type="checkbox" id="layerPocket" checked /> Orthosteric Pocket Sidechains (14)</label>
          <label class="chk"><input type="checkbox" id="layerWaters" checked /> Bridging Waters (HOH W:2106, W:2111)</label>
          <label class="chk"><input type="checkbox" id="layerHbonds" /> Crystal KNT Polar Bridges (&le; 3.5 Å)</label>
          <label class="chk"><input type="checkbox" id="layerBackbone" /> 7-TM C&alpha; Trace &amp; Disulfides</label>
          <label class="chk"><input type="checkbox" id="layerBox" /> 30&times;30&times;30 Å Grid Box</label>
          <label class="chk"><input type="checkbox" id="layerLabels" checked /> Residue &amp; Water Labels</label>
        </div>
      </div>
    </div>
  </div>

  <script id="viewerData" type="application/json">__BUNDLE_JSON__</script>
  <script>
    const DATA = JSON.parse(document.getElementById("viewerData").textContent);
    const canvas = document.getElementById("molCanvas");
    const ctx = canvas.getContext("2d");

    const ENG_COLORS = { vina: "#0072B2", ad4: "#E69F00", rxdock: "#009E73", waters: "#56B4E9" };
    const state = {
      cand: "PRA",
      engines: { vina: true, ad4: true, rxdock: true, waters: false },
      preset: "pocket",
      center: [...DATA.knt_crystal.center],
      scale: 24,
      panX: 0, panY: 0,
      rot: [[1,0,0],[0,1,0],[0,0,1]],
      layers: { crystal: true, pocket: true, waters: true, hbonds: false, backbone: false, box: false, labels: true },
      hitTargets: []
    };

    const candSel = document.getElementById("candSelect");
    Object.entries(DATA.candidates).forEach(([code, info]) => {
      const opt = document.createElement("option");
      const ptag = info.db_retrieval_tag || info.documented_in_plants;
      const rtag = info.consensus_rank !== null ? `#${info.consensus_rank} ` : "Positive Control: ";
      opt.value = code;
      opt.textContent = `${rtag}${code} — ${info.name} (${ptag})`;
      candSel.appendChild(opt);
    });

    function cpk(el, base) {
      if (el === "O") return "#DC2626";
      if (el === "N") return "#2563EB";
      if (el === "S") return "#D97706";
      return base;
    }

    function rotMatrix(dx, dy) {
      const ax = dy * 0.008, ay = dx * 0.008;
      const cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay);
      return [[cy, sx*sy, cx*sy], [0, cx, -sx], [-sy, sx*cy, cx*cy]];
    }
    function mulMat(A, B) {
      const R = [[0,0,0],[0,0,0],[0,0,0]];
      for (let i=0;i<3;i++) for (let j=0;j<3;j++) for (let k=0;k<3;k++) R[i][j] += A[i][k]*B[k][j];
      return R;
    }
    function project(xyz, w, h) {
      const x = xyz[0] - state.center[0], y = xyz[1] - state.center[1], z = xyz[2] - state.center[2];
      const R = state.rot;
      const rx = R[0][0]*x + R[0][1]*y + R[0][2]*z;
      const ry = R[1][0]*x + R[1][1]*y + R[1][2]*z;
      const rz = R[2][0]*x + R[2][1]*y + R[2][2]*z;
      return [w/2 + state.panX + rx * state.scale, h/2 + state.panY - ry * state.scale, rz];
    }

    function applyPreset(name) {
      state.preset = name;
      state.panX = 0; state.panY = 0;
      document.querySelectorAll(".preset-btn").forEach(b => b.classList.toggle("active", b.dataset.preset === name));
      if (name === "pocket") {
        state.center = [...DATA.knt_crystal.center]; state.scale = 24;
        state.layers.backbone = false; state.layers.box = false; state.layers.pocket = true;
        document.getElementById("viewStatus").textContent = "Orthosteric Pocket";
      } else if (name === "waters") {
        state.center = [41.5, 24.5, 57.2]; state.scale = 36;
        state.layers.waters = true; state.layers.hbonds = true; state.layers.pocket = true;
        document.getElementById("viewStatus").textContent = "Bridging Waters (W:2106, W:2111)";
      } else if (name === "full") {
        state.center = [40.0, 24.0, 48.0]; state.scale = 7.5;
        state.layers.backbone = true; state.layers.box = true;
        document.getElementById("viewStatus").textContent = "Full 7-TM Construct + 30 Å Box";
      } else if (name === "sodium") {
        state.center = [43.2, 19.2, 41.0]; state.scale = 34;
        state.layers.backbone = true;
        document.getElementById("viewStatus").textContent = "Allosteric Na+ Dyad (A:ASH69 / B:ASP291)";
      }
      syncChecks();
      draw();
    }

    function syncChecks() {
      [["layerCrystal","crystal"],["layerPocket","pocket"],["layerWaters","waters"],["layerHbonds","hbonds"],["layerBackbone","backbone"],["layerBox","box"],["layerLabels","labels"]].forEach(([id,k]) => {
        document.getElementById(id).checked = state.layers[k];
      });
    }

    function draw() {
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, w, h);

      const prims = [];
      state.hitTargets = [];

      if (state.layers.backbone) {
        const pushChain = (pts, col) => {
          for (let i=0;i<pts.length-1;i++) {
            const p1 = project(pts[i], w, h), p2 = project(pts[i+1], w, h);
            prims.push({ z: (p1[2]+p2[2])/2 - 40, type: "line", p1, p2, col, lw: 2.1, alpha: 0.65 });
          }
        };
        pushChain(DATA.protein_ca.A, "#64748B");
        pushChain(DATA.protein_ca.B, "#0F766E");
        DATA.disulfides.forEach(ds => {
          const p1 = project(ds.p1, w, h), p2 = project(ds.p2, w, h);
          prims.push({ z: (p1[2]+p2[2])/2 - 20, type: "line", p1, p2, col: "#D97706", lw: 3.2, alpha: 0.95 });
        });
      }

      if (state.layers.box) {
        const [cx, cy, cz] = DATA.box.center, [sx, sy, sz] = DATA.box.size;
        const corners = [];
        for (const dx of [-sx/2, sx/2]) for (const dy of [-sy/2, sy/2]) for (const dz of [-sz/2, sz/2]) corners.push(project([cx+dx, cy+dy, cz+dz], w, h));
        [[0,1],[0,2],[0,4],[1,3],[1,5],[2,3],[2,6],[3,7],[4,5],[4,6],[5,7],[6,7]].forEach(([i,j]) => {
          prims.push({ z: (corners[i][2]+corners[j][2])/2, type: "line", p1: corners[i], p2: corners[j], col: "#D55E00", lw: 1.4, dash: [5,4], alpha: 0.85 });
        });
      }

      if (state.preset === "sodium" || state.layers.backbone) {
        DATA.sodium_site.forEach(res => {
          res.bonds.forEach(([i,j]) => {
            const p1 = project(res.atoms[i].xyz, w, h), p2 = project(res.atoms[j].xyz, w, h);
            prims.push({ z: (p1[2]+p2[2])/2, type: "line", p1, p2, col: "#9333EA", lw: 2.5, alpha: 0.92 });
          });
          if (state.layers.labels) {
            const pa = project(res.anchor, w, h);
            prims.push({ z: pa[2]+5, type: "label", p: pa, text: res.label, bg: "#FAF5FF", ec: "#9333EA", tc: "#581C87" });
          }
        });
      }

      if (state.layers.pocket) {
        DATA.pocket_residues.forEach(res => {
          res.bonds.forEach(([i,j]) => {
            const p1 = project(res.atoms[i].xyz, w, h), p2 = project(res.atoms[j].xyz, w, h);
            const col = cpk(res.atoms[j].e !== "C" ? res.atoms[j].e : res.atoms[i].e, "#94A3B8");
            prims.push({ z: (p1[2]+p2[2])/2 - 2, type: "line", p1, p2, col, lw: 2.0, alpha: 0.78 });
          });
          const pa = project(res.anchor, w, h);
          state.hitTargets.push({ x: pa[0], y: pa[1], r: 14, label: res.label, note: res.note });
          if (state.layers.labels && state.preset !== "full") {
            prims.push({ z: pa[2]-0.5, type: "label", p: [pa[0]+6, pa[1]-6], text: res.label, bg: "#F8FAFC", ec: "#CBD5E1", tc: "#1E293B" });
          }
        });
      }

      if (state.layers.waters) {
        DATA.waters.forEach(wat => {
          const po = project(wat.O, w, h);
          prims.push({ z: po[2]+1.5, type: "sphere", p: po, r: 7.0, col: "#0284C7", ec: "#0F172A" });
          state.hitTargets.push({ x: po[0], y: po[1], r: 14, label: wat.label, note: wat.note });
          if (state.layers.labels && state.preset !== "full") {
            prims.push({ z: po[2]+2, type: "label", p: [po[0]-8, po[1]+17], text: wat.label, bg: "#E0F2FE", ec: "#0284C7", tc: "#075985" });
          }
        });
      }

      if (state.layers.hbonds && state.preset !== "full") {
        DATA.crystal_hbonds.filter(hb => hb.dist <= 3.6).forEach(hb => {
          const p1 = project(hb.p1, w, h), p2 = project(hb.p2, w, h);
          prims.push({ z: (p1[2]+p2[2])/2 + 0.8, type: "line", p1, p2, col: "#0284C7", lw: 1.6, dash: [4,4], alpha: 0.92 });
        });
      }

      if (state.layers.crystal) {
        const ka = DATA.knt_crystal.atoms;
        const isPRA = state.cand === "PRA";
        DATA.knt_crystal.bonds.forEach(([i,j]) => {
          const p1 = project(ka[i].xyz, w, h), p2 = project(ka[j].xyz, w, h);
          prims.push({ z: (p1[2]+p2[2])/2 + (isPRA ? 1.2 : -1.0), type: "line", p1, p2, col: "#111827", lw: isPRA ? 3.4 : 2.0, alpha: isPRA ? 0.95 : 0.28 });
        });
      }

      const cinfo = DATA.candidates[state.cand];
      ["vina", "ad4", "rxdock", "waters"].forEach(eng => {
        if (!state.engines[eng] || !cinfo.poses[eng]) return;
        const pose = cinfo.poses[eng];
        const col = ENG_COLORS[eng];
        pose.bonds.forEach(([i,j]) => {
          const p1 = project(pose.coords[i], w, h), p2 = project(pose.coords[j], w, h);
          prims.push({ z: (p1[2]+p2[2])/2 + 1.0, type: "line", p1, p2, col, lw: 3.1, alpha: 0.94 });
        });
      });

      prims.sort((a,b) => a.z - b.z);
      for (const pr of prims) {
        if (pr.type === "line") {
          ctx.save(); ctx.globalAlpha = pr.alpha ?? 1; ctx.lineCap = "round";
          if (pr.dash) ctx.setLineDash(pr.dash);
          ctx.strokeStyle = pr.col; ctx.lineWidth = pr.lw;
          ctx.beginPath(); ctx.moveTo(pr.p1[0], pr.p1[1]); ctx.lineTo(pr.p2[0], pr.p2[1]); ctx.stroke();
          ctx.restore();
        } else if (pr.type === "sphere") {
          ctx.save(); ctx.beginPath(); ctx.arc(pr.p[0], pr.p[1], pr.r, 0, Math.PI*2);
          ctx.fillStyle = pr.col; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = pr.ec; ctx.stroke(); ctx.restore();
        } else if (pr.type === "label") {
          ctx.save(); ctx.font = "600 10.5px system-ui, sans-serif";
          const tw = ctx.measureText(pr.text).width, padX = 4, bh = 16;
          ctx.fillStyle = pr.bg; ctx.strokeStyle = pr.ec; ctx.lineWidth = 0.85;
          ctx.beginPath(); ctx.roundRect(pr.p[0]-tw/2-padX, pr.p[1]-bh/2, tw+padX*2, bh, 4); ctx.fill(); ctx.stroke();
          ctx.fillStyle = pr.tc; ctx.textAlign = "center"; ctx.textBaseline = "middle";
          ctx.fillText(pr.text, pr.p[0], pr.p[1]+0.5); ctx.restore();
        }
      }
      updateTelemetry(cinfo);
    }

    function updateTelemetry(c) {
      const wTxt = c.waters_score !== null ? `${c.waters_score.toFixed(2)} kcal/mol` : "n/a";
      const rankTxt = c.consensus_rank !== null ? `#${c.consensus_rank} of 86 (Mean ${c.mean_rank.toFixed(2)})` : "Positive Control";
      const rxRkTxt = c.rxdock_rank !== null ? ` (Rk #${c.rxdock_rank})` : " (Ctrl)";
      const pairTxt = c.med_va_rmsd !== null
        ? `${c.med_va_rmsd.toFixed(1)} / ${c.med_vr_rmsd.toFixed(1)} / ${c.med_ar_rmsd.toFixed(1)} &Aring;`
        : `${c.best_3x3_rmsd.toFixed(2)} &Aring;`;
      document.getElementById("telemetryBox").innerHTML = `
        <div class="kv"><span>Library Consensus Rank</span><span>${rankTxt}</span></div>
        <div class="kv"><span>NP-Database Retrieval</span><span>${c.db_retrieval_tag} (${c.plant_species} plant spp.)</span></div>
        <div class="kv"><span>Vina / AD4 (kcal/mol)</span><span>${c.vina_score.toFixed(2)} / ${c.ad4_score.toFixed(2)}</span></div>
        <div class="kv"><span>RxDock SCORE.INTER</span><span>${c.rxdock_inter.toFixed(2)}${rxRkTxt}</span></div>
        <div class="kv"><span>Vina +Waters (3-seed)</span><span>${wTxt}</span></div>
        <div class="kv"><span>Pairwise Medians (V-A/V-R/A-R)</span><span>${pairTxt}</span></div>
        <div class="kv"><span>min27 RMSD / PoseBusters</span><span>${c.best_3x3_rmsd.toFixed(2)} &Aring; &middot; ${c.pb_pass}/3 pass</span></div>
      `;
    }

    let drag = false, shift = false, lx = 0, ly = 0;
    canvas.addEventListener("mousedown", e => { drag = true; shift = e.shiftKey || e.button === 2; lx = e.clientX; ly = e.clientY; });
    window.addEventListener("mouseup", () => { drag = false; });
    window.addEventListener("mousemove", e => {
      if (drag) {
        const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
        if (shift) { state.panX += dx; state.panY += dy; } else { state.rot = mulMat(rotMatrix(dx, dy), state.rot); }
        draw(); return;
      }
      const rect = canvas.getBoundingClientRect();
      const hit = state.hitTargets.find(t => Math.hypot(t.x - (e.clientX - rect.left), t.y - (e.clientY - rect.top)) <= t.r);
      const tip = document.getElementById("hoverInfo");
      if (hit) { tip.textContent = `${hit.label}: ${hit.note}`; tip.style.display = "block"; } else { tip.style.display = "none"; }
    });
    canvas.addEventListener("wheel", e => { e.preventDefault(); state.scale = Math.max(4, Math.min(85, state.scale * (e.deltaY < 0 ? 1.12 : 0.89))); draw(); }, { passive: false });
    canvas.addEventListener("contextmenu", e => e.preventDefault());

    document.getElementById("zoomInBtn").addEventListener("click", () => { state.scale = Math.min(85, state.scale * 1.2); draw(); });
    document.getElementById("zoomOutBtn").addEventListener("click", () => { state.scale = Math.max(4, state.scale * 0.82); draw(); });
    document.querySelectorAll(".preset-btn").forEach(b => b.addEventListener("click", () => applyPreset(b.dataset.preset)));
    candSel.addEventListener("change", e => { state.cand = e.target.value; draw(); });
    [["engVina","vina"],["engAd4","ad4"],["engRxdock","rxdock"],["engWaters","waters"]].forEach(([id,k]) => {
      document.getElementById(id).addEventListener("change", e => { state.engines[k] = e.target.checked; draw(); });
    });
    [["layerCrystal","crystal"],["layerPocket","pocket"],["layerWaters","waters"],["layerHbonds","hbonds"],["layerBackbone","backbone"],["layerBox","box"],["layerLabels","labels"]].forEach(([id,k]) => {
      document.getElementById(id).addEventListener("change", e => { state.layers[k] = e.target.checked; draw(); });
    });
    window.addEventListener("resize", draw);
    applyPreset("pocket");
  </script>
</body>
</html>
"""
    return template.replace("__BUNDLE_JSON__", bundle_json)


def main() -> None:
    """Export `viewer_3d_data.json` and `interactive_6rz4_inspector.html` with multi-engine poses."""
    pdb_path = REPO_ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb"
    struct = gemmi.read_structure(str(pdb_path))

    ca_a, ca_b = [], []
    res_lookup: dict[tuple[str, str, str], dict[str, tuple[np.ndarray, str]]] = {}
    for ch in struct[0]:
        for res in ch:
            res_lookup[(ch.name, str(res.seqid), res.name)] = {
                a.name: (np.array([a.pos.x, a.pos.y, a.pos.z], dtype=float), a.element.name)
                for a in res
            }
            if res.name != "HOH" and "CA" in res_lookup[(ch.name, str(res.seqid), res.name)]:
                pos = _r3(res_lookup[(ch.name, str(res.seqid), res.name)]["CA"][0])
                if ch.name == "A":
                    ca_a.append(pos)
                else:
                    ca_b.append(pos)

    def pack_residue(ch: str, ri: str, rn: str, label: str, note: str = "") -> dict[str, Any]:
        amap = res_lookup[(ch, ri, rn)]
        anames = [n for n in amap if not n.startswith("H") and n not in {"OXT", "O"}]
        if not anames:
            anames = list(amap)
        idx_map = {n: i for i, n in enumerate(anames)}
        atoms = [{"n": n, "e": amap[n][1], "xyz": _r3(amap[n][0])} for n in anames]
        bonds = [
            [idx_map[a1], idx_map[a2]]
            for a1, a2 in STANDARD_AA_HEAVY_BONDS.get(rn, ())
            if a1 in idx_map and a2 in idx_map
        ]
        return {"label": label, "note": note, "atoms": atoms, "bonds": bonds, "anchor": _r3(amap[anames[-1]][0])}

    pocket_defs = [
        ("A", "79", "ARG", "A:ARG79", "Cationic clamp; salt bridge to tetrazolate"),
        ("A", "100", "THR", "A:THR100", "Backbone carbonyl H-bonds to HOH W:2106"),
        ("A", "103", "LEU", "A:LEU103*", "Experimental pocket rotamer retained unchanged"),
        ("A", "104", "TYR", "A:TYR104", "Polar H-bond anchor (KNT & LRG)"),
        ("A", "108", "TYR", "A:TYR108", "Aromatic lateral cleft wall"),
        ("A", "150", "PHE", "A:PHE150", "Hydrophobic / π-stacking wall"),
        ("A", "158", "PHE", "A:PHE158", "Deep lipophilic tunnel"),
        ("A", "174", "PHE", "A:PHE174", "ECL2 aromatic lid"),
        ("A", "175", "GLU", "A:GLU175", "Deprotonated acidic pocket rim"),
        ("A", "190", "HIS", "A:HIS190", "Neutral HIE tautomer"),
        ("B", "249", "TYR", "B:TYR249", "H-bonds to bridging water HOH W:2111"),
        ("B", "253", "ARG", "B:ARG253", "Cationic/cation-π clamp"),
        ("B", "256", "HIS", "B:HIS256", "Neutral HIE π-stacking anchor"),
        ("B", "281", "LEU", "B:LEU281", "Lipophilic cleft floor"),
    ]
    pocket_residues = [pack_residue(*pd) for pd in pocket_defs]

    sodium_site = [
        pack_residue("A", "69", "ASP", "A:ASP69 (ASH)", "Protonated neutral ASH (holo pKa 9.69)"),
        pack_residue("B", "291", "ASP", "B:ASP291", "Deprotonated Na+ dyad partner (holo pKa 5.23)"),
    ]
    disulfides = [
        {
            "label": "A:CYS14–B:CYS267",
            "p1": _r3(res_lookup[("A", "14", "CYS")]["SG"][0]),
            "p2": _r3(res_lookup[("B", "267", "CYS")]["SG"][0]),
        },
        {
            "label": "A:CYS96–A:CYS173",
            "p1": _r3(res_lookup[("A", "96", "CYS")]["SG"][0]),
            "p2": _r3(res_lookup[("A", "173", "CYS")]["SG"][0]),
        },
    ]
    termini = [
        {"label": "A:SER11 (NH3+)", "xyz": _r3(res_lookup[("A", "11", "SER")]["CA"][0])},
        {"label": "A:LYS222 (COO-)", "xyz": _r3(res_lookup[("A", "222", "LYS")]["CA"][0])},
        {"label": "B:LEU225 (NH3+)", "xyz": _r3(res_lookup[("B", "225", "LEU")]["CA"][0])},
        {"label": "B:GLY300 (COO-)", "xyz": _r3(res_lookup[("B", "300", "GLY")]["CA"][0])},
    ]

    waters = []
    for ri, note in [
        ("2106", "B=14.75 Å², bridges A:THR100 / A:ARG79 / KNT.N2"),
        ("2111", "B=20.37 Å², bridges B:TYR249 / KNT.O2,N1"),
    ]:
        w = res_lookup[("W", ri, "HOH")]
        waters.append(
            {
                "label": f"HOH W:{ri}",
                "note": note,
                "O": _r3(w["O"][0]),
                "H1": _r3(w["H1"][0]),
                "H2": _r3(w["H2"][0]),
            }
        )

    knt = Chem.SDMolSupplier(str(REPO_ROOT / "inputs/reference/6rz4/knt_crystal.sdf"), removeHs=True)[0]
    knt_names = json.loads(knt.GetProp("ccd_atom_names_in_order"))
    knt_xyz = np.asarray(knt.GetConformer(0).GetPositions(), dtype=float)
    knt_data = {
        "center": _r3(knt_xyz.mean(axis=0)),
        "atoms": [{"n": knt_names[i], "e": a.GetSymbol(), "xyz": _r3(knt_xyz[i])} for i, a in enumerate(knt.GetAtoms())],
        "bonds": [[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble() == 2)] for b in knt.GetBonds()],
    }

    crystal_hbonds = []
    for a_lbl, a_xyz, b_lbl, b_xyz in [
        ("W:2106.O", res_lookup[("W", "2106", "HOH")]["O"][0], "KNT.N2", knt_xyz[19]),
        ("W:2106.O", res_lookup[("W", "2106", "HOH")]["O"][0], "A:THR100.O", res_lookup[("A", "100", "THR")]["O"][0]),
        ("W:2106.O", res_lookup[("W", "2106", "HOH")]["O"][0], "A:ARG79.NH2", res_lookup[("A", "79", "ARG")]["NH2"][0]),
        ("W:2111.O", res_lookup[("W", "2111", "HOH")]["O"][0], "KNT.O2", knt_xyz[20]),
        ("W:2111.O", res_lookup[("W", "2111", "HOH")]["O"][0], "KNT.N1", knt_xyz[0]),
        ("W:2111.O", res_lookup[("W", "2111", "HOH")]["O"][0], "B:TYR249.OH", res_lookup[("B", "249", "TYR")]["OH"][0]),
        ("KNT.N1", knt_xyz[0], "A:TYR104.OH", res_lookup[("A", "104", "TYR")]["OH"][0]),
        ("KNT.N3", knt_xyz[1], "A:ARG79.NH1", res_lookup[("A", "79", "ARG")]["NH1"][0]),
    ]:
        crystal_hbonds.append(
            {
                "label": f"{a_lbl} – {b_lbl}",
                "p1": _r3(a_xyz),
                "p2": _r3(b_xyz),
                "dist": round(float(np.linalg.norm(a_xyz - b_xyz)), 2),
            }
        )

    with (REPO_ROOT / "records/bignay_87_results.csv").open("r", encoding="utf-8", newline="") as f:
        master_by_code = {r["code"]: r for r in csv.DictReader(f)}
    with (REPO_ROOT / "records/curation/plant_occurrence_audit.csv").open("r", encoding="utf-8", newline="") as f:
        plant_audit = {r["code"]: r for r in csv.DictReader(f)}

    def _viewer_db_tag(row: dict[str, str]) -> str:
        code_k = row["code"]
        doc = row["documented_in_plants"]
        if code_k == "PRA" or doc == "Reference":
            return "Positive Control"
        if doc == "No":
            return "No DB hit"
        pa = plant_audit.get(code_k, {})
        scope = row.get("plant_hit_match_scope", pa.get("plant_hit_match_scope", "")).strip().lower()
        if scope == "connectivity_isomer_only":
            return "Conn.-only"
        if scope == "exact_cid":
            return "Plant-DB"
        exact_p = row.get("exact_cid_plant_np_hit", pa.get("exact_cid_plant_np_hit", "")).strip().lower()
        if exact_p == "false":
            return "Plant-DB" if code_k == "LRG" else "Conn.-only"
        if exact_p == "true":
            return "Plant-DB"
        return "Conn.-only" if code_k in {"GLC", "DDA"} else "Plant-DB"

    def _waters_median_sdf(sid: str) -> Path | None:
        wdir = REPO_ROOT / f"outputs/docking/screening_28_vina_waters/{sid}"
        if not wdir.is_dir():
            return None
        sc_pairs: list[tuple[int, float]] = []
        for sd in (101, 202, 303):
            mp = wdir / f"seed-{sd}" / "metadata.json"
            if mp.is_file():
                meta = json.loads(mp.read_text(encoding="utf-8"))
                sc_pairs.append((sd, float(meta["scores"][0]["affinity_kcal_mol"])))
        if not sc_pairs:
            return None
        med = float(statistics.median([sc for _, sc in sc_pairs]))
        best_sd, _ = min(sc_pairs, key=lambda pair: (abs(pair[1] - med), pair[0]))
        p = wdir / f"seed-{best_sd}" / "poses.sdf"
        return p if p.is_file() else None

    candidates: dict[str, Any] = {}
    for code in CANDIDATE_CODES:
        row = master_by_code[code]
        sid = row["refined_state_id"]
        vs = int(row["vina_rep_seed"])
        as_ = int(row["ad4_rep_seed"])
        rs = int(row["rxdock_rep_seed"])
        wat_sdf = _waters_median_sdf(sid)

        candidates[code] = {
            "code": code,
            "name": row["compound_name"],
            "consensus_rank": int(row["consensus_rank"]) if row["consensus_rank"] != "" else None,
            "mean_rank": float(row["consensus_mean_rank"]) if row["consensus_mean_rank"] != "" else None,
            "documented_in_plants": row["documented_in_plants"],
            "db_retrieval_tag": _viewer_db_tag(row),
            "plant_species": int(row["plant_species_count"]),
            "vina_score": float(row["vina_score_kcal_mol"]),
            "ad4_score": float(row["ad4_score_kcal_mol"]),
            "rxdock_inter": float(row["rxdock_inter_score"]),
            "rxdock_rank": int(float(row["rxdock_inter_rank"])) if row["rxdock_inter_rank"] != "" else None,
            "waters_score": float(row["waters_vina_kcal_mol"]) if row["waters_vina_kcal_mol"] != "" else None,
            "best_3x3_rmsd": float(row["allseed_min_cross_method_rmsd_A"]),
            "med_va_rmsd": float(row["med_rmsd_vina_ad4_A"]) if row.get("med_rmsd_vina_ad4_A", "") != "" else float(row["rep_rmsd_vina_ad4_A"]),
            "med_vr_rmsd": float(row["med_rmsd_vina_rxdock_A"]) if row.get("med_rmsd_vina_rxdock_A", "") != "" else float(row["rep_rmsd_vina_rxdock_A"]),
            "med_ar_rmsd": float(row["med_rmsd_ad4_rxdock_A"]) if row.get("med_rmsd_ad4_rxdock_A", "") != "" else float(row["rep_rmsd_ad4_rxdock_A"]),
            "pb_pass": int(row["posebusters_pass_count"]),
            "knt_polar": int(row["knt_polar_anchor_hits_of_7"]),
            "poses": {
                "vina": _pack_mol_sdf(REPO_ROOT / f"outputs/docking/screening_87_vina_dry/{sid}/seed-{vs}/poses.sdf"),
                "ad4": _pack_mol_sdf(REPO_ROOT / f"outputs/docking/screening_87_ad4_dry/{sid}/seed-{as_}/poses.sdf"),
                "rxdock": _pack_mol_sdf(REPO_ROOT / f"outputs/docking/screening_87_rxdock_dry/{sid}/seed-{rs}/poses.sdf"),
                "waters": _pack_mol_sdf(wat_sdf) if wat_sdf is not None else None,
            },
        }

    bundle = {
        "box": {"center": [40.092, 28.287, 57.099], "size": [30.0, 30.0, 30.0]},
        "protein_ca": {"A": ca_a, "B": ca_b},
        "disulfides": disulfides,
        "sodium_site": sodium_site,
        "termini": termini,
        "pocket_residues": pocket_residues,
        "waters": waters,
        "knt_crystal": knt_data,
        "crystal_hbonds": crystal_hbonds,
        "candidates": candidates,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    bundle_str = json.dumps(bundle)
    OUT_JSON.write_text(bundle_str, encoding="utf-8")
    OUT_HTML.write_text(_render_inspector_html(bundle_str), encoding="utf-8")
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)} ({OUT_JSON.stat().st_size} bytes) and {OUT_HTML.relative_to(REPO_ROOT)} ({OUT_HTML.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
