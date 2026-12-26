"""Generate all 18 DeepSeek Whale Cursors across 2 themes x 3 sizes = 108 HiDPI .cur/.ani files.
Themes: Deep Ocean Navy ("ocean") & Seafoam Pearl ("seafoam").
"""

import argparse
import base64
import math
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cursor_io import encode_cur_bytes, write_ani, write_cur

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(ROOT, "build", "assets")


def _find_browser() -> str:
    env_p = os.environ.get("CHROME_PATH")
    if env_p and os.path.isfile(env_p):
        return env_p
    for p in [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("No Chrome/Edge browser found. Set CHROME_PATH env var.")


CHROME_PATH = _find_browser()
CELL = 256
SIZES_CUR = [32, 48, 64, 96, 128]
SIZES_ANI = [32, 48, 64, 96]

PRESETS = {
    "standard": ("ocean", 0.78, "cursors"),
    "mini": ("ocean", 0.68, "cursors_mini"),
    "large": ("ocean", 0.95, "cursors_large"),
    "seafoam": ("seafoam", 0.78, "cursors_seafoam"),
    "seafoam_mini": ("seafoam", 0.68, "cursors_seafoam_mini"),
    "seafoam_large": ("seafoam", 0.95, "cursors_seafoam_large"),
}


def img_uri(fn: str) -> str:
    with open(os.path.join(ASSETS_DIR, fn), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


ASSETS = {
    "tail": img_uri("whale_tail.png"),
    "tail_sf": img_uri("whale_tail_seafoam.png"),
    "busy_happy_idle": img_uri("busy_happy_idle.png"),
    "busy_happy_fin_out": img_uri("busy_happy_fin_out.png"),
    "busy_happy_fin_L": img_uri("busy_happy_fin_L.png"),
    "busy_wink_idle": img_uri("busy_wink_idle.png"),
    "busy_wink_fin_out": img_uri("busy_wink_fin_out.png"),
}

OCEAN_DEFS = """
  <defs>
    <linearGradient id="bodyGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#4F72B0"/>
      <stop offset="48%" stop-color="#28427B"/>
      <stop offset="100%" stop-color="#172448"/>
    </linearGradient>
    <linearGradient id="bodyLight" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#6994D6"/>
      <stop offset="100%" stop-color="#2A467F"/>
    </linearGradient>
    <linearGradient id="gold" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FFF6D2"/>
      <stop offset="38%" stop-color="#F0CA7B"/>
      <stop offset="76%" stop-color="#C49342"/>
      <stop offset="100%" stop-color="#8C6024"/>
    </linearGradient>
    <radialGradient id="gemGlow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.95"/>
      <stop offset="45%" stop-color="#8BE6FF" stop-opacity="0.58"/>
      <stop offset="100%" stop-color="#4D9CFF" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="waveRing" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#98F2FF"/>
      <stop offset="45%" stop-color="#58A8FF"/>
      <stop offset="100%" stop-color="#D2F4FF"/>
    </linearGradient>
    <linearGradient id="finOuter" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#2B467C"/>
      <stop offset="100%" stop-color="#4F79C2"/>
    </linearGradient>
    <linearGradient id="finUnder" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#E4F3FF"/>
      <stop offset="100%" stop-color="#FFFFFF"/>
    </linearGradient>
    <linearGradient id="ribbonBlue" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#9CEAFF"/>
      <stop offset="100%" stop-color="#4DA2F0"/>
    </linearGradient>
    <linearGradient id="crimson" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FF7888"/>
      <stop offset="50%" stop-color="#E43A56"/>
      <stop offset="100%" stop-color="#A11B33"/>
    </linearGradient>
    <linearGradient id="gloveGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="68%" stop-color="#EDF5FF"/>
      <stop offset="100%" stop-color="#C6DCF5"/>
    </linearGradient>
    <filter id="drop" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="3" stdDeviation="3.5" flood-color="#0E1836" flood-opacity="0.38"/>
    </filter>
    <clipPath id="clipPerson"><circle cx="184" cy="182" r="46"/></clipPath>
  </defs>
"""

SEAFOAM_DEFS = OCEAN_DEFS
for _o, _n in [
    ('stop-color="#4F72B0"', 'stop-color="#FFFFFF"'),
    ('stop-color="#28427B"', 'stop-color="#DCF0FF"'),
    ('stop-color="#172448"', 'stop-color="#9ACBF7"'),
    ('stop-color="#6994D6"', 'stop-color="#F2FAFF"'),
    ('stop-color="#2A467F"', 'stop-color="#B0D8FC"'),
    ('stop-color="#FFF6D2"', 'stop-color="#FFFFFF"'),
    ('stop-color="#F0CA7B"', 'stop-color="#B4D8FC"'),
    ('stop-color="#C49342"', 'stop-color="#6B9FD9"'),
    ('stop-color="#8C6024"', 'stop-color="#3E6BA8"'),
    ('stop-color="#2B467C"', 'stop-color="#90C8F8"'),
    ('stop-color="#4F79C2"', 'stop-color="#D8EEFF"'),
    ('flood-color="#0E1836"', 'flood-color="#1C3B70"'),
]:
    SEAFOAM_DEFS = SEAFOAM_DEFS.replace(_o, _n)


def apply_seafoam(inner: str) -> str:
    for o, n in [
        ("#162040", "#1C3B70"),
        ("#4264A2", "#FFFFFF"),
        ("#1C2F5C", "#B0D8FA"),
        ("#182952", "#E4F4FF"),
        ("rgba(22,38,76,0.72)", "rgba(226,244,255,0.88)"),
        (ASSETS["tail"], ASSETS["tail_sf"]),
    ]:
        inner = inner.replace(o, n)
    return inner


def scale_about(inner: str, hx64: int, hy64: int, scale: float) -> str:
    hx, hy = hx64 * 4.0, hy64 * 4.0
    return f'<g transform="translate({hx:.2f},{hy:.2f}) scale({scale:.4f}) translate({-hx:.2f},{-hy:.2f})">{inner}</g>'


def sapphire_gem(cx: float, cy: float, r: float, rot: float = 0.0, sw: float = 3.2, glow: bool = True) -> str:
    """Faceted ocean-sapphire diamond/droplet gem with champagne-gold bezel."""
    w = r * 0.78
    pts = f"0,{-r:.2f} {w:.2f},0 0,{r:.2f} {-w:.2f},0"
    p_glow = f'<circle cx="0" cy="0" r="{r*1.18:.2f}" fill="url(#gemGlow)"/>' if glow else ""
    return f'''<g transform="translate({cx:.2f},{cy:.2f}) rotate({rot:.2f})">
      {p_glow}
      <polygon points="{pts}" fill="url(#gold)" stroke="#162040" stroke-width="{sw:.2f}" stroke-linejoin="round"/>
      <polygon points="0,{-r*0.76:.2f} {w*0.74:.2f},0 0,0" fill="#B6F4FF"/>
      <polygon points="0,{-r*0.76:.2f} {-w*0.74:.2f},0 0,0" fill="#70C6FF"/>
      <polygon points="{w*0.74:.2f},0 0,{r*0.76:.2f} 0,0" fill="#468EF0"/>
      <polygon points="{-w*0.74:.2f},0 0,{r*0.76:.2f} 0,0" fill="#2A58B8"/>
      <circle cx="{-w*0.18:.2f}" cy="{-r*0.26:.2f}" r="{r*0.16:.2f}" fill="#FFFFFF" opacity="0.92"/>
    </g>'''


def droplet_svg(cx: float, cy: float, r: float, fill: str = "#A8ECFF", stroke: str = "#162040", sw: float = 2.4) -> str:
    d = f"M {cx:.2f},{cy-r*1.25:.2f} Q {cx+r*1.1:.2f},{cy+r*0.2:.2f} {cx:.2f},{cy+r*0.95:.2f} Q {cx-r*1.1:.2f},{cy+r*0.2:.2f} {cx:.2f},{cy-r*1.25:.2f} Z"
    return f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" stroke-linejoin="round"/>'


def sparkle_svg(cx: float, cy: float, r: float, fill: str = "#FFF5CC", stroke: str = "#162040", sw: float = 2.2) -> str:
    d = f"M {cx:.2f},{cy-r:.2f} Q {cx:.2f},{cy:.2f} {cx+r:.2f},{cy:.2f} Q {cx:.2f},{cy:.2f} {cx:.2f},{cy+r:.2f} Q {cx:.2f},{cy:.2f} {cx-r:.2f},{cy:.2f} Q {cx:.2f},{cy:.2f} {cx:.2f},{cy-r:.2f} Z"
    return f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" stroke-linejoin="round"/>'


def whale_fin_pair(cx: float, cy: float, scale: float = 1.0, rot: float = 0.0) -> str:
    """Signature sideways whale fin ears with scalloped white underside and tiny sky-blue bows."""
    return f'''<g transform="translate({cx:.2f},{cy:.2f}) rotate({rot:.2f}) scale({scale:.3f})">
      <!-- Left fin -->
      <path d="M -8,4 Q -24,-10 -50,-4 Q -36,14 -10,12 Z" fill="url(#finOuter)" stroke="#FFFFFF" stroke-width="8" stroke-linejoin="round"/>
      <path d="M -8,4 Q -24,-10 -50,-4 Q -36,14 -10,12 Z" fill="url(#finOuter)" stroke="#162040" stroke-width="3.8" stroke-linejoin="round"/>
      <path d="M -12,8 Q -28,12 -44,-1 Q -28,2 -12,5 Z" fill="url(#finUnder)"/>
      <circle cx="-11" cy="5" r="5" fill="url(#ribbonBlue)" stroke="#162040" stroke-width="2"/>
      <!-- Right fin -->
      <path d="M 8,4 Q 24,-10 50,-4 Q 36,14 10,12 Z" fill="url(#finOuter)" stroke="#FFFFFF" stroke-width="8" stroke-linejoin="round"/>
      <path d="M 8,4 Q 24,-10 50,-4 Q 36,14 10,12 Z" fill="url(#finOuter)" stroke="#162040" stroke-width="3.8" stroke-linejoin="round"/>
      <path d="M 12,8 Q 28,12 44,-1 Q 28,2 12,5 Z" fill="url(#finUnder)"/>
      <circle cx="11" cy="5" r="5" fill="url(#ribbonBlue)" stroke="#162040" stroke-width="2"/>
    </g>'''


def normal_arrow_body(scale: float = 1.0, with_dangles: bool = True) -> str:
    d_outer = "M 16,16 L 16,168 L 58,128 L 94,186 L 122,170 L 87,113 L 146,110 Z"
    fins = f'''<g transform="translate(88,58) rotate(36)">
      <path d="M -6,4 Q -22,-14 -48,-6 Q -34,14 -8,12 Z" fill="url(#finOuter)" stroke="#FFFFFF" stroke-width="9" stroke-linejoin="round"/>
      <path d="M -6,4 Q -22,-14 -48,-6 Q -34,14 -8,12 Z" fill="url(#finOuter)" stroke="#162040" stroke-width="4.2" stroke-linejoin="round"/>
      <path d="M 6,4 Q 26,-16 54,-8 Q 38,14 8,12 Z" fill="url(#finOuter)" stroke="#FFFFFF" stroke-width="9" stroke-linejoin="round"/>
      <path d="M 6,4 Q 26,-16 54,-8 Q 38,14 8,12 Z" fill="url(#finOuter)" stroke="#162040" stroke-width="4.2" stroke-linejoin="round"/>
      <path d="M 10,8 Q 30,12 48,-4 Q 28,2 10,5 Z" fill="url(#finUnder)"/>
      <circle cx="8" cy="4" r="6" fill="url(#ribbonBlue)" stroke="#162040" stroke-width="2.2"/>
    </g>'''
    dangles = ""
    if with_dangles:
        dangles = f'''
        <line x1="112" y1="174" x2="119" y2="206" stroke="#162040" stroke-width="7" stroke-linecap="round"/>
        <line x1="112" y1="174" x2="119" y2="206" stroke="url(#gold)" stroke-width="3.5" stroke-linecap="round"/>
        {droplet_svg(120, 214, 13, fill="#9AE8FF", stroke="#162040", sw=3.0)}
        <circle cx="150" cy="196" r="10" fill="#E6F8FF" stroke="#162040" stroke-width="2.8"/>
        <circle cx="147" cy="193" r="3" fill="#FFFFFF"/>
        '''
    return f'''<g transform="translate(16,16) scale({scale:.4f}) translate(-16,-16)">
      {dangles}
      {fins}
      <path d="{d_outer}" fill="none" stroke="#FFFFFF" stroke-width="18" stroke-linejoin="round"/>
      <path d="{d_outer}" fill="url(#bodyGrad)" stroke="#162040" stroke-width="9" stroke-linejoin="round"/>
      <path d="M 22,29 L 22,152 L 58,118 Z" fill="#4264A2"/>
      <path d="M 22,29 L 58,118 L 130,105 Z" fill="#1C2F5C"/>
      <path d="M 20,25 L 20,156 L 58,120 L 94,179 L 114,167 L 80,108 L 136,105 Z" fill="none" stroke="url(#gold)" stroke-width="6.5" stroke-linejoin="round"/>
      <path d="M 16,16 L 34,42 L 22,52 Z" fill="#FFFFFF" opacity="0.88"/>
      {sapphire_gem(56, 89, 25, rot=0, sw=3.0, glow=True)}
    </g>'''


def svg_01_normal() -> str:
    return f'<g filter="url(#drop)">{normal_arrow_body(1.10, True)}</g>'


def svg_01_normal_breathe(frame: int, total: int = 8) -> str:
    base = normal_arrow_body(1.10, True)
    if frame == 0:
        return f'<g filter="url(#drop)">{base}</g>'
    p = math.sin((frame / total) * math.pi)
    return f'''<g filter="url(#drop)">
      {base}
      <circle cx="60.0" cy="96.3" r="{26 + 19*p:.2f}" fill="url(#gemGlow)" opacity="{0.28 + 0.65*p:.3f}"/>
      <g transform="translate(60.0,96.3) rotate({(frame-4)*10:.2f})" opacity="{min(1.0, p*1.15):.3f}">
        {sparkle_svg(0, 0, 15 + 14*p, fill="#FFFFFF", stroke="none", sw=0)}
      </g>
      <circle cx="130.4" cy="233.8" r="{8 + 8*p:.2f}" fill="url(#gemGlow)" opacity="{0.3 + 0.6*p:.3f}"/>
    </g>'''


def svg_02_help() -> str:
    q = "M 145,126 C 145,98 219,98 219,128 C 219,154 182,154 182,184"
    return f'''<g filter="url(#drop)">
      {normal_arrow_body(0.80, False)}
      {whale_fin_pair(182, 98, scale=0.88)}
      <path d="{q}" fill="none" stroke="#FFFFFF" stroke-width="44" stroke-linecap="round"/>
      <path d="{q}" fill="none" stroke="#162040" stroke-width="34" stroke-linecap="round"/>
      <path d="{q}" fill="none" stroke="url(#gold)" stroke-width="23" stroke-linecap="round"/>
      <path d="M 152,118 C 160,105 202,104 210,120" fill="none" stroke="#FFF9DE" stroke-width="6" stroke-linecap="round" opacity="0.88"/>
      {droplet_svg(182, 222, 18, fill="#92E6FF", stroke="#162040", sw=3.2)}
      <circle cx="177" cy="218" r="4" fill="#FFFFFF"/>
    </g>'''


def svg_03_working(frame: int, total: int = 12) -> str:
    t = frame / total
    orbit = t * 360.0
    wag = math.sin(t * 2 * math.pi) * 20.0
    ox1, oy1 = 170 + 44 * math.cos(math.radians(orbit)), 178 + 44 * math.sin(math.radians(orbit))
    ox2, oy2 = 170 + 44 * math.cos(math.radians(orbit + 180)), 178 + 44 * math.sin(math.radians(orbit + 180))
    return f'''<g filter="url(#drop)">
      {normal_arrow_body(0.80, False)}
      <g transform="translate(174,174) rotate({wag - 30:.2f})">
        <image href="{ASSETS['tail']}" x="-8" y="-76" width="108" height="108" preserveAspectRatio="xMidYMid meet"/>
      </g>
      <circle cx="170" cy="178" r="46" fill="none" stroke="#FFFFFF" stroke-width="14" opacity="0.92"/>
      <circle cx="170" cy="178" r="46" fill="rgba(22,38,76,0.72)" stroke="#162040" stroke-width="9"/>
      <circle cx="170" cy="178" r="46" fill="none" stroke="url(#waveRing)" stroke-width="5.5" stroke-dasharray="48 16" transform="rotate({orbit:.2f},170,178)"/>
      <circle cx="170" cy="178" r="35" fill="none" stroke="url(#gold)" stroke-width="2.5" stroke-dasharray="8 8" transform="rotate({-orbit*0.5:.2f},170,178)"/>
      {sapphire_gem(170, 178, 30, rot=t*360.0, sw=3.2, glow=True)}
      {droplet_svg(ox1, oy1, 9.5, fill="#A6F0FF", stroke="#162040", sw=2.4)}
      <circle cx="{ox2:.2f}" cy="{oy2:.2f}" r="9" fill="#E8FAFF" stroke="#162040" stroke-width="2.4"/>
    </g>'''


def svg_04_busy(frame: int, total: int = 16) -> str:
    t = frame / total
    bob = math.sin(t * 2 * math.pi) * 8.0
    wag = math.sin(t * 2 * math.pi) * 18.0
    orbit = t * 360.0
    seq = [
        ("busy_happy_idle", 0.0, 1.00, 1.00, 0.0), ("busy_happy_idle", -1.0, 1.00, 1.00, 0.0),
        ("busy_happy_fin_L", -2.0, 1.01, 0.99, 1.0), ("busy_happy_fin_L", -1.5, 1.01, 0.99, 0.5),
        ("busy_happy_idle", 0.0, 1.00, 1.00, 0.0), ("busy_happy_idle", 0.5, 1.00, 1.00, 0.0),
        ("busy_happy_fin_out", 0.0, 1.02, 0.98, 2.0), ("busy_happy_idle", 0.0, 0.99, 1.01, -1.0),
        ("busy_happy_idle", 1.0, 1.00, 1.00, 0.0), ("busy_wink_fin_out", 3.0, 1.03, 0.97, 2.5),
        ("busy_wink_idle", 3.0, 1.01, 0.99, 1.0), ("busy_wink_idle", 2.5, 1.00, 1.00, 0.0),
        ("busy_wink_idle", 2.0, 1.00, 1.00, 0.0), ("busy_wink_fin_out", 1.5, 1.02, 0.98, 1.5),
        ("busy_happy_fin_out", -1.0, 0.98, 1.03, -2.0), ("busy_happy_idle", -0.5, 1.00, 1.00, 0.0),
    ]
    ak, tilt, sx, sy, edy = seq[frame % 16]
    orbits = []
    for i in range(4):
        a = math.radians(orbit + i * 90)
        px, py = 128 + 92 * math.cos(a), 128 + 92 * math.sin(a)
        if i % 2 == 0:
            orbits.append(droplet_svg(px, py, 10 + 3 * math.sin(t * 4 * math.pi + i), fill="#A0ECFF", stroke="#162040", sw=2.5))
        else:
            orbits.append(sparkle_svg(px, py, 13 + 4 * math.sin(t * 4 * math.pi + i), fill="#FFF6CC", stroke="#162040", sw=2.5))
    return f'''<g filter="url(#drop)">
      <g transform="translate(154,154) rotate({wag - 26:.2f})">
        <image href="{ASSETS['tail']}" x="-14" y="-92" width="128" height="128" preserveAspectRatio="xMidYMid meet"/>
      </g>
      <circle cx="128" cy="128" r="92" fill="none" stroke="#FFFFFF" stroke-width="11" opacity="0.88"/>
      <circle cx="128" cy="128" r="92" fill="none" stroke="url(#waveRing)" stroke-width="6.5" stroke-dasharray="58 22" transform="rotate({orbit:.2f},128,128)"/>
      <circle cx="128" cy="128" r="82" fill="none" stroke="url(#gold)" stroke-width="3" stroke-dasharray="10 10" transform="rotate({-orbit:.2f},128,128)"/>
      <g transform="translate(128,{128+bob+edy:.2f}) rotate({tilt:.2f}) scale({sx:.3f},{sy:.3f}) translate(-128,-128)">
        <image href="{ASSETS[ak]}" x="42" y="38" width="172" height="172" preserveAspectRatio="xMidYMid meet"/>
      </g>
      {''.join(orbits)}
    </g>'''


def svg_05_precision() -> str:
    arms = []
    for a in (0, 90, 180, 270):
        arms.append(f'''<g transform="translate(128,128) rotate({a})">
          <polygon points="0,-108 11,-34 0,-22 -11,-34" fill="none" stroke="#FFFFFF" stroke-width="13" stroke-linejoin="round"/>
          <polygon points="0,-108 11,-34 0,-22 -11,-34" fill="url(#bodyGrad)" stroke="#162040" stroke-width="5.5" stroke-linejoin="round"/>
          <polygon points="0,-96 4.5,-38 0,-28 -4.5,-38" fill="url(#gold)"/>
        </g>''')
    return f'''<g filter="url(#drop)">
      <circle cx="128" cy="128" r="64" fill="none" stroke="#FFFFFF" stroke-width="10" opacity="0.9"/>
      <circle cx="128" cy="128" r="64" fill="none" stroke="#162040" stroke-width="6.5" stroke-dasharray="22 14"/>
      <circle cx="128" cy="128" r="64" fill="none" stroke="url(#gold)" stroke-width="3.5" stroke-dasharray="22 14"/>
      {''.join(arms)}
      <circle cx="128" cy="128" r="10" fill="#8CE6FF" stroke="#162040" stroke-width="2.6"/>
      <circle cx="128" cy="128" r="3.5" fill="#FFFFFF"/>
    </g>'''


def svg_06_text() -> str:
    d = "M 86,32 L 106,24 L 128,42 L 150,24 L 170,32 L 155,51 L 137,54 L 137,202 L 166,210 L 166,230 L 90,230 L 90,210 L 119,202 L 119,54 L 101,51 Z"
    prism = "M 128,104 L 136,128 L 128,152 L 120,128 Z"
    return f'''<g filter="url(#drop)">
      <path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="15" stroke-linejoin="round"/>
      <path d="{d}" fill="url(#bodyGrad)" stroke="#162040" stroke-width="7" stroke-linejoin="round"/>
      <path d="M 96,35 L 116,42 L 102,46 Z" fill="url(#finUnder)"/>
      <path d="M 160,35 L 140,42 L 154,46 Z" fill="url(#finUnder)"/>
      <rect x="124.5" y="48" width="7" height="162" rx="3.5" fill="url(#gold)"/>
      <rect x="97" y="216" width="62" height="7" rx="3.5" fill="url(#gold)"/>
      <path d="{prism}" fill="url(#waveRing)" stroke="#162040" stroke-width="3.2" stroke-linejoin="round"/>
      <polygon points="128,110 132,128 128,146 124,128" fill="#FFFFFF" opacity="0.82"/>
    </g>'''


def svg_07_handwriting() -> str:
    return f'''<g filter="url(#drop)">
      <g transform="translate(24,232) rotate(-45)">
        <path d="M 206,-6 Q 238,-38 258,-22 Q 238,-2 222,12 Z" fill="url(#ribbonBlue)" stroke="#FFFFFF" stroke-width="7" stroke-linejoin="round"/>
        <path d="M 206,-6 Q 238,-38 258,-22 Q 238,-2 222,12 Z" fill="url(#ribbonBlue)" stroke="#162040" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M 0,0 L 58,-22 L 204,-20 L 214,0 L 204,20 L 58,22 Z" fill="none" stroke="#FFFFFF" stroke-width="16" stroke-linejoin="round"/>
        <path d="M 0,0 L 56,-21 L 56,21 Z" fill="url(#gold)" stroke="#162040" stroke-width="6.5" stroke-linejoin="round"/>
        <line x1="0" y1="0" x2="36" y2="0" stroke="#162040" stroke-width="4" stroke-linecap="round"/>
        <circle cx="38" cy="0" r="5" fill="#162040"/>
        <path d="M 56,-21 L 198,-19 L 210,0 L 198,19 L 56,21 Z" fill="url(#bodyGrad)" stroke="#162040" stroke-width="6.5" stroke-linejoin="round"/>
        <polygon points="58,-15 196,-14 196,-2 58,-2" fill="#4264A2"/>
        <rect x="54" y="-23" width="14" height="46" rx="4" fill="url(#gold)" stroke="#162040" stroke-width="4"/>
        <rect x="176" y="-22" width="14" height="44" rx="4" fill="url(#gold)" stroke="#162040" stroke-width="4"/>
        <path d="M 88,-18 L 116,18 M 126,-18 L 154,18" stroke="url(#gold)" stroke-width="6" stroke-linecap="round"/>
        {sapphire_gem(214, 0, 32, rot=90, sw=3.6, glow=True)}
        {droplet_svg(8, -24, 9, fill="#A6F0FF", stroke="#162040", sw=2.2)}
      </g>
    </g>'''


def svg_08_unavailable() -> str:
    return f'''<g filter="url(#drop)">
      {whale_fin_pair(128, 52, scale=1.42)}
      <circle cx="128" cy="136" r="78" fill="none" stroke="#FFFFFF" stroke-width="38"/>
      {droplet_svg(160, 102, 8.5, fill="#A8ECFF", stroke="#162040", sw=2.0)}
      <circle cx="96" cy="170" r="7.5" fill="#E8FAFF" stroke="#162040" stroke-width="2.0"/>
      <line x1="76" y1="84" x2="180" y2="188" stroke="#FFFFFF" stroke-width="31" stroke-linecap="round"/>
      <line x1="76" y1="84" x2="180" y2="188" stroke="#162040" stroke-width="24" stroke-linecap="round"/>
      <line x1="76" y1="84" x2="180" y2="188" stroke="url(#crimson)" stroke-width="15" stroke-linecap="round"/>
      <line x1="84" y1="92" x2="172" y2="180" stroke="#FFB8C4" stroke-width="3" stroke-linecap="round" opacity="0.7"/>
      <circle cx="128" cy="136" r="78" fill="none" stroke="#162040" stroke-width="28"/>
      <circle cx="128" cy="136" r="78" fill="none" stroke="url(#bodyGrad)" stroke-width="19"/>
      <circle cx="128" cy="136" r="87" fill="none" stroke="url(#gold)" stroke-width="4.2"/>
      <circle cx="128" cy="136" r="69" fill="none" stroke="url(#gold)" stroke-width="4.0"/>
    </g>'''


def double_arrow_svg(angle: float) -> str:
    d = "M 0,-108 L 36,-58 L 15,-62 L 15,62 L 36,58 L 0,108 L -36,58 L -15,62 L -15,-62 L -36,-58 Z"
    return f'''<g filter="url(#drop)">
      <g transform="translate(128,128) rotate({angle})">
        <path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="16" stroke-linejoin="round"/>
        <path d="{d}" fill="url(#bodyGrad)" stroke="#162040" stroke-width="8" stroke-linejoin="round"/>
        <polygon points="0,-96 -26,-56 -11,-59 -11,59 -26,56 0,96" fill="#4264A2" opacity="0.58"/>
        <line x1="0" y1="-82" x2="0" y2="82" stroke="url(#gold)" stroke-width="7" stroke-linecap="round"/>
        <path d="M -20,-60 L 0,-90 L 20,-60 M -20,60 L 0,90 L 20,60" fill="none" stroke="url(#gold)" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>
        {sapphire_gem(0, 0, 26, rot=-angle, sw=3.2, glow=True)}
      </g>
    </g>'''


def svg_13_move() -> str:
    arms = []
    for a in (0, 90, 180, 270):
        arms.append(f'''<g transform="translate(128,128) rotate({a})">
          <path d="M 0,-108 L 32,-64 L 13,-67 L 13,-24 L -13,-24 L -13,-67 L -32,-64 Z" fill="none" stroke="#FFFFFF" stroke-width="15" stroke-linejoin="round"/>
          <path d="M 0,-108 L 32,-64 L 13,-67 L 13,-24 L -13,-24 L -13,-67 L -32,-64 Z" fill="url(#bodyGrad)" stroke="#162040" stroke-width="7.5" stroke-linejoin="round"/>
          <path d="M -18,-66 L 0,-92 L 18,-66" fill="none" stroke="url(#gold)" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>
          <line x1="0" y1="-86" x2="0" y2="-32" stroke="url(#gold)" stroke-width="5" stroke-linecap="round"/>
        </g>''')
    return f'<g filter="url(#drop)">{"".join(arms)}{sapphire_gem(128, 128, 30, 0, 3.5, True)}</g>'


def svg_14_alternate() -> str:
    d = "M 128,16 L 194,132 L 152,124 L 152,216 L 128,234 L 104,216 L 104,124 L 62,132 Z"
    return f'''<g filter="url(#drop)">
      {whale_fin_pair(128, 182, scale=1.35, rot=180)}
      <path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="17" stroke-linejoin="round"/>
      <path d="{d}" fill="url(#bodyGrad)" stroke="#162040" stroke-width="8.5" stroke-linejoin="round"/>
      <polygon points="128,28 128,224 110,210 110,118 74,124" fill="#4264A2" opacity="0.62"/>
      <path d="M 128,34 L 180,124 L 144,117 L 144,210 L 128,222 L 112,210 L 112,117 L 76,124 Z" fill="none" stroke="url(#gold)" stroke-width="5.5" stroke-linejoin="round"/>
      {sapphire_gem(128, 124, 26, 0, 3.2, True)}
    </g>'''


def glove_hand_base() -> str:
    hp = ("M 50,112 L 50,32 Q 50,16 64,16 Q 78,16 78,32 L 78,86 "
          "Q 90,74 102,84 Q 108,88 108,96 Q 120,84 134,94 Q 140,99 140,108 "
          "Q 152,98 164,110 Q 170,118 166,136 L 158,172 Q 150,192 128,196 "
          "L 74,196 Q 52,190 36,158 L 20,128 Q 14,114 26,108 Q 38,104 48,120 Z")
    return f'''
      <path d="{hp}" fill="none" stroke="#FFFFFF" stroke-width="15" stroke-linejoin="round" stroke-linecap="round"/>
      <path d="{hp}" fill="url(#gloveGrad)" stroke="#162040" stroke-width="7.5" stroke-linejoin="round" stroke-linecap="round"/>
      <path d="M 78,94 L 78,118 M 108,100 L 108,124 M 138,112 L 136,132" stroke="#7A9ED0" stroke-width="4" stroke-linecap="round"/>
      <path d="M 64,138 Q 98,130 132,144" fill="none" stroke="#AECBE8" stroke-width="3.5" stroke-linecap="round"/>
      <path d="M 62,188 L 152,188 L 158,218 Q 108,232 56,218 Z" fill="url(#bodyGrad)" stroke="#FFFFFF" stroke-width="10" stroke-linejoin="round"/>
      <path d="M 62,188 L 152,188 L 158,218 Q 108,232 56,218 Z" fill="url(#bodyGrad)" stroke="#162040" stroke-width="6" stroke-linejoin="round"/>
      <path d="M 62,193 Q 108,204 152,193" fill="none" stroke="url(#gold)" stroke-width="5.5" stroke-linecap="round"/>
      <path d="M 60,213 Q 108,225 154,213" fill="none" stroke="url(#gold)" stroke-width="4" stroke-linecap="round"/>
      {sparkle_svg(108, 204, 11, fill="#B8F0FF", stroke="#162040", sw=2.2)}
    '''


def svg_15_link(frame: int, total: int = 10) -> str:
    t = frame / total
    w = math.sin(t * 2 * math.pi)
    sc = 0.88 + 0.24 * w
    return f'''<g filter="url(#drop)">
      <g transform="translate(26,38) rotate({w*14:.2f}) scale({sc:.3f})">{sapphire_gem(0, 0, 19, 0, 2.8, True)}</g>
      {droplet_svg(100, 30, 8.5*sc, fill="#A6F0FF", stroke="#162040", sw=2.2)}
      <g transform="translate(158,196) rotate({w*17 - 30:.2f})">
        <image href="{ASSETS['tail']}" x="-8" y="-86" width="118" height="118" preserveAspectRatio="xMidYMid meet"/>
      </g>
      {glove_hand_base()}
      <g transform="translate(166,188)">
        <g transform="rotate({w*6:.2f})">
          <path d="M -8,8 Q -24,30 -32,48 L -14,42 L -2,16 Z" fill="url(#bodyGrad)" stroke="#FFFFFF" stroke-width="6" stroke-linejoin="round"/>
          <path d="M -8,8 Q -24,30 -32,48 L -14,42 L -2,16 Z" fill="url(#bodyGrad)" stroke="#162040" stroke-width="3.2" stroke-linejoin="round"/>
          <path d="M 8,8 Q 28,28 38,46 L 20,40 L 4,14 Z" fill="url(#bodyGrad)" stroke="#FFFFFF" stroke-width="6" stroke-linejoin="round"/>
          <path d="M 8,8 Q 28,28 38,46 L 20,40 L 4,14 Z" fill="url(#bodyGrad)" stroke="#162040" stroke-width="3.2" stroke-linejoin="round"/>
        </g>
        <path d="M 0,0 C -18,-22 -48,-18 -46,2 C -44,20 -16,18 0,4 Z" fill="url(#bodyGrad)" stroke="#FFFFFF" stroke-width="7" stroke-linejoin="round"/>
        <path d="M 0,0 C -18,-22 -48,-18 -46,2 C -44,20 -16,18 0,4 Z" fill="url(#bodyGrad)" stroke="#162040" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M 0,0 C 18,-22 48,-18 46,2 C 44,20 16,18 0,4 Z" fill="url(#bodyGrad)" stroke="#FFFFFF" stroke-width="7" stroke-linejoin="round"/>
        <path d="M 0,0 C 18,-22 48,-18 46,2 C 44,20 16,18 0,4 Z" fill="url(#bodyGrad)" stroke="#162040" stroke-width="3.5" stroke-linejoin="round"/>
        <g transform="scale({0.92 + 0.16*math.sin(t*2*math.pi+1.57):.3f})">{sapphire_gem(0, 2, 22, 0, 3.0, True)}</g>
      </g>
    </g>'''


def svg_16_pin() -> str:
    pd = "M 184,116 C 154,116 132,138 132,166 C 132,202 184,238 184,238 C 184,238 236,202 236,166 C 236,138 214,116 184,116 Z"
    pi = "M 184,124 C 159,124 140,142 140,166 C 140,196 184,228 184,228 C 184,228 228,196 228,166 C 228,142 209,124 184,124 Z"
    return f'''<g filter="url(#drop)">
      {droplet_svg(100, 30, 8.5, fill="#A6F0FF", stroke="#162040", sw=2.2)}
      {glove_hand_base()}
      <path d="{pd}" fill="none" stroke="#FFFFFF" stroke-width="15" stroke-linejoin="round"/>
      <path d="{pd}" fill="url(#bodyGrad)" stroke="#162040" stroke-width="7.5" stroke-linejoin="round"/>
      <path d="{pi}" fill="none" stroke="url(#gold)" stroke-width="4.5" stroke-linejoin="round"/>
      <circle cx="184" cy="164" r="29" fill="#182952" stroke="url(#gold)" stroke-width="4.5"/>
      {sapphire_gem(184, 164, 21, 0, 2.8, True)}
    </g>'''


def svg_17_person() -> str:
    return f'''<g filter="url(#drop)">
      {droplet_svg(100, 30, 8.5, fill="#A6F0FF", stroke="#162040", sw=2.2)}
      {glove_hand_base()}
      {whale_fin_pair(184, 134, scale=0.82)}
      <circle cx="184" cy="182" r="54" fill="#FFFFFF"/>
      <circle cx="184" cy="182" r="50" fill="url(#bodyLight)" stroke="#162040" stroke-width="5.5"/>
      <g clip-path="url(#clipPerson)">
        <image href="{ASSETS['busy_happy_idle']}" x="131" y="130" width="106" height="106" preserveAspectRatio="xMidYMid meet"/>
      </g>
      <circle cx="184" cy="182" r="46" fill="none" stroke="url(#gold)" stroke-width="6"/>
      <circle cx="184" cy="182" r="50" fill="none" stroke="#162040" stroke-width="3.2"/>
    </g>'''


def render_svg_batch(svg_contents: List[str], batch_name: str, cols_pairs: int = 4, theme: str = "ocean") -> List[Image.Image]:
    n = len(svg_contents)
    rows = math.ceil(n / cols_pairs)
    tw, th = cols_pairs * 2 * CELL, rows * CELL
    defs = SEAFOAM_DEFS if theme == "seafoam" else OCEAN_DEFS
    cells = []
    for raw in svg_contents:
        inner = apply_seafoam(raw) if theme == "seafoam" else raw
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{CELL}" height="{CELL}" viewBox="0 0 {CELL} {CELL}">{defs}{inner}</svg>'
        cells.append(f'<div class="c w">{svg}</div><div class="c b">{svg}</div>')
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      html,body{{margin:0;padding:0;width:{tw}px;height:{th}px;overflow:hidden;background:#0f0}}
      .g{{display:grid;grid-template-columns:repeat({cols_pairs*2},{CELL}px);grid-auto-rows:{CELL}px;width:{tw}px;height:{th}px}}
      .c{{width:{CELL}px;height:{CELL}px;overflow:hidden}}.w{{background:#fff}}.b{{background:#000}}svg{{display:block;width:{CELL}px;height:{CELL}px}}
    </style></head><body><div class="g">{''.join(cells)}</div></body></html>"""
    tmp = os.path.join(ROOT, "build", f"_tmp_{batch_name}")
    os.makedirs(tmp, exist_ok=True)
    hp, pp = os.path.join(tmp, "s.html"), os.path.join(tmp, "s.png")
    if os.path.exists(pp): os.remove(pp)
    with open(hp, "w", encoding="utf-8") as f: f.write(html)
    print(f"Rendering '{batch_name}': {n} frames -> {tw}x{th}px ...")
    res = subprocess.run([CHROME_PATH, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", f"--window-size={tw},{th}", f"--screenshot={pp}", f"file:///{hp.replace(os.sep, '/')}"], capture_output=True, text=True, timeout=120)
    last, stable = -1, 0
    for _ in range(120):
        if os.path.exists(pp):
            sz = os.path.getsize(pp)
            if sz > 0 and sz == last:
                stable += 1
                if stable >= 2: break
            else: stable = 0
            last = sz
        time.sleep(0.25)
    if res.returncode != 0 or not os.path.exists(pp):
        raise RuntimeError(f"Chrome failed on {batch_name}")
    arr = np.array(Image.open(pp).convert("RGB"), dtype=np.float32)
    out = []
    for i in range(n):
        r, c = divmod(i, cols_pairs)
        cw = arr[r*CELL:(r+1)*CELL, c*2*CELL:(c*2+1)*CELL]
        cb = arr[r*CELL:(r+1)*CELL, (c*2+1)*CELL:(c*2+2)*CELL]
        a = np.clip(1.0 - np.mean(cw - cb, axis=2) / 255.0, 0.0, 1.0)
        rgb = np.zeros_like(cb)
        m = a > 1e-3
        for ch in range(3):
            rgb[:, :, ch] = np.where(m, cb[:, :, ch] / np.maximum(a, 1e-3), 0.0)
        rgba = np.zeros((CELL, CELL, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.round(np.clip(rgb, 0, 255)).astype(np.uint8)
        rgba[:, :, 3] = np.round(a * 255).astype(np.uint8)
        out.append(Image.fromarray(rgba, mode="RGBA"))
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def downsample(img: Image.Image, sizes: List[int]) -> Dict[int, Image.Image]:
    arr = np.array(img, dtype=np.float32)
    a = arr[:, :, 3:4] / 255.0
    prem = Image.fromarray(np.clip(np.concatenate([arr[:, :, :3] * a, arr[:, :, 3:4]], axis=2), 0, 255).astype(np.uint8), mode="RGBA")
    out = {}
    for sz in sizes:
        ra = np.array(prem.resize((sz, sz), Image.Resampling.LANCZOS), dtype=np.float32)
        raf = ra[:, :, 3:4] / 255.0
        rgb = np.where(raf > 1e-3, ra[:, :, :3] / np.maximum(raf, 1e-3), 0.0)
        out[sz] = Image.fromarray(np.concatenate([np.clip(rgb, 0, 255), np.clip(ra[:, :, 3:4], 0, 255)], axis=2).astype(np.uint8), mode="RGBA")
    return out


def hs(hx64: int, hy64: int, sizes: List[int]) -> Dict[int, Tuple[int, int]]:
    return {sz: (round(hx64 * sz / 64.0), round(hy64 * sz / 64.0)) for sz in sizes}


def generate_preset(pname: str, theme: str, scale: float, subdir: str, export_web: bool) -> None:
    out_dir = os.path.join(ROOT, subdir)
    os.makedirs(out_dir, exist_ok=True)
    pdir = os.path.join(ROOT, "build", "frames_preview_seafoam" if theme == "seafoam" else "frames_preview")
    wdir = os.path.join(ROOT, "docs", "web_cursors_seafoam" if theme == "seafoam" else "web_cursors")
    if export_web:
        os.makedirs(pdir, exist_ok=True)
        os.makedirs(wdir, exist_ok=True)
    print(f"\n=== Preset '{pname}' ({theme}, scale={scale}) -> {subdir}/ ===")

    sdefs = [
        ("01_normal", 4, 4, svg_01_normal()), ("02_help", 4, 4, svg_02_help()),
        ("05_precision", 32, 32, svg_05_precision()), ("06_text", 32, 32, svg_06_text()),
        ("07_handwriting", 6, 58, svg_07_handwriting()), ("08_unavailable", 32, 32, svg_08_unavailable()),
        ("09_size_ns", 32, 32, double_arrow_svg(0)), ("10_size_we", 32, 32, double_arrow_svg(90)),
        ("11_size_nwse", 32, 32, double_arrow_svg(-45)), ("12_size_nesw", 32, 32, double_arrow_svg(45)),
        ("13_move", 32, 32, svg_13_move()), ("14_alternate", 32, 4, svg_14_alternate()),
        ("16_pin", 16, 4, svg_16_pin()), ("17_person", 16, 4, svg_17_person()),
    ]
    for (nm, hx, hy, _), im in zip(sdefs, render_svg_batch([scale_about(d[3], d[1], d[2], scale) for d in sdefs], f"{pname}_static", 4, theme)):
        mr = downsample(im, SIZES_CUR)
        if export_web:
            im.save(os.path.join(pdir, f"{nm}.png"))
            mr[48].save(os.path.join(wdir, f"{nm}.png"))
        write_cur(os.path.join(out_dir, f"{nm}.cur"), mr, hs(hx, hy, SIZES_CUR))

    anis = [
        ("01_normal_breathe", 8, 4, [140, 4, 4, 4, 4, 4, 4, 4], 4, 4, svg_01_normal_breathe, 4),
        ("03_working", 12, 4, None, 4, 4, svg_03_working, 4),
        ("04_busy", 16, 4, None, 32, 32, svg_04_busy, 4),
        ("15_link", 10, 5, None, 16, 4, svg_15_link, 5),
    ]
    for stem, nfr, jif, rates, hx, hy, fn, cp in anis:
        imgs = render_svg_batch([scale_about(fn(i, nfr), hx, hy, scale) for i in range(nfr)], f"{pname}_{stem}", cp, theme)
        frames = []
        for i, im in enumerate(imgs):
            mr = downsample(im, SIZES_ANI)
            if export_web:
                im.save(os.path.join(pdir, f"{stem}_f{i:02d}.png"))
                mr[48].save(os.path.join(wdir, f"{stem}_f{i:02d}.png"))
            frames.append(encode_cur_bytes(mr, hs(hx, hy, SIZES_ANI)))
        write_ani(os.path.join(out_dir, f"{stem}.ani"), frames, jiffies=jif, rates=rates, title=f"DeepSeek {stem}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="all", choices=list(PRESETS.keys()) + ["all"])
    args = ap.parse_args()
    keys = list(PRESETS.keys()) if args.preset == "all" else [args.preset]
    for k in keys:
        th, sc, sd = PRESETS[k]
        generate_preset(k, th, sc, sd, export_web=(k in ("standard", "seafoam")))
    print("\nALL 108 DEEPSEEK WHALE CURSORS GENERATED!")


if __name__ == "__main__":
    main()
