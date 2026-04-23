"""
Mechanical OpenSCAD Copilot â€” app.py
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
â€¢ Static local RAG â€” 20 curated mechanical-engineering reference docs, semantically chunked
â€¢ Semantic chunking with overlap and percentile-based breakpoints
â€¢ Full official OpenSCAD cheatsheet v2021.01 + spatial reasoning in every system prompt
â€¢ Chat-native refinement via proper messages-array API (Ollama /api/chat + OpenAI chat.completions)
â€¢ Nomic embed v1 / v1.5 / v2-moe support with correct task-prefix routing
â€¢ Automatic TF-IDF fallback when dense embeddings are unavailable
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  PATHS & ENV
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
BASE_DIR     = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
DOCS_DIR     = BASE_DIR / "docs"
DOCS_DIR.mkdir(exist_ok=True)
ACCEPTED_HISTORY_PATH = BASE_DIR / "accepted_history.jsonl"

# â”€â”€ Generation models â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
OPENAI_DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.2")
OPENAI_MODELS = [
    s.strip()
    for s in os.getenv("OPENAI_MODELS", "gpt-5,gpt-5.2,gpt-4.1-mini,gpt-5-mini").split(",")
    if s.strip()
]
OLLAMA_BASE_URL             = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_GENERATE_TIMEOUT_SEC = int(os.getenv("OLLAMA_GENERATE_TIMEOUT_SEC", "900"))
OLLAMA_MAX_TOKENS           = int(os.getenv("OLLAMA_MAX_TOKENS", "1200"))
OLLAMA_NUM_CTX              = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
MAX_REPAIR_ATTEMPTS         = int(os.getenv("MAX_REPAIR_ATTEMPTS", "2"))
OLLAMA_DISABLED_MODELS = {
    s.strip()
    for s in os.getenv("OLLAMA_DISABLED_MODELS", "qwen3:8b").split(",")
    if s.strip()
}
OLLAMA_CHAT_MODELS = [
    s.strip()
    for s in os.getenv(
        "OLLAMA_CHAT_MODELS",
        "qwen2.5-coder:7b,qwen3:8b,codellama:latest,mistral:7b-instruct",
    ).split(",")
    if s.strip() and s.strip() not in OLLAMA_DISABLED_MODELS
]
PREFERRED_OLLAMA_MODELS = [
    "qwen2.5-coder:7b", "mistral:7b-instruct", "codellama:latest",
]

# â”€â”€ Embedding â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# EMBEDDING_BACKEND choices:
#   "auto"   â†’ sentence-transformers (all-MiniLM-L6-v2 or SENTENCE_MODEL_NAME), runs in-process
#   "ollama" â†’ nomic via Ollama /api/embed
#   "tfidf"  â†’ keyword fallback, no neural model needed
EMBEDDING_BACKEND   = os.getenv("EMBEDDING_BACKEND", "auto").strip().lower()
SENTENCE_MODEL_NAME = os.getenv("SENTENCE_MODEL_NAME", "all-MiniLM-L6-v2")

# Ollama embedding model â€” recommended progression:
#   nomic-embed-text:latest  (v1, no prefix, 274 MB)
#   nomic-embed-text:v1.5    (better quality, needs prefix, 274 MB)  â†گ recommended
#   nomic-embed-text-v2-moe  (best quality, needs prefix, 1.9 GB)
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")

# NOMIC_USE_PREFIX â€” required for v1.5 and v2-moe; NOT for v1 (latest)
#   nomic-embed-text:latest  â†’  NOMIC_USE_PREFIX=false  (default)
#   nomic-embed-text:v1.5    â†’  NOMIC_USE_PREFIX=true
#   nomic-embed-text-v2-moe  â†’  NOMIC_USE_PREFIX=true
NOMIC_USE_PREFIX = os.getenv("NOMIC_USE_PREFIX", "false").lower() == "true"

# â”€â”€ Semantic chunking â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# CHUNK_BREAKPOINT_PERCENTILE: 60â€“95; lower = more, smaller chunks
#   80 means "split where inter-sentence similarity is in the bottom 20%"
# CHUNK_OVERLAP_SENTENCES: sentences carried forward from previous chunk
# CHUNK_MIN_SENTENCES: minimum sentences per chunk before it can close
# CHUNK_MAX_CHARS: hard ceiling â€” force-split regardless of semantics
CHUNK_BREAKPOINT_PERCENTILE = int(os.getenv("CHUNK_BREAKPOINT_PERCENTILE", "80"))
CHUNK_OVERLAP_SENTENCES     = int(os.getenv("CHUNK_OVERLAP_SENTENCES",     "3"))
CHUNK_MIN_SENTENCES         = int(os.getenv("CHUNK_MIN_SENTENCES",         "4"))
CHUNK_MAX_CHARS             = int(os.getenv("CHUNK_MAX_CHARS",             "900"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
log = logging.getLogger("openscad-copilot")

app = FastAPI(title="Mechanical OpenSCAD Copilot")

# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  SYSTEM PROMPT  (injected on every API call as first system message)
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
OPENSCAD_CHEATSHEET = """
â•”â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
  OFFICIAL OPENSCAD CHEATSHEET  v2021.01
  Source: https://openscad.org/cheatsheet/
  Use ONLY these constructs. Nothing else.
â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•—

â”€â”€ SYNTAX â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  var = value;
  var = cond ? value_if_true : value_if_false;
  var = function (x) x + x;
  module name(â€¦) { â€¦ }   name();
  function name(â€¦) = â€¦   name();
  include <â€¦.scad>
  use <â€¦.scad>

â”€â”€ CONSTANTS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  undef          undefined value
  PI             ~3.14159

â”€â”€ OPERATORS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  n + m   addition          n - m   subtraction
  n * m   multiplication    n / m   division
  n % m   modulo            n ^ m   exponentiation
  n < m   less than         n <= m  less or equal
  b == c  equal             b != c  not equal
  n >= m  greater or equal  n > m   greater than
  b && c  logical and       b || c  logical or
  !b      negation

â”€â”€ SPECIAL VARIABLES â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  $fa        minimum angle
  $fs        minimum size
  $fn        number of segments    â†گ always set $fn=96 or higher
  $t         animation step
  $vpr       viewport rotation angles in degrees
  $vpt       viewport translation
  $vpd       viewport camera distance
  $vpf       viewport camera field of view
  $children  number of module children
  $preview   true in F5 preview, false for F6

â”€â”€ MODIFIER CHARACTERS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  *   disable
  !   show only
  #   highlight / debug
  %   transparent / background

â”€â”€ 2D â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  circle(radius | d=diameter)
  square(size, center)
  square([width,height], center)
  polygon([points])
  polygon([points], [paths])
  text(text, size, font, direction, language, script, halign, valign, spacing)
  import("â€¦.dxf|svg", convexity)
  projection(cut)

â”€â”€ 3D â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  sphere(radius | d=diameter)
  cube(size, center)
  cube([width,depth,height], center)
  cylinder(h, r|d, center)
  cylinder(h, r1|d1, r2|d2, center)
  polyhedron(points, faces, convexity)
  import("â€¦.stl|off|amf|3mf", convexity)
  linear_extrude(height, center, convexity, twist, slices)
  rotate_extrude(angle, convexity)
  surface(file="â€¦.dat|png", center, convexity)

â”€â”€ TRANSFORMATIONS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  translate([x,y,z])
  rotate([x,y,z])
  rotate(a, [x,y,z])
  scale([x,y,z])
  resize([x,y,z], auto, convexity)
  mirror([x,y,z])
  multmatrix(m)
  color("colorname", alpha)
  color("#rgb | #rgba | #rrggbb | #rrggbbaa")
  color([r,g,b,a])
  offset(r|delta, chamfer)
  hull()
  minkowski(convexity)

â”€â”€ LISTS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  list = [â€¦, â€¦, â€¦];
  var  = list[2];
  var  = list.z;

â”€â”€ BOOLEAN OPERATIONS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  union()
  difference()
  intersection()

â”€â”€ LIST COMPREHENSIONS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  [ for (i = range|list) i ]
  [ for (init;condition;next) i ]
  [ each i ]
  [ for (i = â€¦) if (condition(i)) i ]
  [ for (i = â€¦) if (condition(i)) x else y ]
  [ for (i = â€¦) let (assignments) a ]

â”€â”€ FLOW CONTROL â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  for (i = [start:end])       { â€¦ }
  for (i = [start:step:end])  { â€¦ }
  for (i = [â€¦,â€¦,â€¦])           { â€¦ }
  for (i = â€¦, j = â€¦, â€¦)       { â€¦ }
  intersection_for(i = [start:end])      { â€¦ }
  intersection_for(i = [start:step:end]) { â€¦ }
  intersection_for(i = [â€¦,â€¦,â€¦])          { â€¦ }
  if (â€¦)  { â€¦ }
  let (â€¦) { â€¦ }

â”€â”€ TYPE TEST FUNCTIONS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  is_undef  is_bool  is_num  is_string  is_list  is_function

â”€â”€ OTHER â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  echo(â€¦)   render(convexity)   children([idx])   assert(condition, message)

â”€â”€ FUNCTIONS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  concat  lookup  str  chr  ord  search  version  version_num  parent_module(idx)

â”€â”€ MATHEMATICAL FUNCTIONS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  abs  sign  sin  cos  tan  acos  asin  atan  atan2
  floor  round  ceil  ln  len  let  log  pow  sqrt  exp  rands  min  max  norm  cross

â• â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
  FORBIDDEN â€” NEVER EMIT ANY OF THESE
â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•£
  âœ— Markdown fences  (``` or ```openscad)
  âœ— Natural-language prose before or after the code
  âœ— Undefined variables
  âœ— Partial snippets or diffs â€” always return the COMPLETE .scad file
  âœ— MCAD, dotSCAD, or any other 3rd-party library calls
â•ڑâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•‌
"""

SPATIAL_REASONING = """
â•”â•گâ•گ SPATIAL REASONING GUIDE â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•—
COORDINATE SYSTEM
  X â†’ right   Y â†’ forward/depth   Z â†’ up
  center=false â†’ positive octant;  center=true â†’ straddles origin

DESIGN WORKFLOW
  1. Identify PRIMARY AXIS (shaft axis, screw axis, motion axis)
  2. Lay out BOUNDING BOX of finished part
  3. Place REFERENCE FEATURES first (bore, base plate, shaft seat)
  4. Add SECONDARY FEATURES (mounting holes, fillets, chamfers)
  5. Verify SYMMETRY â€” use mirror() rather than duplicating geometry

CLEARANCE & FIT RULES
  Clearance bore     shaft_d + 0.3â€¦0.5 mm   (loose sliding fit)
  Press fit bore     shaft_d âˆ’ 0.05â€¦0.1 mm
  Nut trap           nut_flat + 0.2 mm; depth = nut_h + 0.2 mm
  Bolt through-hole  bolt_d + 0.4â€¦0.8 mm
  Countersink        top_d = head_d + 0.5 mm; 90آ° half-angle
  Thread minor dia   nominal âˆ’ 1.08 أ— pitch  (ISO metric)

FDM MINIMUM WALLS
  Decorative   1.2 mm   Structural 3â€“8 mm
  Bearing seat â‰¥ (bearing_OD âˆ’ bore_d)/2 + 3 mm
  Bolt edge    â‰¥ 1.5 أ— bolt_d from hole centre to part edge

POSITIONING PATTERNS
  Circular array  for(i=[0:n-1]) rotate([0,0,360*i/n]) translate([r,0,0]) â€¦
  Slot            hull() { translate([-L/2,0,0]) circle(d=d); translate([L/2,0,0]) circle(d=d); }
  Mirror          mirror([1,0,0]) { â€¦ }
â•ڑâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•‌
"""

DESIGN_INTENT_GUIDE = """
â•”â•گâ•گ DESIGN INTENT UNDERSTANDING â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•—
Infer part archetype before writing a single line of code:

  pillow block / bearing housing â†’ bore (shaft+clearance), bearing seat, base, 2â€“4 bolt holes
  shaft coupler                  â†’ two coaxial bores, clamp slit, radial clamping screws
  L-bracket / angle bracket      â†’ two orthogonal plates, through-holes or slots
  motor mount / flanged mount    â†’ circular bolt pattern, shaft clearance, back-plate
  lead-screw nut carriage        â†’ nut pocket (tight), rod bores, attachment holes
  spur / helical gear            â†’ involute teeth, bore, hub boss, keyway or D-flat
  linear slide carriage          â†’ rod bores أ—2, anti-rotation feature, mounting holes
  gearbox housing                â†’ bearing seats on parallel axes, split line, access cover
  enclosure / project box        â†’ wall, lid lip, standoff pillars, cutouts for connectors
  servo bracket                  â†’ body recess + tab holes (NEMA or servo spec), clearances

REFINEMENT BEHAVIOUR
  â€¢ If history already contains code: apply ONLY the stated change.
  â€¢ Preserve ALL parameter names and module structure unless explicitly asked to change.
  â€¢ Return the COMPLETE updated .scad file â€” never a diff or partial snippet.
  â€¢ Vague size requests ("make it bigger/stronger"): apply آ±20% delta, comment the change.
â•ڑâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•‌
"""

OUTPUT_RULES = """
â•”â•گâ•گ OUTPUT RULES â€” NON-NEGOTIABLE â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•—
1. RAW OpenSCAD source ONLY â€” no text before the first token of code.
2. Never wrap output in markdown fences (```), and never emit labels like openscad/scss.
3. Zero prose â€” no intro, no explanation, no closing remark.
4. All editable dimensions â†’ named variables at the very top of the file.
5. One primary module, instantiated exactly once at the end of the file.
6. Millimetres throughout; choose realistic mechanical defaults.
7. $fn = 96 (or higher) for every circle and cylinder.
8. Use ONLY constructs from the OPENSCAD CHEATSHEET above.
9. Use PI constant ONLY â€” never use pi.
10. Do not reuse the same identifier for both a numeric parameter and geometry.
11. End every assignment with a semicolon.
12. Build final geometry with explicit union() and/or difference(); holes, bores, slots, and set-screw cuts must be subtractive.
13. If the previous attempt is incomplete, truncated, or invalid, regenerate the entire file from scratch before returning.
14. For gears, pulleys, sprockets, and other circular pitch-driven parts, derive teeth/grooves from pitch diameter or pitch radius â€” never from bore radius.
15. Never stop mid-file. Ensure braces, parentheses, and module blocks are fully closed.
â•ڑâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•‌
"""

SYSTEM_PROMPT = "\n".join([
    "You are a senior mechanical-design copilot embedded inside a parametric CAD tool.",
    "Your sole purpose is to generate valid, production-quality parametric OpenSCAD code.",
    "",
    OPENSCAD_CHEATSHEET,
    SPATIAL_REASONING,
    DESIGN_INTENT_GUIDE,
    OUTPUT_RULES,
])


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  PYDANTIC MODELS
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    prompt: str
    provider: Literal["ollama", "openai"] = "ollama"
    model: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=1.2)
    top_k: int = Field(default=4, ge=1, le=8)
    selected_doc_ids: list[str] = Field(default_factory=list)
    allow_fallback: bool = True
    history: list[ChatMessage] = Field(default_factory=list)


class AcceptRequest(BaseModel):
    prompt: str
    code: str
    provider: str | None = None
    model: str | None = None
    selected_doc_ids: list[str] = Field(default_factory=list)


class Document(BaseModel):
    id: str
    title: str
    text: str
    source: str = "local"


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  DOCUMENT LOADING
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
def _raw_documents() -> list[Document]:
    """Load every .txt from docs/ and one level of sub-directories."""
    paths = sorted(DOCS_DIR.glob("*.txt")) + sorted(DOCS_DIR.glob("*/*.txt"))
    seen: set[str] = set()
    docs: list[Document] = []
    for path in paths:
        if path.stem in seen:
            continue
        seen.add(path.stem)
        docs.append(Document(
            id=path.stem,
            title=path.stem.replace("_", " ").title(),
            text=path.read_text(encoding="utf-8").strip(),
            source="local",
        ))
    return docs


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  EMBEDDING FUNCTIONS
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
@lru_cache(maxsize=1)
def _get_sentence_transformer():
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers is not installed.")
    return SentenceTransformer(SENTENCE_MODEL_NAME, local_files_only=True)


def _embed_texts_local(texts: list[str]) -> np.ndarray:
    return _get_sentence_transformer().encode(
        texts, convert_to_numpy=True, show_progress_bar=False, batch_size=64,
    )


def _embed_texts_ollama(texts: list[str], is_query: bool = False) -> np.ndarray:
    """
    Embed via Ollama. Applies task-prefix when NOMIC_USE_PREFIX=true:
      is_query=True  â†’ "search_query: "    (user prompt at retrieval)
      is_query=False â†’ "search_document: " (chunks at index time)
    Required for nomic v1.5 and v2-moe. Must be OFF for nomic v1.
    """
    if NOMIC_USE_PREFIX:
        prefix = "search_query: " if is_query else "search_document: "
        texts = [prefix + t for t in texts]

    vectors = []
    for text in texts:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": OLLAMA_EMBED_MODEL, "input": text},
            timeout=60,
        )
        if r.status_code == 404:          # older Ollama API
            r = requests.post(
                f"{OLLAMA_BASE_URL}/api/embeddings",
                json={"model": OLLAMA_EMBED_MODEL, "prompt": text},
                timeout=60,
            )
        r.raise_for_status()
        payload = r.json()
        vec = payload.get("embeddings") or payload.get("embedding")
        if isinstance(vec, list) and vec and isinstance(vec[0], list):
            vec = vec[0]
        if not vec:
            raise RuntimeError("Ollama returned an empty embedding.")
        vectors.append(vec)
    return np.array(vectors, dtype=np.float32)


def _embed_texts(texts: list[str], is_query: bool = False) -> np.ndarray:
    """Route to configured embedding backend."""
    if not texts:
        return np.array([])
    if EMBEDDING_BACKEND == "ollama":
        return _embed_texts_ollama(texts, is_query=is_query)
    return _embed_texts_local(texts)


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  SEMANTIC CHUNKER
#  Steps:
#  1. Split each document into atomic sentences (line/code-aware).
#  2. Embed every sentence with the retrieval model.
#  3. Compute cosine similarity between adjacent sentence pairs.
#  4. Percentile-based breakpoints: split where similarity < threshold.
#     Threshold = (100 - CHUNK_BREAKPOINT_PERCENTILE)th percentile.
#  5. Merge groups that are too short; force-split groups that are too long.
#  6. Add overlap: prepend last N sentences of chunk[i-1] to chunk[i].
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
def _split_sentences(text: str) -> list[str]:
    """Line-aware splitter for structured technical reference docs."""
    sentences: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) < 4:
            continue
        is_structured = (
            stripped.startswith(("//", "module ", "function ", "difference",
                                  "union", "translate", "rotate", "cylinder",
                                  "cube", "sphere", "for(", "for (", "hull",
                                  "linear_extrude", "rotate_extrude", "mirror",
                                  "color(", "import(", "polyhedron", "polygon",
                                  "text(", "surface(", "render(", "echo("))
            or re.match(r"^\s+\w", line)
            or re.match(r"^[â”€â•گ\-\*]+$", stripped)
            or re.match(r"^\d+[\.\)]\s", stripped)
            or re.match(r"^[A-Z_]{3,}[ :]", stripped)
            or "=" in stripped[:30]
            or stripped.startswith(("-", "â€¢", "آ·", "*", ">"))
        )
        if is_structured:
            sentences.append(stripped)
        else:
            for part in re.split(r"(?<=[.;])[ \t]+(?=[A-Z])", stripped):
                part = part.strip()
                if len(part) >= 8:
                    sentences.append(part)
    return sentences


def _semantic_chunks(doc: Document) -> list[Document]:
    sentences = _split_sentences(doc.text)
    n = len(sentences)

    if n <= CHUNK_MIN_SENTENCES * 2:
        return [doc]

    # Embed all sentences
    try:
        vecs = _embed_texts(sentences)
    except Exception as exc:
        log.warning("Chunker embed failed for %s (%s) â€” keeping whole doc.", doc.id, exc)
        return [doc]

    # Adjacent similarity
    sims = [
        float(cosine_similarity(vecs[i].reshape(1, -1), vecs[i + 1].reshape(1, -1))[0][0])
        for i in range(n - 1)
    ]

    # Percentile breakpoints
    threshold = float(np.percentile(sims, 100 - CHUNK_BREAKPOINT_PERCENTILE))
    breakpoints = {i + 1 for i, s in enumerate(sims) if s < threshold}

    # Build raw groups
    boundaries = sorted([0] + list(breakpoints) + [n])
    raw_groups = [sentences[s:e] for s, e in zip(boundaries[:-1], boundaries[1:]) if sentences[s:e]]

    # Merge short groups
    merged: list[list[str]] = []
    for g in raw_groups:
        if merged and len(merged[-1]) < CHUNK_MIN_SENTENCES:
            merged[-1].extend(g)
        else:
            merged.append(list(g))

    # Force-split oversized groups
    final: list[list[str]] = []
    for group in merged:
        buf: list[str] = []
        chars = 0
        for sent in group:
            if buf and chars + len(sent) + 1 > CHUNK_MAX_CHARS and len(buf) >= CHUNK_MIN_SENTENCES:
                final.append(buf)
                buf, chars = [], 0
            buf.append(sent)
            chars += len(sent) + 1
        if buf:
            final.append(buf)

    # Add overlap and wrap as Documents
    if len(final) <= 1:
        return [doc]

    chunks: list[Document] = []
    for idx, group in enumerate(final):
        if idx > 0 and CHUNK_OVERLAP_SENTENCES > 0:
            group = final[idx - 1][-CHUNK_OVERLAP_SENTENCES:] + group
        chunks.append(Document(
            id=f"{doc.id}__chunk{idx:03d}",
            title=f"{doc.title} (آ§{idx + 1}/{len(final)})",
            text="\n".join(group),
            source=doc.source,
        ))
    return chunks


def build_chunks(raw_docs: list[Document]) -> list[Document]:
    log.info("File-level RAG enabled: %d docs, 0 semantic chunks.", len(raw_docs))
    return raw_docs


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  KNOWLEDGE BASE
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
class KnowledgeBase:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._raw_docs: list[Document] = []
        self._chunks: list[Document] = []
        self._chunk_embeddings: np.ndarray | None = None
        self._tfidf_vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self.runtime_backend = EMBEDDING_BACKEND
        self.reload()

    def reload(self) -> None:
        with self._lock:
            self._raw_docs         = _raw_documents()
            self._chunks           = build_chunks(self._raw_docs)
            self._chunk_embeddings = None
            self._tfidf_vectorizer = None
            self._tfidf_matrix     = None
            self.runtime_backend   = EMBEDDING_BACKEND

    @property
    def doc_count(self) -> int:
        return len(self._raw_docs)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def documents(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "id": doc.id,
                    "title": doc.title,
                    "source": doc.source,
                    "chars": len(doc.text),
                    "excerpt": doc.text[:260],
                }
                for doc in self._raw_docs
            ]

    # â”€â”€ Dense embeddings â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _ensure_chunk_embeddings(self) -> np.ndarray:
        if self._chunk_embeddings is None:
            texts = [c.text for c in self._chunks]
            log.info("Building chunk embeddings: %d chunks â€¦", len(texts))
            self._chunk_embeddings = _embed_texts(texts, is_query=False)
            log.info("Chunk embeddings ready â€” shape %s", self._chunk_embeddings.shape)
        return self._chunk_embeddings

    # â”€â”€ TF-IDF fallback (bigrams for technical terms) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _ensure_tfidf(self):
        if self._tfidf_matrix is None:
            self._tfidf_vectorizer = TfidfVectorizer(
                stop_words="english", max_features=20000, ngram_range=(1, 2),
            )
            self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(
                [c.text for c in self._chunks]
            )
        return self._tfidf_matrix

    def _tfidf_retrieve(self, query: str, top_k: int) -> list[dict]:
        matrix = self._ensure_tfidf()
        q_vec  = self._tfidf_vectorizer.transform([query])
        scores = cosine_similarity(q_vec, matrix)[0]
        self.runtime_backend = "tfidf-fallback"
        return self._format_hits(scores, top_k)

    # â”€â”€ Hit formatter with parent-doc de-duplication â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _format_hits(self, scores: np.ndarray, top_k: int, allowed_ids: set[str] | None = None) -> list[dict]:
        order = np.argsort(scores)[::-1]
        seen_parents: set[str] = set()
        hits: list[dict] = []

        # First pass: best chunk per parent document
        for i in order:
            if scores[i] <= 0:
                break
            chunk = self._chunks[i]
            parent = chunk.id.split("__chunk")[0]
            if allowed_ids is not None and parent not in allowed_ids:
                continue
            if parent not in seen_parents:
                seen_parents.add(parent)
                hits.append(self._make_hit(chunk, scores[i]))
            if len(hits) >= top_k:
                break

        # Second pass: fill remaining slots with any other highly-scored chunks
        if len(hits) < top_k:
            for i in order:
                if len(hits) >= top_k:
                    break
                if scores[i] <= 0:
                    break
                chunk = self._chunks[i]
                parent = chunk.id.split("__chunk")[0]
                if allowed_ids is not None and parent not in allowed_ids:
                    continue
                if not any(h["id"] == chunk.id for h in hits):
                    hits.append(self._make_hit(chunk, scores[i]))
        return hits

    @staticmethod
    def _make_hit(chunk: Document, score: float) -> dict:
        return {
            "id":      chunk.id,
            "title":   chunk.title,
            "source":  chunk.source,
            "score":   round(float(score), 4),
            "excerpt": chunk.text[:420],
            "text":    chunk.text,
        }

    # â”€â”€ Public retrieve â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        selected_doc_ids: list[str] | None = None,
    ) -> list[dict]:
        with self._lock:
            if not self._chunks:
                return []
            selected = [doc_id for doc_id in (selected_doc_ids or []) if doc_id]
            if selected:
                by_id = {doc.id: doc for doc in self._raw_docs}
                hits = []
                for doc_id in selected:
                    doc = by_id.get(doc_id)
                    if doc:
                        hits.append(self._make_hit(doc, 1.0))
                if hits:
                    self.runtime_backend = f"selected-files:{len(hits)}"
                    return hits
            if EMBEDDING_BACKEND == "tfidf":
                return self._tfidf_retrieve(query, top_k)
            try:
                embs   = self._ensure_chunk_embeddings()
                q_vec  = _embed_texts([query], is_query=True)
                scores = cosine_similarity(q_vec, embs)[0]
                self.runtime_backend = (
                    "ollama" if EMBEDDING_BACKEND == "ollama" else "sentence-transformers"
                )
                return self._format_hits(scores, top_k)
            except Exception as exc:
                log.warning("Dense retrieval failed (%s) â€” falling back to TF-IDF.", exc)
                if EMBEDDING_BACKEND == "ollama":
                    raise
                return self._tfidf_retrieve(query, top_k)


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  MODEL GATEWAY  (Ollama /api/chat + OpenAI chat.completions)
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
class AcceptedHistory:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._items: list[dict] = []
        self._embeddings: np.ndarray | None = None
        self.reload()

    def reload(self) -> None:
        with self._lock:
            self._items = []
            if self.path.exists():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("prompt") and item.get("code"):
                        self._items.append(item)
            self._embeddings = None

    @property
    def count(self) -> int:
        return len(self._items)

    def add(self, request: AcceptRequest) -> dict:
        item = {
            "id": str(uuid.uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "prompt": request.prompt.strip(),
            "code": request.code.strip(),
            "provider": request.provider,
            "model": request.model,
            "selected_doc_ids": request.selected_doc_ids,
        }
        if not item["prompt"] or not item["code"]:
            raise ValueError("Accepted history needs both prompt and code.")
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            self._items.append(item)
            self._embeddings = None
        return item

    def _history_text(self, item: dict) -> str:
        return f"{item.get('prompt','')}\n{item.get('code','')[:1800]}"

    def _ensure_embeddings(self) -> np.ndarray:
        if self._embeddings is None:
            texts = [self._history_text(item) for item in self._items]
            self._embeddings = _embed_texts(texts, is_query=False) if texts else np.array([])
        return self._embeddings

    def retrieve(self, query: str, top_k: int = 2) -> list[dict]:
        with self._lock:
            if not self._items:
                return []
            try:
                embs = self._ensure_embeddings()
                if embs.size == 0:
                    return []
                q_vec = _embed_texts([query], is_query=True)
                scores = cosine_similarity(q_vec, embs)[0]
                order = np.argsort(scores)[::-1]
                hits = []
                for idx in order:
                    if len(hits) >= top_k or scores[idx] < 0.35:
                        break
                    item = self._items[idx]
                    code = item.get("code", "")
                    hits.append({
                        "id": f"accepted::{item['id']}",
                        "title": f"Accepted Design: {item.get('prompt','')[:70]}",
                        "source": "accepted-history",
                        "score": round(float(scores[idx]), 4),
                        "excerpt": f"Prompt: {item.get('prompt','')}\nCode:\n{code[:420]}",
                        "text": (
                            "Accepted user-approved design. Prefer this when the new request is similar.\n"
                            f"Original prompt:\n{item.get('prompt','')}\n\n"
                            f"Accepted OpenSCAD code:\n{code[:3000]}"
                        ),
                    })
                return hits
            except Exception as exc:
                log.warning("Accepted-history retrieval failed (%s).", exc)
                return []

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            return [
                {k: item.get(k) for k in ("id", "created_at", "prompt", "provider", "model")}
                for item in self._items[-limit:][::-1]
            ]


class ModelGateway:
    def __init__(self) -> None:
        self._openai_client: OpenAI | None = None

    def ollama_available(self) -> bool:
        try:
            requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5).raise_for_status()
            return True
        except requests.RequestException:
            return False

    def openai_available(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    def providers(self) -> list[dict]:
        result = []
        if OLLAMA_CHAT_MODELS:
            result.append({
                "id": "ollama", "label": "Ollama Local",
                "models": OLLAMA_CHAT_MODELS,
                "available": self.ollama_available(),
                "default_model": self.default_model("ollama"),
            })
        result.append({
            "id": "openai", "label": "OpenAI API",
            "models": OPENAI_MODELS or [OPENAI_DEFAULT_MODEL],
            "available": self.openai_available(),
            "default_model": OPENAI_DEFAULT_MODEL,
        })
        return result

    def default_model(self, provider: str) -> str:
        if provider == "openai":
            return OPENAI_DEFAULT_MODEL if OPENAI_DEFAULT_MODEL in OPENAI_MODELS \
                else (OPENAI_MODELS[0] if OPENAI_MODELS else OPENAI_DEFAULT_MODEL)
        for c in PREFERRED_OLLAMA_MODELS:
            if c in OLLAMA_CHAT_MODELS:
                return c
        return OLLAMA_CHAT_MODELS[0] if OLLAMA_CHAT_MODELS else ""

    def generate(self, *, provider: str, model: str,
                 messages: list[dict], temperature: float) -> str:
        if provider == "openai":
            return self._gen_openai(model=model, messages=messages, temperature=temperature)
        if provider == "ollama":
            return self._gen_ollama(model=model, messages=messages, temperature=temperature)
        raise ValueError(f"Unsupported provider: {provider}")

    def _get_openai(self) -> OpenAI:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        if self._openai_client is None:
            self._openai_client = OpenAI()
        return self._openai_client
    def _gen_openai(self, *, model: str, messages: list[dict], temperature: float) -> str:
        client = self._get_openai()
        kw = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if model.startswith("gpt-5"):
            kw["max_completion_tokens"] = OLLAMA_MAX_TOKENS
        else:
            kw["max_tokens"] = OLLAMA_MAX_TOKENS
        try:
            resp = client.chat.completions.create(**kw)
        except Exception as exc:
            message = str(exc).lower()
            if "temperature" in message and "unsupported" in message:
                kw.pop("temperature", None)
                resp = client.chat.completions.create(**kw)
            elif "max_tokens" in message and "max_completion_tokens" in message:
                kw.pop("max_tokens", None)
                kw["max_completion_tokens"] = OLLAMA_MAX_TOKENS
                resp = client.chat.completions.create(**kw)
            else:
                raise
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("OpenAI returned an empty response.")
        return text


    def _gen_ollama(self, *, model: str, messages: list[dict], temperature: float) -> str:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": True,
                "keep_alive": "10m",
                "options": {
                    "temperature": temperature,
                    "num_predict": OLLAMA_MAX_TOKENS,
                    "num_ctx": OLLAMA_NUM_CTX,
                },
            },
            timeout=(10, OLLAMA_GENERATE_TIMEOUT_SEC),
            stream=True,
        )
        r.raise_for_status()
        chunks: list[str] = []
        for raw in r.iter_lines(decode_unicode=True):
            if not raw:
                continue
            payload = json.loads(raw)
            if payload.get("error"):
                raise RuntimeError(payload["error"])
            msg = payload.get("message") or {}
            if msg.get("content"):
                chunks.append(msg["content"])
        text = "".join(chunks).strip()
        if not text:
            raise RuntimeError("Ollama returned an empty response.")
        return text


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  PROMPT BUILDER
#  1. System prompt  (cheatsheet + spatial reasoning + output rules)
#  2. RAG context    (injected as second system message â€” not in history)
#  3. Conversation history (last 10 turns)
#  4. Current user request
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
def build_messages(
    user_prompt: str,
    history: list[ChatMessage],
    context_hits: list[dict],
    provider: str = "openai",
) -> list[dict]:
    if provider == "ollama":
        system_prompt = (
            "You generate valid OpenSCAD only for mechanical parts. "
            "Return one complete .scad file. No markdown, no prose, no labels. "
            "Use millimeters, numeric parameters at the top, $fn=96, one main module, "
            "difference()/union()/translate()/rotate()/cylinder()/cube() as needed. "
            "When RAG contains OPENSCAD CODE RULE IMPLEMENTATIONS, follow those operations. "
            "First convert mechanical intent into geometry: solids to keep, voids to subtract, "
            "axes, repeated patterns, and clearances. Then output only the final code."
        )
    else:
        system_prompt = SYSTEM_PROMPT

    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    if context_hits:
        rag_lines = [
            "=== RETRIEVED MECHANICAL INTERPRETATION KNOWLEDGE ===",
            "Use this to map mechanical descriptions to OpenSCAD operations. "
            "Do not copy examples blindly; preserve the user's dimensions and intent.",
        ]
        for hit in context_hits:
            full_text = hit["text"]
            if provider == "ollama":
                marker = "OPENSCAD CODE RULE IMPLEMENTATIONS"
                if marker in full_text:
                    before, after = full_text.split(marker, 1)
                    context_text = (
                        f"{marker}{after[:2400]}\n\n"
                        "KEY MECHANICAL CONTEXT:\n"
                        f"{before[:900]}"
                    )
                else:
                    context_text = full_text[:2400]
            else:
                context_text = full_text
            rag_lines.append(
                f"\n[{hit['title']} | score={hit['score']}]\n{context_text}"
            )
        rag_lines.append("=== END RETRIEVED MECHANICAL INTERPRETATION KNOWLEDGE ===")
        messages.append({"role": "system", "content": "\n".join(rag_lines)})

    history_limit = 4 if provider == "ollama" else 10
    for msg in history[-history_limit:]:
        if msg.role in ("user", "assistant") and msg.content.strip():
            messages.append({"role": msg.role, "content": msg.content.strip()})

    messages.append({"role": "user", "content": user_prompt.strip()})
    return messages


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  POST-PROCESSING & VALIDATION
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
def extract_scad(raw: str) -> str:
    blocks = re.findall(r"```(?:openscad|scad|scss)?\s*([\s\S]*?)```", raw, re.IGNORECASE)
    if blocks:
        cleaned = max(blocks, key=len).strip()
    else:
        cleaned = raw.strip().replace("```", "")

    cleaned = re.sub(r"^\s*(openscad|scad|scss)\s*\n+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^Here is the final OpenSCAD code for.*?:\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _looks_truncated(code: str) -> bool:
    stripped = code.strip()
    if not stripped:
        return True
    last_line = stripped.splitlines()[-1].strip()
    return bool(
        stripped.endswith(("=", ",", "(", "[", "{"))
        or re.search(r"=\s*[^;]+$", last_line)
        or last_line in {"difference()", "union()", "intersection()"}
    )


def validate_scad(code: str) -> list[dict]:
    stripped = code.strip()
    last_line = stripped.splitlines()[-1] if stripped else ""
    hole_words = bool(re.search(r"\b(bore|hole|slot|cutout|clearance|set[_ -]?screw|counterbore)\b", stripped, re.IGNORECASE))
    bearing_housing = bool(re.search(r"\b(pillow|bearing[_ ]?housing|bearing_od|bearing seat)\b", stripped, re.IGNORECASE))
    shaft_param = bool(re.search(r"\bshaft_diameter\s*=", stripped))
    bearing_param = bool(re.search(r"\bbearing_od\s*=", stripped))
    first_difference = stripped.find("difference()")
    first_union = stripped.find("union()")
    subtracts_after_union = first_difference >= 0 and first_union >= 0 and first_difference < first_union and stripped.rfind("cylinder(") > first_union
    has_bearing_cut_comment = bool(re.search(r"//\s*(bearing seat|shaft|mount).*?\n\s*(translate|rotate|cylinder)", stripped, re.IGNORECASE))
    return [
        {"label": "No markdown fences",
         "passed": "```" not in code,
         "detail": "Output should be raw OpenSCAD, not markdown-fenced."},
        {"label": "No stray language label",
         "passed": not bool(re.match(r"^\s*(openscad|scad|scss)\b", stripped, re.IGNORECASE)),
         "detail": "Output must start with OpenSCAD code, not a language label."},
        {"label": "Balanced braces { }",
         "passed": code.count("{") == code.count("}"),
         "detail": "Unbalanced braces cause OpenSCAD parse failures."},
        {"label": "Balanced parentheses ( )",
         "passed": code.count("(") == code.count(")"),
         "detail": "Unbalanced parentheses indicate broken primitive calls."},
        {"label": "Uses PI constant, not pi",
         "passed": not bool(re.search(r"\bpi\b", code)),
         "detail": "OpenSCAD uses PI, not pi."},
        {"label": "Parametric variables",
         "passed": bool(re.search(r"^\s*[a-zA-Z_]\w*\s*=\s*[\d\.]", code, re.MULTILINE)),
         "detail": "At least one named numeric parameter should be at the top."},
        {"label": "3D primitives used",
         "passed": any(k in code for k in [
             "cube(", "cylinder(", "sphere(", "polyhedron(",
             "linear_extrude(", "rotate_extrude("]),
         "detail": "Code should contain at least one 3-D primitive or extrusion."},
        {"label": "Named module present",
         "passed": bool(re.search(r"\bmodule\s+\w+", code)),
         "detail": "Wrapping geometry in a named module enables reuse."},
        {"label": "Module called at end",
         "passed": bool(re.match(r"^\s*\w+\s*\([^;]*\);?\s*$", last_line)),
         "detail": "The main module should be instantiated once at the end."},
        {"label": "No external library use<>",
         "passed": "use <" not in code and "include <" not in code,
         "detail": "Only vanilla OpenSCAD â€” no external library dependencies."},
        {"label": "$fn resolution set",
         "passed": "$fn" in code,
         "detail": "Set $fn=96 or higher for smooth cylinders and circles."},
        {"label": "No unfinished assignment at end",
         "passed": not _looks_truncated(code),
         "detail": "The file appears truncated or ends with an incomplete assignment/block."},
        {"label": "Boolean subtraction for cut features",
         "passed": ("difference()" in code) if hole_words else True,
         "detail": "Bores, holes, slots, and cutouts should be made with difference()."},
        {"label": "Bearing seat uses bearing_od",
         "passed": (not bearing_housing or not bearing_param) or bool(re.search(r"d\s*=\s*bearing_od|d\s*=\s*bearing_outer_diameter|bearing_od\s*[+)]", code)),
         "detail": "Bearing housing must subtract a bearing seat using bearing_od, not shaft radius or an unrelated number."},
        {"label": "Shaft bore uses shaft diameter",
         "passed": (not bearing_housing or not shaft_param) or bool(re.search(r"d\s*=\s*shaft_diameter|shaft_diameter\s*[+)]", code)),
         "detail": "Shaft through-bore should use shaft_diameter plus clearance."},
        {"label": "Pillow block has multiple mounting holes",
         "passed": (not bool(re.search(r"\bpillow\b", stripped, re.IGNORECASE))) or ("for" in code and bool(re.search(r"mount|hole_spacing|mount_hole", code, re.IGNORECASE))),
         "detail": "A pillow block should include repeated base mounting holes, not one center hole."},
        {"label": "Bearing housing cuts are subtractive",
         "passed": (not bearing_housing) or (subtracts_after_union and not has_bearing_cut_comment),
         "detail": "Bearing seat, shaft clearance, and mounting holes must be subtracted after the union body, not added as solid cylinders inside union()."},
    ]


def build_repair_prompt(original_user_prompt: str, bad_code: str, failed_checks: list[dict], attempt: int) -> str:
    failed_lines = "\n".join(f"- {item['label']}: {item['detail']}" for item in failed_checks)
    severity_note = (
        "The previous output appears truncated or structurally invalid. Regenerate the full file from scratch."
        if any(item["label"] in {"Balanced braces { }", "Balanced parentheses ( )", "No unfinished assignment at end", "Module called at end"}
               and not item["passed"] for item in failed_checks)
        else "Repair the previous file while preserving valid dimensions and intent."
    )
    return f"""
Repair the following OpenSCAD output so it becomes one complete, valid, parametric OpenSCAD file.

Original design request:
{original_user_prompt}

Problems found:
{failed_lines}

Repair strategy:
{severity_note}

Broken OpenSCAD output:
{bad_code}

Rules:
- Return raw OpenSCAD only
- No markdown fences
- No labels like openscad or scss
- Use PI, not pi
- Do not assign geometry primitives to variables as if they were values
- Build final geometry using modules plus union() and/or difference()
- For bearing housings and pillow blocks: union() must contain only solid material; bearing seat, shaft bore, and mounting holes must be placed after union() inside difference()
- For bearing housings: use bearing_od for the bearing seat, shaft_diameter for shaft clearance, and repeated base mounting holes
- Keep parameter names and valid dimensions when possible
- End every assignment with a semicolon
- Instantiate the primary module exactly once at the end
- If attempt {attempt} still cannot be repaired safely, regenerate the full file from scratch
""".strip()


def score_validation(checks: list[dict]) -> int:
    return sum(1 for item in checks if item["passed"])


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  FALLBACK LOGIC
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
def _should_fallback(provider: str, exc: Exception, allow: bool) -> bool:
    if not allow or provider != "ollama" or not model_gateway.openai_available():
        return False
    msg = str(exc).lower()
    return (
        isinstance(exc, (requests.Timeout, requests.ConnectionError, requests.RequestException))
        or any(k in msg for k in ("timed out", "timeout", "connection", "refused"))
    )


def generate_with_fallback(
    request: ChatRequest,
    messages: list[dict],
) -> tuple[str, str, str, bool]:
    provider = request.provider
    model    = request.model or model_gateway.default_model(provider)
    try:
        raw = model_gateway.generate(
            provider=provider, model=model,
            messages=messages, temperature=request.temperature,
        )
        return raw, provider, model, False
    except Exception as exc:
        if not _should_fallback(provider, exc, request.allow_fallback):
            raise
        log.warning("Ollama failed (%s) â€” falling back to OpenAI.", exc)

    fb_model = model_gateway.default_model("openai")
    raw = model_gateway.generate(
        provider="openai", model=fb_model,
        messages=messages, temperature=request.temperature,
    )
    return raw, "openai", fb_model, True


def auto_repair_result(
    request: ChatRequest,
    original_prompt: str,
    retrieved: list[dict],
    initial_result: str,
    initial_validation: list[dict],
) -> tuple[str, list[dict], str | None, str | None, bool]:
    best_result = initial_result
    best_validation = initial_validation
    repair_provider: str | None = None
    repair_model: str | None = None
    repair_used_fallback = False

    for attempt in range(1, MAX_REPAIR_ATTEMPTS + 1):
        failed = [item for item in best_validation if not item["passed"]]
        if not failed:
            break

        repair_prompt = build_repair_prompt(original_prompt, best_result, failed, attempt)
        repair_messages = build_messages(repair_prompt, request.history, retrieved, provider=request.provider)
        repaired_raw, repair_provider, repair_model, repair_used_fallback = generate_with_fallback(
            request, repair_messages
        )
        repaired_result = extract_scad(repaired_raw)
        repaired_validation = validate_scad(repaired_result)

        if score_validation(repaired_validation) >= score_validation(best_validation):
            best_result = repaired_result
            best_validation = repaired_validation

        if score_validation(best_validation) == len(best_validation):
            break

    return best_result, best_validation, repair_provider, repair_model, repair_used_fallback


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  STARTUP
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
knowledge_base = KnowledgeBase()
accepted_history = AcceptedHistory(ACCEPTED_HISTORY_PATH)
model_gateway  = ModelGateway()


@app.on_event("startup")
def startup_event():
    log.info(
        "Ready â€” %d source docs, file-level RAG, backend=%s",
        knowledge_base.doc_count, EMBEDDING_BACKEND,
    )


# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
#  ROUTES
# â•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گâ•گ
@app.get("/api/status")
def status() -> dict:
    return {
        "status":                     "ok",
        "documents":                  knowledge_base.doc_count,
        "chunks":                     0,
        "knowledge_files":            knowledge_base.doc_count,
        "accepted_history":           accepted_history.count,
        "semantic_chunks":            0,
        "rag_mode":                   "selected whole files",
        "embedding_backend":          knowledge_base.runtime_backend,
        "embedding_model":            OLLAMA_EMBED_MODEL if EMBEDDING_BACKEND == "ollama"
                                      else SENTENCE_MODEL_NAME,
        "nomic_prefix_enabled":       NOMIC_USE_PREFIX,
        "ollama_available":           model_gateway.ollama_available(),
        "openai_available":           model_gateway.openai_available(),
        "ollama_generate_timeout_sec": OLLAMA_GENERATE_TIMEOUT_SEC,
        "ollama_max_tokens":          OLLAMA_MAX_TOKENS,
        "ollama_num_ctx":             OLLAMA_NUM_CTX,
    }


@app.get("/api/history")
def list_history() -> dict:
    return {
        "count": accepted_history.count,
        "items": accepted_history.recent(),
    }


@app.post("/api/accept")
def accept_result(request: AcceptRequest) -> dict:
    try:
        item = accepted_history.add(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "saved",
        "id": item["id"],
        "count": accepted_history.count,
    }


@app.get("/api/knowledge")
def list_knowledge() -> dict:
    return {
        "mode": "selected whole files",
        "documents": knowledge_base.documents(),
    }


@app.get("/api/models")
def list_models() -> dict:
    default_provider = "openai" if model_gateway.openai_available() else "ollama"
    return {
        "providers": model_gateway.providers(),
        "defaults": {
            "provider":     default_provider,
            "ollama_model": model_gateway.default_model("ollama"),
            "openai_model": OPENAI_DEFAULT_MODEL,
        },
    }


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    text = request.prompt.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    provider = request.provider
    model    = request.model or model_gateway.default_model(provider)
    if not model:
        raise HTTPException(status_code=400, detail=f"No model configured for '{provider}'.")
    if provider == "ollama" and model in OLLAMA_DISABLED_MODELS:
        raise HTTPException(status_code=400, detail=f"Model '{model}' is disabled in this app because it fails in the current Ollama app path.")

    try:
        retrieval_k = min(request.top_k, 2) if provider == "ollama" else request.top_k
        retrieved = knowledge_base.retrieve(
            text,
            top_k=retrieval_k,
            selected_doc_ids=request.selected_doc_ids,
        )
        history_hits = accepted_history.retrieve(text, top_k=2)
        combined_context = history_hits + retrieved
        messages  = build_messages(text, request.history, combined_context, provider=provider)
        raw, actual_provider, actual_model, used_fallback = generate_with_fallback(
            request, messages
        )
        result = extract_scad(raw)
        initial_validation = validate_scad(result)
        if actual_provider == "ollama" and not used_fallback:
            validity = initial_validation
            repair_provider = actual_provider
            repair_model = actual_model
            repair_used_fallback = False
        else:
            result, validity, repair_provider, repair_model, repair_used_fallback = auto_repair_result(
                request, text, combined_context, result, initial_validation
            )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Service error: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "result":             result,
        "provider":           actual_provider,
        "model":              actual_model,
        "requested_provider": provider,
        "requested_model":    model,
        "used_fallback":      used_fallback or repair_used_fallback,
        "auto_repaired":      score_validation(validity) > score_validation(initial_validation),
        "repair_provider":    repair_provider,
        "repair_model":       repair_model,
        "retrieved": [
            {k: v for k, v in h.items() if k != "text"} for h in combined_context
        ],
        "history_hits": [
            {k: v for k, v in h.items() if k != "text"} for h in history_hits
        ],
        "initial_validation": initial_validation,
        "validation":         validity,
    }


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
