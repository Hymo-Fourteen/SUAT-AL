#!/usr/bin/env python3
"""从源码自动生成全仓 Python API 参考（单文件 HTML）。

自动化程度
----------
本脚本**不包含任何手写的 API 内容**——模块、类、函数、签名、docstring、
CLI 参数、常量全部由 AST 静态分析现场抽取。代码改了重新跑一次即可，
无需维护文档本身：

    python tools/gen_api_docs.py          # 生成 doc/api.html

（如需提交前自动刷新，可在 .git/hooks/pre-commit 里加一行调用本脚本。）

设计取舍
--------
* **纯 AST**：不 import 被测模块，所以 JODA 的重依赖（torch / pyro /
  segmentron …）不会拖累生成，也不需要 GPU 或网络。
* **零第三方依赖**：只用标准库（ast/json/html/pathlib）。
* **单文件产物**：数据内嵌进 HTML，双击即可离线打开，也可以直接提交进 git。

用法
----
    python tools/gen_api_docs.py
    python tools/gen_api_docs.py --out doc/api.html
    python tools/gen_api_docs.py --roots exp JODA/src tools scripts
    python tools/gen_api_docs.py --roots exp --no-private   # 隐藏私有成员
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOTS = ["exp", "JODA/src", "tools", "scripts"]
DEFAULT_OUT = "doc/api.html"
SKIP_DIRS = {"__pycache__", ".git", ".venv", "node_modules"}


# --------------------------------------------------------------------------- #
# AST 抽取
# --------------------------------------------------------------------------- #
def _first_doc_line(node) -> str:
    doc = ast.get_docstring(node)
    if not doc:
        return ""
    for line in doc.strip().splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def _full_doc(node) -> str:
    return (ast.get_docstring(node) or "").strip()


def _fmt_sig(fn: ast.AST, drop_self: bool = True) -> str:
    a = fn.args
    parts = []
    posonly = [x.arg for x in getattr(a, "posonlyargs", [])]
    normal = [x.arg for x in a.args]
    names = posonly + normal
    defaults = [None] * (len(names) - len(a.defaults)) + list(a.defaults)
    for i, (n, d) in enumerate(zip(names, defaults)):
        if drop_self and i == 0 and n in ("self", "cls"):
            continue
        parts.append(n if d is None else f"{n}=…")
    if a.vararg:
        parts.append("*" + a.vararg.arg)
    elif a.kwonlyargs:
        parts.append("*")
    for k, d in zip(a.kwonlyargs, a.kw_defaults):
        parts.append(k.arg if d is None else f"{k.arg}=…")
    if a.kwarg:
        parts.append("**" + a.kwarg.arg)
    sig = "(" + ", ".join(parts) + ")"
    if fn.returns is not None:
        try:
            sig += " -> " + ast.unparse(fn.returns)
        except Exception:
            pass
    return sig


def _collect_cli(tree: ast.AST) -> list:
    """收集 argparse 的 add_argument 选项（识别 CLI 参数面）。"""
    opts = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if not (isinstance(f, ast.Attribute) and f.attr == "add_argument"):
            continue
        flags = [a.value for a in node.args
                 if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        if not flags:
            continue
        help_txt, default, action, choices = "", None, None, None
        for kw in node.keywords:
            if not isinstance(kw.value, ast.Constant):
                continue
            if kw.arg == "help":
                help_txt = str(kw.value.value).split("\n")[0]
            elif kw.arg == "default":
                default = kw.value.value
            elif kw.arg == "action":
                action = kw.value.value
            elif kw.arg == "choices":
                choices = kw.value.value
        opts.append({"flags": flags, "default": default,
                     "help": help_txt, "action": action, "choices": choices})
    return opts


def _decorators(node) -> list:
    out = []
    for d in node.decorator_list:
        try:
            out.append("@" + ast.unparse(d))
        except Exception:
            out.append("@?")
    return out


def scan_file(path: Path, root: Path, show_private: bool) -> dict:
    rel = str(path.relative_to(root))
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
    except Exception as exc:
        return {"path": rel, "error": f"{type(exc).__name__}: {exc}"}

    mod = {
        "path": rel,
        "group": str(Path(rel).parts[0]) if len(Path(rel).parts) > 1 else ".",
        "lines": src.count("\n") + 1,
        "doc": _full_doc(tree),
        "has_main": '"__main__"' in src or "'__main__'" in src,
        "constants": [], "classes": [], "functions": [], "cli": _collect_cli(tree),
        "error": None,
    }

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not show_private and node.name.startswith("_"):
                continue
            mod["functions"].append({
                "name": node.name, "sig": _fmt_sig(node, drop_self=False),
                "doc": _full_doc(node), "line": node.lineno,
                "decorators": _decorators(node),
                "is_async": isinstance(node, ast.AsyncFunctionDef),
            })
        elif isinstance(node, ast.ClassDef):
            bases = []
            for b in node.bases:
                try:
                    bases.append(ast.unparse(b))
                except Exception:
                    pass
            methods, props = [], []
            for m in node.body:
                if not isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if not show_private and m.name.startswith("_") and m.name != "__init__":
                    continue
                entry = {"name": m.name, "sig": _fmt_sig(m),
                         "doc": _full_doc(m), "line": m.lineno,
                         "decorators": _decorators(m)}
                if any(d in ("@property",) or d.endswith(".setter")
                       for d in entry["decorators"]):
                    props.append(entry)
                else:
                    methods.append(entry)
            mod["classes"].append({
                "name": node.name, "bases": bases, "doc": _full_doc(node),
                "line": node.lineno, "methods": methods, "properties": props,
                "decorators": _decorators(node),
            })
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if not isinstance(t, ast.Name) or not t.id.isupper():
                    continue
                try:
                    val = ast.unparse(node.value)
                except Exception:
                    val = "?"
                if len(val) > 80:
                    val = val[:77] + "..."
                mod["constants"].append({"name": t.id, "value": val,
                                         "line": node.lineno})
    return mod


def collect(roots, show_private: bool) -> dict:
    modules = []
    for r in roots:
        base = (REPO_ROOT / r)
        if not base.exists():
            print(f"  [WARN] 跳过不存在的目录: {r}", file=sys.stderr)
            continue
        for p in sorted(base.rglob("*.py")):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            modules.append(scan_file(p, REPO_ROOT, show_private))

    ok = [m for m in modules if not m["error"]]
    stats = {
        "modules": len(ok),
        "failed": len(modules) - len(ok),
        "lines": sum(m["lines"] for m in ok),
        "functions": sum(len(m["functions"]) for m in ok),
        "classes": sum(len(m["classes"]) for m in ok),
        "methods": sum(len(m["classes"]) and sum(len(c["methods"]) for c in m["classes"])
                       for m in ok),
        "cli_scripts": sum(1 for m in ok if m["cli"]),
        "cli_args": sum(len(m["cli"]) for m in ok),
    }
    return {"modules": modules, "stats": stats}


# --------------------------------------------------------------------------- #
# HTML 渲染
# --------------------------------------------------------------------------- #
TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Python API 参考 · SUAT-AL</title>
<style>
  :root{
    --bg:#ffffff; --panel:#f7f8fa; --border:#e3e6ea; --text:#1f2328;
    --muted:#656d76; --accent:#0969da; --accent-bg:#ddf4ff;
    --code-bg:#f6f8fa; --kw:#cf222e; --fn:#8250df; --cls:#953800;
    --tag:#1a7f37; --warn:#9a6700; --warn-bg:#fff8c5;
    --shadow:0 1px 3px rgba(0,0,0,.06);
  }
  @media (prefers-color-scheme: dark){
    :root{
      --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3;
      --muted:#8b949e; --accent:#58a6ff; --accent-bg:#0c2d6b;
      --code-bg:#161b22; --kw:#ff7b72; --fn:#d2a8ff; --cls:#ffa657;
      --tag:#3fb950; --warn:#d29922; --warn-bg:#3a2d00;
      --shadow:0 1px 3px rgba(0,0,0,.4);
    }
  }
  *{box-sizing:border-box}
  html,body{margin:0;padding:0;height:100%}
  body{
    font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans SC",
         "PingFang SC","Microsoft YaHei",Helvetica,Arial,sans-serif;
    color:var(--text); background:var(--bg); display:flex; overflow:hidden;
  }
  /* ---------- 侧栏 ---------- */
  #sidebar{
    width:clamp(240px, 30vw, 340px); min-width:240px; height:100vh;
    display:flex; flex-direction:column;
    background:var(--panel); border-right:1px solid var(--border);
  }
  #side-head{padding:14px 16px 10px; border-bottom:1px solid var(--border)}
  #side-head h1{font-size:15px; margin:0 0 2px; font-weight:600}
  #side-head .sub{font-size:11px; color:var(--muted); line-height:1.5}
  #search-wrap{padding:10px 12px; border-bottom:1px solid var(--border)}
  #search{
    width:100%; padding:7px 10px; font-size:13px; color:var(--text);
    background:var(--bg); border:1px solid var(--border); border-radius:6px;
    outline:none; font-family:inherit;
  }
  #search:focus{border-color:var(--accent); box-shadow:0 0 0 3px var(--accent-bg)}
  #filters{
    display:flex; gap:6px; padding:0 12px 10px; flex-wrap:wrap;
    border-bottom:1px solid var(--border);
  }
  .chip{
    font-size:11px; padding:2px 8px; border-radius:10px; cursor:pointer;
    border:1px solid var(--border); background:var(--bg); color:var(--muted);
    user-select:none;
  }
  .chip.on{background:var(--accent-bg); border-color:var(--accent); color:var(--accent)}
  #nav{flex:1; overflow-y:auto; padding:6px 0 40px}
  .grp{margin-bottom:2px}
  .grp-head{
    padding:6px 16px; font-size:11px; font-weight:600; text-transform:uppercase;
    letter-spacing:.4px; color:var(--muted); cursor:pointer; user-select:none;
    display:flex; justify-content:space-between; align-items:center;
  }
  .grp-head:hover{color:var(--accent)}
  .grp-head .cnt{font-weight:400; opacity:.7}
  .grp-items{display:block}
  .grp.collapsed .grp-items{display:none}
  .item{
    padding:4px 16px 4px 26px; font-size:12.5px; cursor:pointer;
    color:var(--text); border-left:2px solid transparent;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  }
  .item:hover{background:var(--accent-bg)}
  .item.active{background:var(--accent-bg); border-left-color:var(--accent);
                 color:var(--accent); font-weight:600}
  .item .badge{font-size:10px; color:var(--tag); margin-left:4px}
  /* ---------- 主区 ---------- */
  #main{flex:1; height:100vh; overflow-y:auto; padding:28px 40px 120px}
  #main .inner{max-width:1080px; margin:0 auto}
  h1.page{font-size:26px; margin:0 0 6px; font-weight:650}
  .lede{color:var(--muted); margin:0 0 22px; font-size:13.5px}
  .statgrid{display:grid; grid-template-columns:repeat(auto-fill,minmax(140px,1fr));
             gap:10px; margin:0 0 26px}
  .statcard{
    background:var(--panel); border:1px solid var(--border); border-radius:8px;
    padding:12px 14px; box-shadow:var(--shadow);
  }
  .statcard .v{font-size:21px; font-weight:650; color:var(--accent)}
  .statcard .k{font-size:11.5px; color:var(--muted); margin-top:2px}
  .card{
    background:var(--panel); border:1px solid var(--border); border-radius:8px;
    padding:16px 18px; margin:0 0 16px; box-shadow:var(--shadow);
  }
  .modhead{display:flex; align-items:baseline; gap:10px; flex-wrap:wrap}
  .modhead h2{font-size:19px; margin:0; font-weight:650}
  .meta{font-size:12px; color:var(--muted)}
  pre.doctext{
    background:var(--code-bg); border:1px solid var(--border); border-radius:6px;
    padding:12px 14px; overflow-x:auto; font-size:12.5px; line-height:1.55;
    margin:10px 0 0; white-space:pre-wrap;
    font-family:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
  }
  .sec-title{
    font-size:12px; font-weight:700; letter-spacing:.5px; text-transform:uppercase;
    color:var(--muted); margin:26px 0 10px; padding-bottom:6px;
    border-bottom:1px solid var(--border);
  }
  .entry{padding:10px 0; border-bottom:1px dashed var(--border)}
  .entry:last-child{border-bottom:none}
  .entry .head{display:flex; align-items:baseline; gap:8px; flex-wrap:wrap}
  code, .mono{font-family:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace}
  .sig{font-size:13px; font-weight:600; color:var(--fn); word-break:break-word}
  .clsname{font-size:15px; font-weight:700; color:var(--cls)}
  .fname{font-size:13.5px; font-weight:600; color:var(--fn)}
  .lineno{font-size:11px; color:var(--muted); opacity:.75}
  .tag{
    font-size:10px; font-weight:600; padding:1px 6px; border-radius:4px;
    background:var(--accent-bg); color:var(--accent);
  }
  .tag.green{background:rgba(26,127,55,.12); color:var(--tag)}
  .doc{margin:5px 0 0; font-size:12.5px; color:var(--text); opacity:.85;
        white-space:pre-wrap}
  .doc.clip{display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical;
             overflow:hidden; cursor:pointer}
  .methods{margin:8px 0 0 12px; padding-left:12px; border-left:2px solid var(--border)}
  .consts{display:flex; flex-wrap:wrap; gap:6px; margin-top:8px}
  .const{
    font-size:11.5px; padding:2px 7px; border-radius:4px; background:var(--code-bg);
    border:1px solid var(--border);
  }
  .const b{color:var(--kw); font-weight:600}
  table.cli{width:100%; border-collapse:collapse; margin-top:10px; font-size:12.5px}
  table.cli th{
    text-align:left; padding:6px 8px; border-bottom:1px solid var(--border);
    color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase;
  }
  table.cli td{padding:6px 8px; border-bottom:1px solid var(--border);
                vertical-align:top}
  table.cli td.flag{white-space:nowrap; color:var(--accent); font-weight:600;
                     font-family:ui-monospace,monospace; font-size:12px}
  table.cli td.dflt{color:var(--muted); font-family:ui-monospace,monospace;
                     font-size:11.5px}
  .empty{color:var(--muted); font-style:italic; padding:20px 0}
  .warnbox{
    background:var(--warn-bg); border:1px solid var(--warn); border-radius:6px;
    padding:10px 14px; font-size:12.5px; margin-bottom:16px; color:var(--text);
  }
  mark{background:rgba(255,200,0,.45); color:inherit; border-radius:2px; padding:0 1px}
  #toTop{
    position:fixed; right:24px; bottom:24px; width:38px; height:38px;
    border-radius:50%; border:1px solid var(--border); background:var(--panel);
    color:var(--accent); cursor:pointer; font-size:16px; display:none;
    box-shadow:var(--shadow);
  }
  #toTop.show{display:block}
  @media (max-width:620px){
    #sidebar{position:absolute; z-index:10; transform:translateX(-100%);
             transition:transform .18s ease; box-shadow:var(--shadow); width:280px}
    #sidebar.open{transform:translateX(0)}
    /* 顶部留出浮动菜单按钮的高度，避免遮挡页面标题 */
    #main{padding:62px 16px 100px}
    #menuBtn{display:block !important}
  }
  #menuBtn{
    display:none; position:fixed; left:14px; top:12px; z-index:11;
    width:36px; height:36px; border-radius:8px; border:1px solid var(--border);
    background:var(--panel); color:var(--text); cursor:pointer; font-size:16px;
  }
</style>
</head>
<body>
<button id="menuBtn" title="菜单">☰</button>
<aside id="sidebar">
  <div id="side-head">
    <h1>Python API 参考</h1>
    <div class="sub">__GENERATED__<br>__ROOTS__</div>
  </div>
  <div id="search-wrap">
    <input id="search" type="search" placeholder="搜索模块 / 类 / 函数 / 文档…" autocomplete="off">
  </div>
  <div id="filters">
    <span class="chip on" data-f="all">全部</span>
    <span class="chip" data-f="cli">含 CLI</span>
    <span class="chip" data-f="class">含类</span>
    <span class="chip" data-f="main">可执行</span>
  </div>
  <nav id="nav"></nav>
</aside>
<main id="main"><div class="inner" id="content"></div></main>
<button id="toTop" title="回到顶部">↑</button>

<script id="apidata" type="application/json">__DATA__</script>
<script>
(function(){
  var DATA = JSON.parse(document.getElementById('apidata').textContent);
  var MODS = DATA.modules.slice().sort(function(a,b){return a.path.localeCompare(b.path)});
  var byPath = {};
  MODS.forEach(function(m){ byPath[m.path] = m; });

  var nav = document.getElementById('nav');
  var content = document.getElementById('content');
  var search = document.getElementById('search');
  var filter = 'all';
  var collapsed = {};

  function esc(s){
    return String(s == null ? '' : s)
      .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }
  function hl(s, q){
    s = esc(s);
    if(!q) return s;
    try{
      var re = new RegExp('(' + q.replace(/[.*+?^${}()|[\]\\]/g,'\\$&') + ')', 'ig');
      return s.replace(re, '<mark>$1</mark>');
    }catch(e){ return s; }
  }

  /* ---------- 侧栏 ---------- */
  function matches(m, q){
    if(filter === 'cli'  && !m.cli.length) return false;
    if(filter === 'class'&& !m.classes.length) return false;
    if(filter === 'main' && !m.has_main) return false;
    if(!q) return true;
    q = q.toLowerCase();
    if(m.path.toLowerCase().indexOf(q) >= 0) return true;
    if((m.doc||'').toLowerCase().indexOf(q) >= 0) return true;
    var hit = false;
    m.functions.forEach(function(f){
      if(f.name.toLowerCase().indexOf(q)>=0 || (f.doc||'').toLowerCase().indexOf(q)>=0) hit = true;
    });
    m.classes.forEach(function(c){
      if(c.name.toLowerCase().indexOf(q)>=0 || (c.doc||'').toLowerCase().indexOf(q)>=0) hit = true;
      c.methods.forEach(function(mm){
        if(mm.name.toLowerCase().indexOf(q)>=0 || (mm.doc||'').toLowerCase().indexOf(q)>=0) hit = true;
      });
    });
    m.cli.forEach(function(o){
      if(o.flags.join(' ').toLowerCase().indexOf(q)>=0 ||
         (o.help||'').toLowerCase().indexOf(q)>=0) hit = true;
    });
    return hit;
  }

  function renderNav(){
    var q = search.value.trim();
    var shown = MODS.filter(function(m){ return matches(m, q); });
    var groups = {};
    shown.forEach(function(m){
      (groups[m.group] = groups[m.group] || []).push(m);
    });
    var keys = Object.keys(groups).sort();
    var h = '';
    if(!shown.length){
      nav.innerHTML = '<div class="empty" style="padding:20px 16px">无匹配结果</div>';
      return;
    }
    keys.forEach(function(g){
      var items = groups[g];
      var isCol = collapsed[g] && !q;
      h += '<div class="grp' + (isCol?' collapsed':'') + '" data-g="' + esc(g) + '">';
      h += '<div class="grp-head"><span>' + esc(g) + '</span>' +
           '<span class="cnt">' + items.length + '</span></div><div class="grp-items">';
      items.forEach(function(m){
        var short = m.path.split('/').slice(1).join('/') || m.path;
        var badge = m.has_main ? '<span class="badge">▶</span>' : '';
        h += '<div class="item" data-p="' + esc(m.path) + '" title="' + esc(m.path) + '">' +
             hl(short, q) + badge + '</div>';
      });
      h += '</div></div>';
    });
    nav.innerHTML = h;
    var act = currentPath();
    if(act){
      var el = nav.querySelector('.item[data-p="' + act.replace(/"/g,'\\"') + '"]');
      if(el) el.classList.add('active');
    }
  }

  nav.addEventListener('click', function(e){
    var head = e.target.closest('.grp-head');
    if(head){
      var grp = head.parentElement;
      grp.classList.toggle('collapsed');
      collapsed[grp.dataset.g] = grp.classList.contains('collapsed');
      return;
    }
    var item = e.target.closest('.item');
    if(item){ location.hash = '#/' + item.dataset.p; }
  });

  /* ---------- 详情 ---------- */
  function docBlock(text, cls){
    if(!text) return '';
    return '<pre class="doctext ' + (cls||'') + '">' + esc(text) + '</pre>';
  }

  function renderOverview(){
    var s = DATA.stats;
    var h = '<h1 class="page">SUAT-AL · Python API 参考</h1>';
    h += '<p class="lede">由 <code>tools/gen_api_docs.py</code> 静态分析源码自动生成——' +
         '不含任何手写内容，代码变更后重跑该脚本即可刷新。点击左侧任意模块查看详情。</p>';
    h += '<div class="statgrid">';
    var cards = [
      [s.modules, '模块'], [s.lines.toLocaleString(), '代码行'],
      [s.classes, '类'], [s.methods, '方法'], [s.functions, '函数'],
      [s.cli_scripts, 'CLI 脚本'], [s.cli_args, 'CLI 参数']
    ];
    cards.forEach(function(c){
      h += '<div class="statcard"><div class="v">' + c[0] + '</div>' +
           '<div class="k">' + c[1] + '</div></div>';
    });
    h += '</div>';
    if(s.failed){
      h += '<div class="warnbox">有 ' + s.failed + ' 个文件解析失败（语法错误），已跳过。</div>';
    }
    var big = MODS.slice().sort(function(a,b){return b.lines-a.lines}).slice(0,12);
    h += '<div class="sec-title">最大的模块</div><div class="card">';
    big.forEach(function(m){
      h += '<div class="entry"><div class="head">' +
           '<a href="#/' + esc(m.path) + '" class="fname">' + esc(m.path) + '</a>' +
           '<span class="meta">' + m.lines + ' 行 · ' + m.classes.length + ' 类 · ' +
           m.functions.length + ' 函数</span></div>' +
           (m.doc ? '<p class="doc clip">' + esc(m.doc.split('\n')[0]) + '</p>' : '') +
           '</div>';
    });
    h += '</div>';
    content.innerHTML = h;
    content.parentElement.scrollTop = 0;
  }

  function renderModule(path, q){
    var m = byPath[path];
    if(!m){
      content.innerHTML = '<div class="empty">未找到模块：' + esc(path) + '</div>';
      return;
    }
    var h = '<div class="card"><div class="modhead">' +
            '<h2>' + hl(m.path, q) + '</h2>' +
            '<span class="meta">' + m.lines + ' 行</span>';
    if(m.has_main) h += '<span class="tag green">可执行</span>';
    if(m.cli.length) h += '<span class="tag">CLI × ' + m.cli.length + '</span>';
    h += '</div>';
    if(m.error){ h += '<div class="warnbox">解析失败：' + esc(m.error) + '</div>'; }
    if(m.doc) h += docBlock(m.doc);
    h += '</div>';

    if(m.cli.length){
      h += '<div class="sec-title">命令行参数（' + m.cli.length + '）</div><div class="card">';
      h += '<table class="cli"><tr><th>参数</th><th>默认值</th><th>说明</th></tr>';
      m.cli.forEach(function(o){
        var d = (o.default === null || o.default === undefined) ? ''
                : (typeof o.default === 'object' ? JSON.stringify(o.default) : String(o.default));
        h += '<tr><td class="flag">' + hl(o.flags.join(', '), q) + '</td>' +
             '<td class="dflt">' + esc(d) + '</td>' +
             '<td>' + hl(o.help || '', q) + '</td></tr>';
      });
      h += '</table></div>';
    }

    if(m.constants.length){
      h += '<div class="sec-title">模块常量（' + m.constants.length + '）</div>';
      h += '<div class="card"><div class="consts">';
      m.constants.forEach(function(c){
        h += '<span class="const"><b>' + hl(c.name, q) + '</b> = ' + esc(c.value) + '</span>';
      });
      h += '</div></div>';
    }

    if(m.classes.length){
      h += '<div class="sec-title">类（' + m.classes.length + '）</div>';
      m.classes.forEach(function(c){
        h += '<div class="card"><div class="head">' +
             '<span class="clsname">' + hl(c.name, q) + '</span>';
        if(c.bases.length) h += '<span class="meta">(' + esc(c.bases.join(', ')) + ')</span>';
        h += '<span class="lineno">L' + c.line + '</span></div>';
        if(c.doc) h += docBlock(c.doc);
        if(c.properties.length || c.methods.length){
          h += '<div class="methods">';
          var all = c.properties.concat(c.methods).sort(function(a,b){return a.line-b.line});
          all.forEach(function(mm){
            h += '<div class="entry"><div class="head">' +
                 '<span class="sig">' + hl(mm.name, q) + esc(mm.sig) + '</span>';
            if(mm.decorators.length)
              h += '<span class="tag">' + esc(mm.decorators.join(' ')) + '</span>';
            h += '<span class="lineno">L' + mm.line + '</span></div>';
            if(mm.doc) h += '<p class="doc">' + hl(mm.doc, q) + '</p>';
            h += '</div>';
          });
          h += '</div>';
        }
        h += '</div>';
      });
    }

    if(m.functions.length){
      h += '<div class="sec-title">函数（' + m.functions.length + '）</div>';
      m.functions.forEach(function(f){
        h += '<div class="card"><div class="head">' +
             '<span class="fname">' + hl(f.name, q) + '</span>' +
             '<span class="sig" style="font-weight:400">' + esc(f.sig) + '</span>' +
             '<span class="lineno">L' + f.line + '</span></div>';
        if(f.doc) h += docBlock(f.doc);
        h += '</div>';
      });
    }

    if(!m.classes.length && !m.functions.length && !m.constants.length && !m.cli.length){
      h += '<div class="card"><div class="empty">该模块没有可展示的公开成员</div></div>';
    }
    content.innerHTML = h;
    content.parentElement.scrollTop = 0;
  }

  function currentPath(){
    var h = location.hash.replace(/^#\/?/, '');
    try{ return decodeURIComponent(h); }catch(e){ return h; }
  }

  function route(){
    var p = currentPath();
    var q = search.value.trim();
    if(p && byPath[p]) renderModule(p, q); else renderOverview();
    renderNav();
  }

  /* ---------- 交互 ---------- */
  var timer = null;
  search.addEventListener('input', function(){
    clearTimeout(timer);
    timer = setTimeout(function(){
      renderNav();
      var p = currentPath();
      if(p && byPath[p]) renderModule(p, search.value.trim());
    }, 120);
  });
  search.addEventListener('keydown', function(e){
    if(e.key === 'Enter'){
      var first = document.querySelector('.item');
      if(first) location.hash = '#/' + first.dataset.p;
    }
  });

  document.getElementById('filters').addEventListener('click', function(e){
    var chip = e.target.closest('.chip');
    if(!chip) return;
    filter = chip.dataset.f;
    [].forEach.call(this.querySelectorAll('.chip'), function(c){
      c.classList.toggle('on', c === chip);
    });
    renderNav();
  });

  window.addEventListener('hashchange', route);

  var mainEl = document.getElementById('main');
  var toTop = document.getElementById('toTop');
  mainEl.addEventListener('scroll', function(){
    toTop.classList.toggle('show', mainEl.scrollTop > 400);
  });
  toTop.addEventListener('click', function(){ mainEl.scrollTo({top:0,behavior:'smooth'}); });
  document.getElementById('menuBtn').addEventListener('click', function(){
    document.getElementById('sidebar').classList.toggle('open');
  });
  // 窄屏下点内容区收起侧栏
  mainEl.addEventListener('click', function(){
    document.getElementById('sidebar').classList.remove('open');
  });

  // 键盘：/ 聚焦搜索
  document.addEventListener('keydown', function(e){
    if(e.key === '/' && document.activeElement !== search){
      e.preventDefault(); search.focus();
    }
  });

  route();
})();
</script>
</body>
</html>
"""


def build_html(data: dict, roots: list) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    # 防止 JSON 内容提前闭合 <script>
    payload = payload.replace("</", "<\\/")
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (TEMPLATE
            .replace("__DATA__", payload)
            .replace("__GENERATED__", f"生成于 {generated}")
            .replace("__ROOTS__", "扫描目录：" + " · ".join(roots)))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", default=DEFAULT_ROOTS,
                    help=f"要扫描的目录（默认 {DEFAULT_ROOTS}）")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help=f"输出 HTML 路径（默认 {DEFAULT_OUT}）")
    ap.add_argument("--no-private", action="store_true",
                    help="隐藏以下划线开头的函数/方法（默认展示 __init__）")
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out

    print(f"扫描目录: {args.roots}")
    data = collect(args.roots, show_private=not args.no_private)
    s = data["stats"]
    print(f"  模块 {s['modules']} · 行 {s['lines']:,} · 类 {s['classes']} · "
          f"方法 {s['methods']} · 函数 {s['functions']} · "
          f"CLI {s['cli_scripts']} 个脚本 / {s['cli_args']} 参数")
    if s["failed"]:
        print(f"  [WARN] {s['failed']} 个文件解析失败")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(data, args.roots), encoding="utf-8")
    size_kb = out.stat().st_size / 1024
    try:
        shown = out.relative_to(REPO_ROOT)
    except ValueError:
        shown = out
    print(f"-> {shown}  ({size_kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
