/* jelSI Modular Offline Markdown, LaTeX Math & Table Renderer (zero external dependencies). */
(() => {
  "use strict";

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const _LATEX_SYMBOLS = {
    alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", varepsilon: "ε",
    zeta: "ζ", eta: "η", theta: "θ", vartheta: "ϑ", iota: "ι", kappa: "κ",
    lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", varpi: "ϖ", rho: "ρ",
    sigma: "σ", tau: "τ", upsilon: "υ", phi: "φ", varphi: "φ", chi: "χ",
    psi: "ψ", omega: "ω", Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ",
    Xi: "Ξ", Pi: "Π", Sigma: "Σ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
    times: "×", cdot: "·", div: "÷", pm: "±", mp: "∓", approx: "≈", sim: "∼",
    simeq: "≃", equiv: "≡", neq: "≠", ne: "≠", leq: "≤", le: "≤", geq: "≥", ge: "≥",
    ll: "≪", gg: "≫", propto: "∝", infty: "∞", sum: "∑", prod: "∏", int: "∫",
    oint: "∮", partial: "∂", nabla: "∇", to: "→", rightarrow: "→", leftarrow: "←",
    leftrightarrow: "↔", Rightarrow: "⇒", Leftarrow: "⇐", Leftrightarrow: "⇔",
    iff: "⇔", implies: "⇒", mapsto: "↦", in: "∈", notin: "∉", subset: "⊂",
    subseteq: "⊆", supset: "⊃", supseteq: "⊇", cup: "∪", cap: "∩", emptyset: "∅",
    forall: "∀", exists: "∃", neg: "¬", land: "∧", lor: "∨", circ: "°", degree: "°",
    angle: "∠", perp: "⊥", parallel: "∥", ldots: "…", cdots: "⋯", vdots: "⋮",
    quad: "\u2003", qquad: "\u2003\u2003", ";": "\u2005", ",": "\u2006", ":": "\u2005", "!": "",
    "%": "%", "$": "$", "&": "&", "#": "#", "_": "_", "{": "{", "}": "}",
  };

  const _LATEX_FUNCS = new Set([
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "log", "ln", "exp", "lim", "sup", "inf",
    "max", "min", "arg", "det", "dim", "gcd", "lcm", "deg", "mod",
  ]);

  function _readLatexGroup(s, pos) {
    while (pos < s.length && /\s/.test(s[pos])) pos++;
    if (pos >= s.length) return ["", pos];
    if (s[pos] === "{") {
      let depth = 1;
      let i = pos + 1;
      while (i < s.length && depth > 0) {
        if (s[i] === "\\" && i + 1 < s.length) { i += 2; continue; }
        if (s[i] === "{") depth++;
        else if (s[i] === "}") depth--;
        i++;
      }
      return [s.slice(pos + 1, Math.max(pos + 1, i - 1)), i];
    }
    if (s[pos] === "\\") {
      const m = s.slice(pos).match(/^\\([A-Za-z]+|.)/);
      if (m) return [m[0], pos + m[0].length];
    }
    return [s[pos], pos + 1];
  }

  function _texToHtml(tex) {
    const s = String(tex || "").trim();
    let out = "";
    let i = 0;
    while (i < s.length) {
      const ch = s[i];
      if (ch === "\\") {
        const nxt = s[i + 1] || "";
        if (nxt === "\\") { out += "<br/>"; i += 2; continue; }
        if (nxt && !/[A-Za-z]/.test(nxt)) {
          out += esc(_LATEX_SYMBOLS[nxt] !== undefined ? _LATEX_SYMBOLS[nxt] : nxt);
          i += 2;
          continue;
        }
        const m = s.slice(i + 1).match(/^[A-Za-z]+/);
        const cmd = m ? m[0] : "";
        i += 1 + cmd.length;

        if (cmd === "frac" || cmd === "dfrac" || cmd === "tfrac") {
          const [num, p1] = _readLatexGroup(s, i);
          const [den, p2] = _readLatexGroup(s, p1);
          i = p2;
          out += `<span class="m-frac"><span class="m-num">${_texToHtml(num)}</span><span class="m-den">${_texToHtml(den)}</span></span>`;
          continue;
        }
        if (cmd === "sqrt") {
          let idxHtml = "";
          let p = i;
          while (p < s.length && /\s/.test(s[p])) p++;
          if (s[p] === "[") {
            const close = s.indexOf("]", p + 1);
            if (close > p) {
              idxHtml = `<sup class="m-root-idx">${_texToHtml(s.slice(p + 1, close))}</sup>`;
              p = close + 1;
            }
          }
          const [rad, p2] = _readLatexGroup(s, p);
          i = p2;
          out += `${idxHtml}<span class="m-sqrt"><span class="m-rad-sign">√</span><span class="m-rad-body">${_texToHtml(rad)}</span></span>`;
          continue;
        }
        if (cmd === "text" || cmd === "textrm" || cmd === "mathrm" || cmd === "operatorname") {
          const [txt, p1] = _readLatexGroup(s, i);
          i = p1;
          out += `<span class="m-text">${esc(txt)}</span>`;
          continue;
        }
        if (cmd === "textbf" || cmd === "mathbf" || cmd === "boldsymbol") {
          const [txt, p1] = _readLatexGroup(s, i);
          i = p1;
          out += `<strong class="m-bold">${_texToHtml(txt)}</strong>`;
          continue;
        }
        if (cmd === "left" || cmd === "right") {
          while (i < s.length && /\s/.test(s[i])) i++;
          const d = s[i] || "";
          if (d === ".") { i++; continue; }
          if (d === "\\") {
            const dm = s.slice(i + 1).match(/^([A-Za-z]+|.)/);
            if (dm) {
              const sym = _LATEX_SYMBOLS[dm[1]] ?? dm[1];
              out += `<span class="m-delim">${esc(sym)}</span>`;
              i += 1 + dm[0].length;
              continue;
            }
          }
          if (d) { out += `<span class="m-delim">${esc(d)}</span>`; i++; }
          continue;
        }
        if (_LATEX_FUNCS.has(cmd)) {
          out += `<span class="m-fn">${esc(cmd)}</span>`;
          continue;
        }
        if (_LATEX_SYMBOLS[cmd] !== undefined) {
          out += `<span class="m-op">${esc(_LATEX_SYMBOLS[cmd])}</span>`;
          continue;
        }
        out += `<span class="m-text">${esc(cmd)}</span>`;
        continue;
      }

      if (ch === "^") {
        const [sup, p1] = _readLatexGroup(s, i + 1);
        i = p1;
        if (sup.trim() === "\\circ" || sup.trim() === "\\degree") {
          out += "°";
        } else {
          out += `<sup>${_texToHtml(sup)}</sup>`;
        }
        continue;
      }
      if (ch === "_") {
        const [sub, p1] = _readLatexGroup(s, i + 1);
        i = p1;
        out += `<sub>${_texToHtml(sub)}</sub>`;
        continue;
      }
      if (ch === "{") {
        const [grp, p1] = _readLatexGroup(s, i);
        i = p1;
        out += _texToHtml(grp);
        continue;
      }
      if (ch === "}") { i++; continue; }
      if ("=+-<>".includes(ch)) {
        out += `<span class="m-bin"> ${esc(ch)} </span>`;
        i++;
        continue;
      }
      out += esc(ch);
      i++;
    }
    return out;
  }

  function renderLatexMath(tex, displayMode = false) {
    const inner = _texToHtml(tex);
    return displayMode
      ? `<div class="math-block" role="math">${inner}</div>`
      : `<span class="math-inline" role="math">${inner}</span>`;
  }

  function renderMarkdown(rawText) {
    const src = String(rawText || "");
    const blocks = [];
    const stash = (htmlFrag) => {
      const idx = blocks.length;
      blocks.push(htmlFrag);
      return `@@MDBLOCK_${idx}@@`;
    };

    let html = src.replace(/```(\w*)\n([\s\S]*?)```/g, (_m, lang, code) =>
      stash(`<pre><button type="button" class="code-copy-btn" data-code="${esc(code)}">Copy</button><code class="lang-${esc(lang)}">${esc(code)}</code></pre>`)
    );
    html = html.replace(/`([^`\n]+)`/g, (_m, code) => stash(`<code>${esc(code)}</code>`));
    html = html.replace(/\$\$([\s\S]+?)\$\$/g, (_m, tex) => `\n\n${stash(renderLatexMath(tex, true))}\n\n`);
    html = html.replace(/\\\[([\s\S]+?)\\\]/g, (_m, tex) => `\n\n${stash(renderLatexMath(tex, true))}\n\n`);
    html = html.replace(/\\\((.+?)\\\)/g, (_m, tex) => stash(renderLatexMath(tex, false)));
    html = html.replace(/(?<!\\)\$([^\n$]{1,180}?)(?<!\\)\$/g, (full, tex) => {
      const t = tex.trim();
      if (!t) return full;
      if (/^\d[\d,.]*(?:\s+(?:to|and|or|per|million|billion|thousand|k|m|b)\b|\s*$)/i.test(t) && !/[\\^_=+\-*/<>]/.test(t)) {
        return full;
      }
      return stash(renderLatexMath(t, false));
    });

    html = esc(html);
    html = html.replace(
      /(?:^|\n)((?:\|[^\n]+\|\n)(?:\|[\s:|-]+\|\n)(?:\|[^\n]+\|(?:\n|$))+)/g,
      (_m, tblBlock) => {
        const rows = tblBlock.trim().split("\n").map((r) => r.trim());
        if (rows.length < 2) return tblBlock;
        const parseCells = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        const headers = parseCells(rows[0]);
        const bodyRows = rows.slice(2).map(parseCells);
        const thead = `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>`;
        const tbody = `<tbody>${bodyRows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>`;
        return `\n\n${stash(`<div class="md-table-wrap"><table class="md-table">${thead}${tbody}</table></div>`)}\n\n`;
      }
    );

    html = html.replace(/^#### (.+)$/gm, "<h4>$1</h4>");
    html = html.replace(/^### (.+)$/gm, "<h3>$1</h3>");
    html = html.replace(/^## (.+)$/gm, "<h2>$1</h2>");
    html = html.replace(/^# (.+)$/gm, "<h1>$1</h1>");
    html = html.replace(/^---+$/gm, "<hr/>");
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");
    html = html.replace(/^\s*\d+\.\s+(.+)$/gm, "<oli>$1</oli>");
    html = html.replace(/(<oli>[\s\S]*?<\/oli>(?:\n<oli>[\s\S]*?<\/oli>)*)/g, (m) => `<ol>${m.replace(/<\/?oli>/g, (t) => (t === "<oli>" ? "<li>" : "</li>"))}</ol>`);
    html = html.replace(/^\s*[-*]\s+(.+)$/gm, "<li>$1</li>");
    html = html.replace(/(<li>[\s\S]*?<\/li>)/g, "<ul>$1</ul>").replace(/<\/ul>\s*<ul>/g, "");
    html = html.replace(/<ol><ul>([\s\S]*?)<\/ul><\/ol>/g, "<ol>$1</ol>");

    html = html
      .split(/\n{2,}/)
      .map((para) => {
        const t = para.trim();
        if (!t) return "";
        if (t.startsWith("<h") || t.startsWith("<ul") || t.startsWith("<ol") || t.startsWith("<hr") || /^@@MDBLOCK_\d+@@$/.test(t)) return t;
        return `<p>${t.replace(/\n/g, "<br/>")}</p>`;
      })
      .join("");

    for (let pass = 0; pass < 2; pass++) {
      html = html.replace(/@@MDBLOCK_(\d+)@@/g, (_m, idx) => blocks[Number(idx)] || "");
    }
    return html;
  }

  window.jelSIMarkdown = { renderLatexMath, renderMarkdown };
})();
