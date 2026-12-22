"""Build & Ed25519-sign the expanded jelLM Knowledge Pack Catalog (13 new packs: 2 Roblox + 11 Top AI Use Cases).

Outputs all compiled, 4KB-aligned, sanity-verified .kpkg files into `dist/kpkg_catalog/`
(plus copies the 4 existing core prebuilt packs there so the complete 17-pack catalog is in one place).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jellm.cluster.identity import NodeIdentity
from jellm.kpkg.package import MountedKpkg, compile_kpkg, verify_kpkg
from jellm.paths import KPKG_DIR, ensure_directories

CATALOG_OUT_DIR = ROOT / "dist" / "kpkg_catalog"

EXTENDED_PACKS = [
    # ==================== ROBLOX PACK 1 ====================
    {
        "package_id": "roblox-studio-luau-gamedev",
        "name": "Roblox Studio & Modern Luau Game Dev",
        "domain": "gamedev-roblox",
        "privacy": "shareable",
        "description": "Modern Roblox Studio & Luau scripting: task library, Server/Client RemoteEvent security, leaderstats, TweenService, CollectionService, DataStoreService, and playable Obby/Tycoon/Simulator/Round-Arena patterns.",
        "trigger_keywords": [
            "roblox", "roblox studio", "luau", "remoteevent", "remotefunction", "leaderstats",
            "obby", "tycoon", "simulator", "startergui", "serverscriptservice", "replicatedstorage",
            "tweenservice", "collectionservice", "datastoreservice", "humanoid",
        ],
        "sanity_checks": [
            {"query": "Why should Roblox Luau scripts use task.wait instead of wait?", "expect_substring": "task.wait"},
            {"query": "Where should authoritative game logic and anti-exploit validation live in Roblox Studio?", "expect_substring": "ServerScriptService"},
            {"query": "How do you create a leaderboard stage counter in Roblox?", "expect_substring": "leaderstats"},
        ],
        "documents": [
            {
                "title": "Modern Roblox Luau Architecture & Security",
                "source": "catalog:roblox-luau",
                "text": (
                    "# Roblox Studio Service Hierarchy & Modern Luau\n\n"
                    "Always place authoritative gameplay scripts, currency updates, combat damage, and DataStore saves inside `ServerScriptService` (`Script`). "
                    "Never trust client inputs sent over a `RemoteEvent` or `RemoteFunction` in `ReplicatedStorage` — always validate types, cooldowns, ranges, and ownership on the server.\n\n"
                    "Place UI controllers, camera effects, and `UserInputService` input listeners inside `StarterPlayer/StarterPlayerScripts` (`LocalScript`) or inside a `ScreenGui` in `StarterGui`.\n\n"
                    "Modern Luau best practices: always use `task.wait(n)`, `task.spawn(fn)`, and `task.delay(n, fn)` instead of deprecated `wait()`, `spawn()`, and `delay()`. "
                    "Use `Instance.new('Part')` and set properties BEFORE setting `part.Parent = workspace` for performance. Use `CollectionService:GetTagged('KillBrick')` instead of duplicating scripts inside 100 bricks."
                ),
            },
            {
                "title": "Core Playable Game Loops (Obby, Simulator, Tycoon, Arena)",
                "source": "catalog:roblox-luau",
                "text": (
                    "# Leaderstats, Checkpoints, Simulators & Round Systems\n\n"
                    "Leaderboards: Inside `Players.PlayerAdded`, create a `Folder` named `leaderstats` parented to `player`, then add `IntValue` objects like `Stage` or `Coins`.\n\n"
                    "Obby Checkpoints & Kill Bricks: Tag kill bricks with `KillBrick` via `CollectionService` and listen to `.Touched` on the server to set `humanoid.Health = 0` after verifying `Players:GetPlayerFromCharacter(hit.Parent)`. "
                    "For checkpoints, store each `SpawnLocation` or stage part's stage number in an Attribute (`part:SetAttribute('Stage', 3)`) and teleport players on `player.CharacterAdded` using `character:PivotTo(checkpoint.CFrame + Vector3.new(0, 4, 0))`.\n\n"
                    "Smooth Moving Platforms & Doors: Use `TweenService:Create(part, TweenInfo.new(2, Enum.EasingStyle.Sine, Enum.EasingDirection.InOut, -1, true), {CFrame = targetCFrame}):Play()` on anchored parts.\n\n"
                    "DataStoreService: Wrap `GetAsync` and `UpdateAsync` (preferred over `SetAsync`) in `pcall()`, save on `Players.PlayerRemoving`, and bind `game:BindToClose()` so data persists cleanly when a server shuts down."
                ),
            },
        ],
    },
    # ==================== ROBLOX PACK 2 ====================
    {
        "package_id": "roblox-rbxlx-world-builder",
        "name": "Roblox .rbxlx XML Place & Rojo Builder",
        "domain": "gamedev-roblox",
        "privacy": "shareable",
        "description": "Exact Roblox Studio .rbxlx XML place/model schema, CoordinateFrame & Color3uint8 encoding, GUI layouts, and Rojo default.project.json blueprints for generating importable Roblox games.",
        "trigger_keywords": [
            "rbxlx", "rbxmx", "rbxl", "rojo", "default.project.json", "coordinateframe",
            "color3uint8", "spawnlocation", "screengui", "roblox xml", "import roblox", "build roblox game",
        ],
        "sanity_checks": [
            {"query": "What XML root element does a Roblox Studio .rbxlx place file use?", "expect_substring": "<roblox"},
            {"query": "How is Color3uint8 encoded in a Roblox .rbxlx XML file?", "expect_substring": "0xFF"},
            {"query": "What project manifest file does Rojo use to sync Luau scripts into Roblox Studio?", "expect_substring": "default.project.json"},
        ],
        "documents": [
            {
                "title": "Roblox Studio .rbxlx XML Place File Schema",
                "source": "catalog:roblox-rbxlx",
                "text": (
                    "# Generating Importable .rbxlx Files for Roblox Studio\n\n"
                    "Roblox Studio natively opens plain-text XML place files with extension `.rbxlx` (`File -> Open from File...`). "
                    "Every `.rbxlx` file starts with `<roblox version=\"4\">` and contains top-level service `<Item class=\"Workspace\" referent=\"RBX0\">`, `Lighting`, `ReplicatedStorage`, `ServerScriptService`, `StarterGui`, and `StarterPlayer`.\n\n"
                    "Every `<Item>` needs a unique `referent` attribute (e.g., `RBX1`, `RBX2`) and a `<Properties>` block:\n"
                    "- String properties: `<string name=\"Name\">StartPlatform</string>`\n"
                    "- Protected Luau source inside `Script` / `LocalScript` / `ModuleScript`: `<ProtectedString name=\"Source\"><![CDATA[ ... ]]></ProtectedString>`\n"
                    "- Booleans: `<bool name=\"Anchored\">true</bool>`, `<bool name=\"CanCollide\">true</bool>`\n"
                    "- Size (`Vector3`): `<Vector3 name=\"size\"><X>12</X><Y>2</Y><Z>12</Z></Vector3>`\n"
                    "- Transform (`CoordinateFrame` for `CFrame`): `<CoordinateFrame name=\"CFrame\"><X>0</X><Y>5</Y><Z>0</Z><R00>1</R00><R01>0</R01><R02>0</R02><R10>0</R10><R11>1</R11><R12>0</R12><R20>0</R20><R21>0</R21><R22>1</R22></CoordinateFrame>`\n"
                    "- Color (`Color3uint8`): packed 32-bit unsigned integer `(0xFF << 24) | (R << 16) | (G << 8) | B` (for example bright red `255,0,0` is `4294901760`)."
                ),
            },
            {
                "title": "Rojo Project Blueprints & Studio Workflow",
                "source": "catalog:roblox-rbxlx",
                "text": (
                    "# Rojo default.project.json & Studio Import Checklist\n\n"
                    "For professional version-controlled Roblox projects, Rojo maps local folders to Roblox services via `default.project.json`:\n"
                    "- `src/server` (`*.server.luau`) -> `ServerScriptService`\n"
                    "- `src/client` (`*.client.luau`) -> `StarterPlayer.StarterPlayerScripts`\n"
                    "- `src/shared` (`*.luau` modules) -> `ReplicatedStorage.Shared`\n"
                    "Run `rojo build -o Game.rbxl` to compile a standalone binary place file or `rojo serve` to live-sync edits into Roblox Studio.\n\n"
                    "Importable Game Checklist: Always include at least one anchored `SpawnLocation` at `Y=2` so players don't fall into the void, anchor all static map `Part` instances (`Anchored=true`), use `UDim2` relative sizing for `ScreenGui` HUD elements so mobile and desktop screens scale cleanly, and test with `Play` (F5) in Studio."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 1: FULL-STACK WEB ====================
    {
        "package_id": "fullstack-web-typescript-react",
        "name": "Full-Stack Web: TypeScript, React & CSS",
        "domain": "web-development",
        "privacy": "shareable",
        "description": "Modern web engineering reference: TypeScript strict patterns, React 19 hooks & state, Next.js App Router, modern CSS Grid/Flexbox, Web Accessibility (WCAG), and REST API best practices.",
        "trigger_keywords": [
            "typescript", "javascript", "react", "nextjs", "next.js", "tailwind", "css", "html",
            "frontend", "web dev", "rest api", "fetch", "flexbox", "grid", "wcag", "dom",
        ],
        "sanity_checks": [
            {"query": "What is the difference between React Server Components and Client Components?", "expect_substring": "use client"},
            {"query": "How do you narrow a TypeScript union type safely?", "expect_substring": "discriminated"},
        ],
        "documents": [
            {
                "title": "TypeScript & React 19 Modern Patterns",
                "source": "catalog:web-ts-react",
                "text": (
                    "# TypeScript Strict Patterns & React 19\n\n"
                    "Prefer `unknown` over `any` at API boundaries and validate with runtime schemas (Zod/Valibot). Use discriminated unions (`type Result = { ok: true; data: T } | { ok: false; error: string }`) with exhaustive `switch` checks for bug-free state machines.\n\n"
                    "In React 19 / Next.js App Router, components default to Server Components (zero client JS bundle, direct DB/secret access). Add `'use client'` only at interactive leaf boundaries using `useState`, `useEffect`, or browser APIs.\n\n"
                    "Avoid unnecessary `useEffect` for derived state — compute derived values during render instead. Always clean up timers, `AbortController` fetches, and event listeners in effect cleanup functions."
                ),
            },
            {
                "title": "Modern CSS Layout, Accessibility & Performance",
                "source": "catalog:web-ts-react",
                "text": (
                    "# Responsive CSS, WCAG & Core Web Vitals\n\n"
                    "Use CSS Custom Properties (`--surface`, `--accent`) for effortless Dark/Light theming, `display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr))` for fluid card grids, and `min-width: 0` on flex children to prevent horizontal overflow.\n\n"
                    "Accessibility (WCAG AA): maintain >= 4.5:1 contrast for body text, use native `<button>` and `<label>` elements, preserve visible `:focus-visible` rings, and support Escape to close dialogs.\n\n"
                    "Core Web Vitals: optimize LCP (preload hero image, avoid render-blocking scripts), CLS (explicit width/height on images/embeds), and INP (keep event handlers lightweight)."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 2: SQL, EXCEL & DATA ANALYTICS ====================
    {
        "package_id": "sql-excel-data-analytics",
        "name": "SQL, Excel Formulas & Data Analytics",
        "domain": "data-analytics",
        "privacy": "shareable",
        "description": "High-frequency data analysis playbook: SQL CTEs, Window Functions, query indexing, Excel XLOOKUP/INDEX-MATCH/SUMIFS/Power Query, and clean KPI dashboard design.",
        "trigger_keywords": [
            "sql", "postgres", "sqlite", "excel", "spreadsheet", "xlookup", "vlookup", "pivot table",
            "power query", "window function", "cte", "group by", "kpi", "analytics", "csv",
        ],
        "sanity_checks": [
            {"query": "How do SQL ROW_NUMBER, RANK, and DENSE_RANK differ?", "expect_substring": "DENSE_RANK"},
            {"query": "Why is Excel XLOOKUP preferred over VLOOKUP?", "expect_substring": "XLOOKUP"},
        ],
        "documents": [
            {
                "title": "SQL Analytical Patterns & Query Performance",
                "source": "catalog:sql-excel",
                "text": (
                    "# SQL Window Functions, CTEs & Indexing\n\n"
                    "Structure complex queries with readable Common Table Expressions (`WITH daily_sales AS (...) SELECT ...`).\n\n"
                    "Window Functions (`OVER (PARTITION BY ... ORDER BY ...)`): `ROW_NUMBER()` assigns unique sequential numbers (1,2,3); `RANK()` leaves gaps on ties (1,1,3); `DENSE_RANK()` leaves no gaps (1,1,2). Use `LAG()` / `LEAD()` for period-over-period growth (`(rev - LAG(rev) OVER (ORDER BY month)) / NULLIF(LAG(rev) OVER (...), 0)`).\n\n"
                    "Always guard division with `NULLIF(denom, 0)`. For fast queries, index foreign keys and `WHERE` / `JOIN` columns, avoid wrapping indexed columns in functions (`WHERE created_at >= '2026-01-01'` instead of `WHERE YEAR(created_at) = 2026`), and inspect plans with `EXPLAIN ANALYZE`."
                ),
            },
            {
                "title": "Excel Modern Formulas & Clean Analytics",
                "source": "catalog:sql-excel",
                "text": (
                    "# Modern Excel Formulas (XLOOKUP, FILTER, SUMIFS)\n\n"
                    "Prefer `=XLOOKUP(lookup_val, lookup_array, return_array, \"Not Found\")` over `VLOOKUP`: it defaults to exact match, looks left or right, never breaks when columns are inserted, and includes a built-in not-found fallback.\n\n"
                    "Use `=SUMIFS(sum_range, crit_range1, crit1, ...)` and `=COUNTIFS(...)` for multi-condition rollups, and dynamic array formulas `=FILTER(A2:D100, (C2:C100=\"Active\")*(D2:D100>50))`, `=UNIQUE(...)`, and `=SORT(...)` for live dashboards.\n\n"
                    "Always format raw datasets as structured Excel Tables (`Ctrl+T`) so formulas auto-expand and Power Query refreshes cleanly."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 3: CLOUD, DEVOPS, DOCKER & GIT ====================
    {
        "package_id": "cloud-devops-docker-git",
        "name": "DevOps, Docker, Linux CLI & Git",
        "domain": "devops",
        "privacy": "shareable",
        "description": "Essential engineering operations reference: multi-stage Dockerfiles, Docker Compose, Git recovery & rebase workflows, GitHub Actions CI/CD, Linux CLI power tools, and HTTP/TLS debugging.",
        "trigger_keywords": [
            "docker", "dockerfile", "docker compose", "git", "rebase", "merge", "reflog", "linux",
            "bash", "ssh", "ci/cd", "github actions", "nginx", "systemd", "devops", "kubernetes",
        ],
        "sanity_checks": [
            {"query": "How do you recover a lost commit in Git after a bad reset?", "expect_substring": "reflog"},
            {"query": "Why use multi-stage builds in a Dockerfile?", "expect_substring": "multi-stage"},
        ],
        "documents": [
            {
                "title": "Git Workflows & Safe Recovery",
                "source": "catalog:devops-git",
                "text": (
                    "# Git Daily Craft & Rescue Commands\n\n"
                    "Recover almost any local mistake with `git reflog` — find the commit hash before a bad reset/rebase and restore with `git checkout -b rescue <hash>`.\n\n"
                    "Use `git switch -c feat/my-change` to branch cleanly, `git add -p` to stage hunks selectively, `git bisect` to binary-search which commit introduced a bug, and `git push --force-with-lease` (never bare `--force`) after rebasing a private feature branch.\n\n"
                    "Never commit `.env` files, private keys, or build artifacts — enforce `.gitignore` and secret scanning in CI."
                ),
            },
            {
                "title": "Docker Multi-Stage Builds, Compose & Linux Debugging",
                "source": "catalog:devops-git",
                "text": (
                    "# Production Docker & Linux Operations\n\n"
                    "Use multi-stage Dockerfiles (`FROM python:3.12-slim AS builder` -> copy only wheels/artifacts into a minimal runtime stage) to cut image size 5x–10x and eliminate build tools from production. Always run as a non-root `USER`, pin base image digests/versions, and order `COPY requirements.txt` + `pip install` before `COPY . .` to maximize layer cache hits.\n\n"
                    "Essential Linux debugging: `ss -tulpn` (open listening ports), `journalctl -u myservice -n 100 -f` (live systemd logs), `df -h` & `du -sh *` (disk usage), `curl -Iv https://example.com` (TLS/HTTP headers), and `rg` / `jq` for fast log slicing."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 4: WRITING, EDITING & COMMUNICATION ====================
    {
        "package_id": "writing-editing-communication",
        "name": "Writing, Editing & Executive Communication",
        "domain": "writing",
        "privacy": "shareable",
        "description": "High-impact writing playbook: BLUF executive briefs, crisp workplace emails, persuasive essays, active-voice editing checklist, tone calibration, and clear presentation storytelling.",
        "trigger_keywords": [
            "write", "rewrite", "edit", "proofread", "email", "memo", "executive brief", "essay",
            "tone", "bluf", "summary", "presentation", "speech", "grammar", "clarity",
        ],
        "sanity_checks": [
            {"query": "What does the BLUF framework stand for in executive writing?", "expect_substring": "Bottom Line Up Front"},
            {"query": "How do you tighten wordy prose during editing?", "expect_substring": "active voice"},
        ],
        "documents": [
            {
                "title": "BLUF Executive Structure & Clear Emails",
                "source": "catalog:writing-comms",
                "text": (
                    "# Bottom Line Up Front (BLUF) & High-Signal Emails\n\n"
                    "Busy readers scan before they read. Lead with BLUF (Bottom Line Up Front): state your decision, request, or key takeaway in the first 1–2 sentences, followed by 3 concise supporting bullets and explicit next steps with owners and deadlines.\n\n"
                    "For workplace emails: write a specific subject line (`Action needed by Fri: Q3 budget approval`), keep paragraphs to 2–3 lines, bold dates/questions, and make the call-to-action unmistakable.\n\n"
                    "When giving difficult feedback, use SBI (Situation -> Behavior -> Impact) to stay objective, kind, and actionable."
                ),
            },
            {
                "title": "Active-Voice Editing & Essay Craft",
                "source": "catalog:writing-comms",
                "text": (
                    "# Editing Checklist for Crisp, Compelling Prose\n\n"
                    "1. Prefer active voice (`The team launched the update` instead of `The update was launched by the team`).\n"
                    "2. Cut throat-clearing phrases (`It is important to note that`, `In order to` -> `To`, `Due to the fact that` -> `Because`).\n"
                    "3. Vary sentence length: pair a concrete complex sentence with a punchy short one.\n"
                    "4. For essays and persuasive pieces, use Claim -> Evidence -> Reasoning -> Counterargument -> Rebuttal so arguments feel balanced and ironclad."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 5: HOMEWORK, STEM & STUDY TUTOR ====================
    {
        "package_id": "homework-stem-study-tutor",
        "name": "Homework, STEM & Socratic Study Tutor",
        "domain": "education",
        "privacy": "shareable",
        "description": "Student-friendly (ages 10 through college) STEM & study guide: algebra, geometry, calculus, physics, chemistry, biology fundamentals, Feynman technique, and active-recall exam prep.",
        "trigger_keywords": [
            "homework", "study", "tutor", "algebra", "geometry", "calculus", "physics", "chemistry",
            "biology", "mitosis", "photosynthesis", "newton", "quadratic", "feynman", "flashcard", "exam",
        ],
        "sanity_checks": [
            {"query": "What is the Feynman Technique for learning hard topics?", "expect_substring": "plain"},
            {"query": "What is the quadratic formula for ax^2 + bx + c = 0?", "expect_substring": "b^2 - 4ac"},
        ],
        "documents": [
            {
                "title": "Evidence-Based Study Methods & Socratic Tutoring",
                "source": "catalog:stem-tutor",
                "text": (
                    "# How to Learn Faster & Retain More\n\n"
                    "Feynman Technique: Pick a concept, explain it in plain everyday language as if teaching an 11-year-old, identify where your explanation gets fuzzy, review the source, and simplify again with an analogy.\n\n"
                    "Active Recall & Spaced Repetition beat passive re-reading by 2x–3x: close the book, quiz yourself from memory, and review missed concepts at expanding intervals (Day 1, Day 3, Day 7, Day 21).\n\n"
                    "When tutoring homework: guide step-by-step, check units at every line, verify answers by plugging back into the original equation, and give a quick practice twin problem to lock in mastery."
                ),
            },
            {
                "title": "Core STEM Quick Reference (Math, Physics, Chem, Bio)",
                "source": "catalog:stem-tutor",
                "text": (
                    "# Essential STEM Formulas & Core Concepts\n\n"
                    "Algebra & Geometry: Slope-intercept `y = mx + b`; Quadratic formula `x = (-b +/- sqrt(b^2 - 4ac)) / (2a)`; Pythagorean theorem `a^2 + b^2 = c^2`; Circle area `pi*r^2`, circumference `2*pi*r`.\n\n"
                    "Physics: Kinematics `v = v0 + a*t`, `d = v0*t + 0.5*a*t^2`; Newton's Second Law `F = m*a`; Kinetic energy `KE = 0.5*m*v^2`; Ohm's Law `V = I*R`.\n\n"
                    "Chemistry & Biology: Ideal Gas Law `PV = nRT`; pH `< 7` acidic, `7` neutral, `> 7` basic; Photosynthesis converts CO2 + H2O + light into glucose + O2 in chloroplasts; Mitosis produces 2 identical diploid body cells whereas Meiosis produces 4 genetically unique haploid gametes."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 6: PERSONAL FINANCE & CAREER ====================
    {
        "package_id": "personal-finance-budgeting-career",
        "name": "Personal Finance, Career & Interviews",
        "domain": "finance-career",
        "privacy": "shareable",
        "description": "Educational personal finance & career toolkit: 50/30/20 budgeting, emergency funds, debt avalanche vs snowball, compound growth, STAR interview prep, and impact-driven resumes.",
        "trigger_keywords": [
            "budget", "finance", "saving", "emergency fund", "debt", "compound interest", "resume",
            "cover letter", "interview", "star method", "salary", "negotiation", "career", "401k", "roth",
        ],
        "sanity_checks": [
            {"query": "What is the difference between Debt Avalanche and Debt Snowball?", "expect_substring": "interest"},
            {"query": "What does the STAR interview method stand for?", "expect_substring": "Situation"},
        ],
        "documents": [
            {
                "title": "Personal Finance & Budgeting Fundamentals (Educational)",
                "source": "catalog:finance-career",
                "text": (
                    "# Practical Money Fundamentals (Educational — Not Financial Advice)\n\n"
                    "50/30/20 Rule of Thumb: allocate roughly 50% of take-home pay to Needs (housing, groceries, utilities, insurance), 30% to Wants, and 20% to Savings/Investing/Extra Debt Paydown.\n\n"
                    "Emergency Fund: build 3–6 months of essential expenses in a liquid high-yield savings account before taking market risk.\n\n"
                    "Debt Payoff Strategies: Debt Avalanche pays extra toward the highest-APR interest rate first (saves the most total money); Debt Snowball pays off the smallest balance first (maximizes psychological momentum).\n\n"
                    "Compound Growth: Rule of 72 estimates doubling time as `72 / annual_return_pct` (e.g., at 8% annual return, money roughly doubles every 9 years). Low-cost broad index funds minimize fee drag over decades."
                ),
            },
            {
                "title": "Impact Resumes, STAR Interviews & Negotiation",
                "source": "catalog:finance-career",
                "text": (
                    "# Career Accelerator Frameworks\n\n"
                    "Resume Bullets (XYZ Formula): 'Accomplished [X] as measured by [Y], by doing [Z]' — lead with strong verbs and concrete numbers (`Cut API latency 42% by adding Redis caching and SQL indexing`).\n\n"
                    "STAR Behavioral Interviews: Structure stories as **Situation** (brief context, 15%), **Task** (your responsibility, 15%), **Action** (exact steps YOU took, 50%), and **Result** (quantified outcome + lesson, 20%).\n\n"
                    "Salary Negotiation: Research market bands (Levels.fyi, Glassdoor, BLS), anchor on total compensation (base + bonus + equity + PTO), express enthusiasm first, and frame counter-offers around demonstrated market value."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 7: BUSINESS, MARKETING & SEO ====================
    {
        "package_id": "business-marketing-seo-strategy",
        "name": "Business Strategy, Marketing & SEO",
        "domain": "business-marketing",
        "privacy": "shareable",
        "description": "Growth & business execution playbook: positioning, AIDA/PAS copywriting, landing page conversion, technical & content SEO, SaaS metrics (CAC, LTV, Churn), and lean validation.",
        "trigger_keywords": [
            "marketing", "seo", "copywriting", "landing page", "startup", "business plan", "saas",
            "cac", "ltv", "churn", "positioning", "aida", "pas", "conversion", "growth", "launch",
        ],
        "sanity_checks": [
            {"query": "What is a healthy SaaS LTV to CAC ratio?", "expect_substring": "3:1"},
            {"query": "What does the PAS copywriting framework stand for?", "expect_substring": "Problem"},
        ],
        "documents": [
            {
                "title": "Positioning, Copywriting & Landing Page Conversion",
                "source": "catalog:biz-marketing",
                "text": (
                    "# Positioning & High-Converting Copywriting\n\n"
                    "Clear positioning answers 4 questions above the fold: Who is this for? What painful problem does it solve? How is it meaningfully different? What is the single next action?\n\n"
                    "Copywriting Frameworks: **PAS** (Problem -> Agitate -> Solution) works brilliantly for landing pages and ads; **AIDA** (Attention -> Interest -> Desire -> Action) structures longer launch pages and email sequences.\n\n"
                    "Lead with customer outcomes ('Launch private AI in 2 minutes') rather than feature lists alone, back claims with proof (benchmarks, demos, testimonials), and remove friction from the primary CTA."
                ),
            },
            {
                "title": "Technical SEO & Core Business Metrics",
                "source": "catalog:biz-marketing",
                "text": (
                    "# SEO Essentials & Unit Economics\n\n"
                    "SEO Foundations: match real search intent, put the primary keyword naturally in `<title>` (50–60 chars), `<h1>`, URL slug, and meta description; ship fast mobile pages, clean XML sitemap + `robots.txt`, internal links between pillar pages, and structured JSON-LD schema.\n\n"
                    "Core SaaS / Product Unit Economics: CAC (Customer Acquisition Cost), LTV (Lifetime Value = ARPU * Gross Margin / Monthly Churn), Payback Period (`CAC / Monthly Gross Profit`), and NRR (Net Revenue Retention > 100% signals expansion). A healthy benchmark LTV:CAC ratio is >= 3:1 with CAC payback under 12 months."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 8: CREATIVE WRITING & WORLDBUILDING ====================
    {
        "package_id": "creative-writing-worldbuilding-rpg",
        "name": "Creative Writing, Worldbuilding & RPG Design",
        "domain": "creative-writing",
        "privacy": "shareable",
        "description": "Fiction & tabletop RPG design toolkit: three-act & Save-the-Cat pacing, vivid dialogue, Sanderson's Laws of Magic, faction/worldbuilding matrices, and balanced D&D-style quest & encounter design.",
        "trigger_keywords": [
            "story", "novel", "fiction", "character", "dialogue", "worldbuilding", "magic system",
            "rpg", "dnd", "d&d", "dungeon", "campaign", "quest", "plot", "fantasy", "sci-fi",
        ],
        "sanity_checks": [
            {"query": "What is Sanderson's First Law of Magic in fantasy worldbuilding?", "expect_substring": "understand"},
            {"query": "How do you make fiction dialogue sound natural and distinct?", "expect_substring": "subtext"},
        ],
        "documents": [
            {
                "title": "Story Structure, Character Arcs & Dialogue",
                "source": "catalog:creative-rpg",
                "text": (
                    "# Narrative Craft & Scene Momentum\n\n"
                    "Every great scene turns on a value change (safety -> danger, trust -> suspicion) driven by Goal -> Conflict -> Outcome ('Yes, but...' or 'No, and furthermore...').\n\n"
                    "Character Depth: give every protagonist a Want (external objective), a Need (internal flaw to overcome), and a Ghost (past wound shaping their worldview).\n\n"
                    "Dialogue Craft: write with subtext — characters rarely say exactly what they feel directly. Differentiate voices through rhythm, vocabulary, and what each character notices first. Show emotions through physical action beats instead of overusing adverbs."
                ),
            },
            {
                "title": "Worldbuilding & Tabletop RPG Campaign Design",
                "source": "catalog:creative-rpg",
                "text": (
                    "# Magic Systems, Factions & Tabletop RPG Encounters\n\n"
                    "Sanderson's First Law of Magic: an author's ability to solve conflict satisfyingly with magic is directly proportional to how well the reader understands that magic's rules and costs. Limitations are always more interesting than powers.\n\n"
                    "Tabletop RPG (D&D / Pathfinder / Indie) Quest Design: prep **situations, not rigid scripts** — build 3 competing factions with clear goals, a ticking clock, 3 clues for every crucial secret (Rule of Three Clues), and dynamic combat arenas with elevation, cover, hazards, and non-kill win conditions (protect the ritual, escape the collapsing bridge, steal the key)."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 9: FITNESS, NUTRITION & SLEEP ====================
    {
        "package_id": "fitness-nutrition-sleep-wellness",
        "name": "Evidence-Based Fitness, Nutrition & Sleep",
        "domain": "wellness",
        "privacy": "shareable",
        "description": "Science-backed general wellness guide (non-medical): progressive overload strength training, Zone 2 + VO2max cardio, protein & macro fundamentals, and circadian sleep hygiene.",
        "trigger_keywords": [
            "workout", "fitness", "exercise", "strength", "hypertrophy", "cardio", "zone 2",
            "protein", "macros", "calories", "sleep", "circadian", "stretching", "recovery",
        ],
        "sanity_checks": [
            {"query": "What is progressive overload in strength training?", "expect_substring": "overload"},
            {"query": "What are evidence-based habits for better sleep hygiene?", "expect_substring": "circadian"},
        ],
        "documents": [
            {
                "title": "Strength Training & Cardio Foundations",
                "source": "catalog:fitness-wellness",
                "text": (
                    "# General Fitness Principles (Educational — Consult a Doctor for Medical Conditions)\n\n"
                    "Progressive Overload drives strength and muscle growth: gradually increase reps, weight, or control over weeks while maintaining strict form. Beginners thrive on 3 full-body sessions/week; intermediates often use Upper/Lower (4 days) or Push/Pull/Legs.\n\n"
                    "Weekly Volume Sweet Spot: 10–18 hard sets per major muscle group per week near 1–3 Reps in Reserve (RIR), prioritizing compound lifts (squat/hinge/push/pull/carry).\n\n"
                    "Cardiovascular Health: pair 120–180 minutes/week of conversational Zone 2 aerobic training (60–70% max HR) with 1 weekly high-intensity interval session to build VO2max."
                ),
            },
            {
                "title": "Nutrition Basics & Circadian Sleep Hygiene",
                "source": "catalog:fitness-wellness",
                "text": (
                    "# Practical Nutrition & Sleep Recovery\n\n"
                    "Energy balance governs weight change, while adequate protein (~1.4–2.0 g per kg of goal body weight for active adults), fiber (25–38 g/day from whole plants), and hydration drive satiety, recovery, and body composition.\n\n"
                    "Circadian Sleep Hygiene: anchor a consistent wake time 7 days/week, get 10–15 minutes of outdoor morning sunlight soon after waking, stop caffeine 8–10 hours before bed, dim overhead screens 60 minutes pre-sleep, and keep the bedroom cool (65–68°F / 18–20°C) and dark."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 10: COOKING & MEAL PREP ====================
    {
        "package_id": "cooking-mealprep-kitchen-science",
        "name": "Cooking, Meal Prep & Kitchen Science",
        "domain": "cooking",
        "privacy": "shareable",
        "description": "Everyday culinary reference: Salt-Fat-Acid-Heat flavor fixing, USDA safe internal cooking temperatures, smart ingredient substitutions, 30-minute dinner formulas, and batch meal prep.",
        "trigger_keywords": [
            "recipe", "cook", "cooking", "baking", "substitute", "meal prep", "dinner", "seasoning",
            "chicken temp", "steak temp", "sauce", "air fryer", "kitchen", "ingredients",
        ],
        "sanity_checks": [
            {"query": "What is the USDA safe internal temperature for cooked chicken?", "expect_substring": "165"},
            {"query": "How do you fix a dish that tastes flat or too heavy?", "expect_substring": "acid"},
        ],
        "documents": [
            {
                "title": "Flavor Balancing & USDA Food Safety Temperatures",
                "source": "catalog:cooking-science",
                "text": (
                    "# Salt, Fat, Acid, Heat & Safe Cooking Temps\n\n"
                    "Flavor Troubleshooting: If a dish tastes flat even after salting, add bright **acid** (squeeze of lemon/lime, splash of vinegar, or tomatoes). If it tastes too sour or spicy, balance with **fat** (butter, olive oil, yogurt) or a pinch of sweetness. Build deep umami via Maillard browning (dry meat thoroughly before searing in a hot pan), mushrooms, soy sauce, miso, or Parmesan.\n\n"
                    "USDA Safe Minimum Internal Temperatures: Poultry (chicken/turkey) **165°F (74°C)**; Ground beef/pork **160°F (71°C)**; Whole cuts of beef/pork/lamb **145°F (63°C)** with 3-minute rest; Fish **145°F (63°C)** (opaque and flakes easily)."
                ),
            },
            {
                "title": "Smart Substitutions & 30-Minute Meal Prep",
                "source": "catalog:cooking-science",
                "text": (
                    "# Kitchen Substitutions & Fast Weeknight Formulas\n\n"
                    "Quick Substitutions: 1 cup buttermilk = 1 cup milk + 1 tbsp lemon juice or vinegar (rest 5 min); 1 egg in baking = 1 tbsp ground flaxseed + 3 tbsp water; 1 tsp baking powder = 1/4 tsp baking soda + 1/2 tsp cream of tartar; fresh herbs to dried = 3:1 ratio (1 tbsp fresh = 1 tsp dried).\n\n"
                    "Modular Batch Meal Prep: Cook 2 proteins (sheet-pan roasted chicken thighs + spiced chickpeas), 2 bases (rice/quinoa + roasted veggies), and 2 bold sauces (tahini-lemon + chili-garlic) on Sunday to assemble 6 distinct meals in under 5 minutes all week."
                ),
            },
        ],
    },
    # ==================== TOP USE CASE 11: LEGAL, CONTRACTS & LICENSES ====================
    {
        "package_id": "legal-contracts-plain-english",
        "name": "Contracts, Leases & Software Licenses (Plain English)",
        "domain": "legal-literacy",
        "privacy": "shareable",
        "description": "Plain-English educational guide (not legal advice) for spotting key clauses in apartment leases, NDAs, freelance SOWs, employment agreements, and open-source software licenses (MIT/Apache/GPL).",
        "trigger_keywords": [
            "contract", "lease", "nda", "sow", "clause", "indemnity", "non-compete", "ip ownership",
            "mit license", "apache 2.0", "gpl", "open source license", "terms of service", "legal",
        ],
        "sanity_checks": [
            {"query": "What is the key difference between MIT, Apache 2.0, and GPLv3 software licenses?", "expect_substring": "copyleft"},
            {"query": "What red-flag clauses should freelancers check in a client contract?", "expect_substring": "IP"},
        ],
        "documents": [
            {
                "title": "Spotting Key Clauses in Leases, NDAs & Freelance Contracts",
                "source": "catalog:legal-literacy",
                "text": (
                    "# Plain-English Contract Checklist (Educational Only — Not Legal Advice)\n\n"
                    "Always consult a qualified attorney before signing high-stakes agreements. When reviewing everyday contracts, check these high-impact clauses:\n"
                    "1. **IP Ownership & Work-for-Hire:** Does the contract transfer only deliverables paid for, or overly broad rights to your pre-existing tools and side projects? Carve out 'Background IP'.\n"
                    "2. **Payment Terms & Kill Fee:** Specify milestone dates (e.g., Net-15/Net-30), late fees, and a termination/kill fee if the client cancels mid-project.\n"
                    "3. **Limitation of Liability & Indemnity:** Cap liability at fees paid under the agreement rather than unlimited exposure.\n"
                    "4. **Auto-Renewal & Notice Windows:** Mark calendar reminders 30–60 days before lease or SaaS auto-renewal cutoffs."
                ),
            },
            {
                "title": "Open-Source Software Licenses Quick Guide",
                "source": "catalog:legal-literacy",
                "text": (
                    "# Open-Source Software Licenses (MIT, Apache 2.0, BSD, GPL)\n\n"
                    "**Permissive Licenses (MIT, BSD 2/3-Clause, Apache 2.0):** Allow commercial use, modification, and closed-source distribution as long as copyright/license notices are preserved. **Apache 2.0** additionally includes an explicit patent grant and patent retaliation clause.\n\n"
                    "**Copyleft Licenses (GPLv3, AGPLv3):** Require derivative works distributed to users (or served over a network in AGPLv3) to also be released under the same GPL license with source code.\n\n"
                    "**Weak Copyleft (LGPL, MPL 2.0):** Modifications to the licensed library/files themselves must stay open, while larger proprietary apps linking to them can remain closed-source."
                ),
            },
        ],
    },
]


def main() -> int:
    ensure_directories()
    CATALOG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    identity = NodeIdentity()

    summary: list[dict] = []

    # 1. Include the 4 existing core prebuilt packs into CATALOG_OUT_DIR
    core_names = [
        "python-312-315-modern.kpkg",
        "local-ai-ml-engineering.kpkg",
        "cybersecurity-privacy-hygiene.kpkg",
        "productivity-systems-math.kpkg",
    ]
    for cname in core_names:
        src = KPKG_DIR / cname
        if src.exists():
            dst = CATALOG_OUT_DIR / cname
            shutil.copy2(src, dst)
            v = verify_kpkg(dst)
            mf = v["manifest"]
            summary.append({
                "category": "Core Performance Pack",
                "filename": cname,
                "name": mf.get("name", cname),
                "domain": mf.get("domain", "general"),
                "description": mf.get("description", ""),
                "size_kb": round(dst.stat().st_size / 1024, 1),
                "sanity": "verified",
            })

    # 2. Compile, sign, verify, and sanity-test all 13 new packs
    for spec in EXTENDED_PACKS:
        fname = f"{spec['package_id']}.kpkg"
        out_path = CATALOG_OUT_DIR / fname
        res = compile_kpkg(
            output_path=out_path,
            package_id=spec["package_id"],
            name=spec["name"],
            description=spec["description"],
            identity=identity,
            documents=spec["documents"],
            trigger_keywords=spec["trigger_keywords"],
            base_model_family="qwen3-4b",
            sanity_checks=spec["sanity_checks"],
            domain=spec["domain"],
            privacy=spec["privacy"],
        )
        # Verify signature + 4KB alignment + live mmap sanity checks
        v = verify_kpkg(out_path)
        assert v["page_aligned_4kb"], f"{fname} not 4KB aligned!"
        m = MountedKpkg(out_path)
        try:
            passed = 0
            for chk in spec["sanity_checks"]:
                hits = m.search_hybrid_rrf(chk["query"], top_k=3)
                joined = " ".join(h["content"] for h in hits).lower()
                if chk["expect_substring"].lower() in joined:
                    passed += 1
            total = len(spec["sanity_checks"])
            assert passed == total, f"Sanity check failed on {fname}: {passed}/{total}"
        finally:
            m.close()

        cat = "Roblox Studio Pack" if spec["domain"] == "gamedev-roblox" else "Top AI Use Case Pack"
        size_kb = round(out_path.stat().st_size / 1024, 1)
        chunks_n = res.get("chunk_count") or res.get("chunks") or res.get("manifest", {}).get("components", {}).get("rag", {}).get("chunks", "?")
        print(f"OK [{cat}] {fname} ({size_kb} KB, chunks={chunks_n}, sanity={passed}/{total})", flush=True)
        summary.append({
            "category": cat,
            "filename": fname,
            "name": spec["name"],
            "domain": spec["domain"],
            "description": spec["description"],
            "size_kb": size_kb,
            "sanity": f"{passed}/{total}",
        })

        # Also install the 2 Roblox packs directly into data/kpkg/ so jelLM has them ready immediately!
        if spec["domain"] == "gamedev-roblox":
            shutil.copy2(out_path, KPKG_DIR / fname)

    # Write clean README index inside the catalog folder
    readme_lines = [
        "# jelLM Knowledge Packs (`.kpkg`) Catalog",
        "",
        "Every `.kpkg` file in this folder is **Ed25519 cryptographically signed**, **4KB memory-aligned**, and **100% offline-ready**.",
        "",
        "## How to Use Any Pack in jelLM",
        "1. Open **jelLM**.",
        "2. **Drag and drop** any `.kpkg` file right onto the **Chat** window (or go to **Knowledge Packs -> Import .kpkg**).",
        "3. jelLM automatically verifies the signature, turns the pack **ON**, and trains its local memory on it!",
        "",
        "## Included Packs (17 Total)",
        "",
        "| Category | Pack Name | File | Size | Description |",
        "|---|---|---|---:|---|",
    ]
    for s in summary:
        readme_lines.append(
            f"| {s['category']} | **{s['name']}** | `{s['filename']}` | {s['size_kb']} KB | {s['description']} |"
        )
    (CATALOG_OUT_DIR / "README-Knowledge-Packs.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    (CATALOG_OUT_DIR / "kpkg-catalog.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nBUILT & VERIFIED {len(summary)} TOTAL .kpkg PACKS in {CATALOG_OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
