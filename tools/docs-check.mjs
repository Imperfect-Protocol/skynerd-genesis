#!/usr/bin/env node
/**
 * Documentation quality gates for docs/documentation.
 *
 * Modes:
 *   node tools/docs-check.mjs            # lint + links + spell
 *   node tools/docs-check.mjs --lint
 *   node tools/docs-check.mjs --links
 *   node tools/docs-check.mjs --spell
 */
import { readFileSync, readdirSync, statSync, existsSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const DOC_ROOT = join(REPO, "docs", "documentation");
const DICTIONARY_FILE = join(REPO, "tools", "docs-dictionary.txt");

function walkMarkdown(dir) {
  const out = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) out.push(...walkMarkdown(full));
    else if (entry.endsWith(".md")) out.push(full);
  }
  return out.sort();
}

function stripCode(text) {
  return text
    .replace(/```[\s\S]*?```/g, "")
    .replace(/~~~[\s\S]*?~~~/g, "");
}

function stripInlineCode(text) {
  return text.replace(/`[^`]*`/g, "");
}

function slugify(heading) {
  return heading
    .toLowerCase()
    .replace(/<[^>]+>/g, "")
    .replace(/[^\p{L}\p{N}\s-]/gu, "")
    .trim()
    .replace(/\s+/g, "-");
}

function headingsOf(text) {
  const headings = [];
  let inFence = false;
  for (const line of text.split(/\r?\n/)) {
    if (/^\s*(```|~~~)/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const match = /^(#{1,6})\s+(.*?)\s*#*\s*$/.exec(line);
    if (match) headings.push({ level: match[1].length, text: match[2] });
  }
  return headings;
}

function checkLint(files) {
  const errors = [];
  const requiredMeta = [
    "**Abstract:**", "**Status:**", "**Version:**",
    "**Last reviewed:**", "**Audience:**", "**Related:**",
  ];
  for (const file of files) {
    const rel = relative(REPO, file);
    const text = readFileSync(file, "utf8");
    if (!text.endsWith("\n")) errors.push(`${rel}: missing final newline`);
    if (/[ \t]+$/m.test(text)) errors.push(`${rel}: trailing whitespace`);
    for (const token of ["TODO", "FIXME", "TBD", "XXX"]) {
      if (new RegExp(`\\b${token}\\b`).test(text)) {
        errors.push(`${rel}: forbidden placeholder token ${token}`);
      }
    }
    for (const meta of requiredMeta) {
      if (!text.includes(meta)) errors.push(`${rel}: missing ${meta}`);
    }
    const headings = headingsOf(text);
    const h1 = headings.filter((heading) => heading.level === 1);
    if (h1.length !== 1) {
      errors.push(`${rel}: expected exactly one H1, found ${h1.length}`);
    }
    let previous = 0;
    for (const heading of headings) {
      if (previous > 0 && heading.level > previous + 1) {
        errors.push(`${rel}: heading level jump from H${previous} to H${heading.level}`);
      }
      previous = heading.level;
    }
  }
  return errors;
}

function linkTargets(text) {
  const cleaned = stripCode(text).replace(/`[^`]*`/g, "");
  const targets = [];
  const regex = /!?\[[^\]]*\]\(([^)]+)\)/g;
  let match;
  while ((match = regex.exec(cleaned)) !== null) {
    let target = match[1].trim();
    if (target.startsWith("<") && target.endsWith(">")) {
      target = target.slice(1, -1);
    }
    const titleIndex = target.search(/\s+"[^"]*"$/);
    if (titleIndex >= 0) target = target.slice(0, titleIndex).trim();
    targets.push(target);
  }
  return targets;
}

function checkLinks(files) {
  const errors = [];
  const headingCache = new Map();
  const headingsFor = (file) => {
    if (!headingCache.has(file)) {
      headingCache.set(file, new Set(
        headingsOf(readFileSync(file, "utf8")).map((h) => slugify(h.text))));
    }
    return headingCache.get(file);
  };
  for (const file of files) {
    const rel = relative(REPO, file);
    const text = readFileSync(file, "utf8");
    for (const target of linkTargets(text)) {
      if (/^(https?:|mailto:)/i.test(target)) {
        if (!/^https:\/\//.test(target) && !/^mailto:/.test(target)) {
          errors.push(`${rel}: insecure or unsupported external link ${target}`);
        }
        continue;
      }
      if (target.startsWith("#")) {
        const anchor = target.slice(1);
        if (!headingsFor(file).has(anchor)) {
          errors.push(`${rel}: missing anchor ${target}`);
        }
        continue;
      }
      const hash = target.indexOf("#");
      const pathPart = hash >= 0 ? target.slice(0, hash) : target;
      const anchor = hash >= 0 ? target.slice(hash + 1) : null;
      const resolved = resolve(dirname(file), decodeURI(pathPart));
      if (!resolved.startsWith(REPO + sep) && resolved !== REPO) {
        errors.push(`${rel}: link escapes repository: ${target}`);
        continue;
      }
      if (!existsSync(resolved)) {
        errors.push(`${rel}: broken link ${target}`);
        continue;
      }
      if (anchor !== null) {
        if (!resolved.endsWith(".md")) {
          errors.push(`${rel}: anchor on non-markdown link ${target}`);
        } else if (!headingsFor(resolved).has(anchor)) {
          errors.push(`${rel}: missing anchor ${target}`);
        }
      }
    }
  }
  return errors;
}

function loadDictionary() {
  const words = new Set();
  const system = "/usr/share/dict/words";
  if (existsSync(system)) {
    for (const word of readFileSync(system, "utf8").split(/\r?\n/)) {
      if (word.trim().length > 0) words.add(word.trim().toLowerCase());
    }
  }
  if (existsSync(DICTIONARY_FILE)) {
    for (const line of readFileSync(DICTIONARY_FILE, "utf8").split(/\r?\n/)) {
      const word = line.replace(/#.*$/, "").trim().toLowerCase();
      if (word.length > 0) words.add(word);
    }
  }
  return words;
}

function splitCamel(word) {
  return word
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
    .split(/\s+/)
    .filter((part) => part.length > 0);
}

function spellWords(text) {
  const cleaned = stripCode(text)
    .replace(/`[^`]*`/g, " ")
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/https?:\/\/\S+/g, " ")
    .replace(/<[^>]+>/g, " ");
  const words = [];
  const regex = /[A-Za-z][A-Za-z'’-]*/g;
  let match;
  while ((match = regex.exec(cleaned)) !== null) {
    const raw = match[0].replace(/[’']s$/i, "").replace(/[-–]+$/g, "");
    for (const part of splitCamel(raw)) {
      if (part.length <= 1) continue;
      words.push(part.toLowerCase());
    }
  }
  return words;
}

function baseForms(word) {
  const forms = [];
  const add = (value) => {
    if (value.length > 1 && value !== word) forms.push(value);
  };
  if (word.endsWith("ies") && word.length > 4) add(word.slice(0, -3) + "y");
  if (word.endsWith("ied") && word.length > 4) add(word.slice(0, -3) + "y");
  if (word.endsWith("ing") && word.length > 4) {
    const stem = word.slice(0, -3);
    add(stem);
    add(stem + "e");
    if (stem.length > 2 && stem.at(-1) === stem.at(-2)) add(stem.slice(0, -1));
  }
  if (word.endsWith("ed") && word.length > 3) {
    const stem = word.slice(0, -2);
    add(stem);
    add(stem + "e");
    if (stem.length > 2 && stem.at(-1) === stem.at(-2)) add(stem.slice(0, -1));
  }
  if (word.endsWith("es") && word.length > 3) add(word.slice(0, -2));
  if (word.endsWith("s") && word.length > 2) add(word.slice(0, -1));
  if (word.endsWith("ly") && word.length > 3) {
    add(word.slice(0, -2));
    if (word.endsWith("ily")) add(word.slice(0, -3) + "y");
  }
  if (word.endsWith("er") && word.length > 3) add(word.slice(0, -2));
  if (word.endsWith("est") && word.length > 4) add(word.slice(0, -3));
  if (word.endsWith("ment") && word.length > 5) add(word.slice(0, -4));
  if (word.endsWith("ness") && word.length > 5) add(word.slice(0, -4));
  return forms;
}

function knownWord(word, dictionary) {
  if (word.length <= 2) return true;
  if (dictionary.has(word)) return true;
  if (/\d/.test(word)) return true;
  if (word.includes("-")) {
    return word.split(/[-–]/).every((part) =>
      part.length === 0 || knownWord(part, dictionary));
  }
  return baseForms(word).some((form) => knownWord(form, dictionary));
}

function checkSpell(files) {
  const errors = [];
  const dictionary = loadDictionary();
  const seen = new Map();
  for (const file of files) {
    const rel = relative(REPO, file);
    const text = readFileSync(file, "utf8");
    for (const word of spellWords(text)) {
      if (knownWord(word, dictionary)) continue;
      if (!seen.has(word)) seen.set(word, new Set());
      seen.get(word).add(rel);
    }
  }
  for (const [word, locations] of [...seen.entries()].sort()) {
    errors.push(`unknown word "${word}" in ${[...locations].join(", ")}`);
  }
  return errors;
}

const files = walkMarkdown(DOC_ROOT);
const args = process.argv.slice(2);
const modes = args.length === 0 ? ["lint", "links", "spell"]
  : args.map((arg) => arg.replace(/^--/, ""));
let failed = false;
for (const mode of modes) {
  let errors;
  if (mode === "lint") errors = checkLint(files);
  else if (mode === "links") errors = checkLinks(files);
  else if (mode === "spell") errors = checkSpell(files);
  else {
    console.error(`docs-check: unknown mode ${mode}`);
    process.exit(2);
  }
  if (errors.length > 0) {
    failed = true;
    console.error(`docs-check: ${mode} failed with ${errors.length} issue(s)`);
    for (const error of errors.slice(0, 200)) console.error(`  ${error}`);
    if (errors.length > 200) console.error(`  ... ${errors.length - 200} more`);
  } else {
    console.log(`docs-check: ${mode} OK (${files.length} files)`);
  }
}
process.exit(failed ? 1 : 0);
