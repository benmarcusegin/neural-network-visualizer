// Byte-level BPE tokenizer that reads a Hugging Face tokenizer.json (GPT-2 / SmolLM style).
// Text -> bytes -> printable characters -> merge the most frequent pairs -> token ids.

const GPT2_SPLIT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

// GPT-2's reversible byte <-> printable unicode mapping
function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  }
  const enc = new Array(256), dec = new Map();
  bs.forEach((b, i) => { enc[b] = String.fromCodePoint(cs[i]); dec.set(String.fromCodePoint(cs[i]), b); });
  return { enc, dec };
}
const BYTE_MAP = bytesToUnicode();
const utf8 = new TextEncoder();

export class Tokenizer {
  constructor(json) {
    const m = json.model;
    if (m.type !== 'BPE') throw new Error(`Unsupported tokenizer model: ${m.type}`);
    this.vocab = new Map(Object.entries(m.vocab));
    this.idToToken = [];
    for (const [t, i] of this.vocab) this.idToToken[i] = t;
    this.ranks = new Map();
    m.merges.forEach((mg, r) => this.ranks.set(Array.isArray(mg) ? mg.join(' ') : mg, r));
    this.added = (json.added_tokens || []).slice().sort((a, b) => b.content.length - a.content.length);
    for (const a of this.added) this.idToToken[a.id] = a.content;
    this.specialIds = new Set(this.added.filter((a) => a.special).map((a) => a.id));
    this.splitDigits = JSON.stringify(json.pre_tokenizer || {}).includes('"individual_digits":true');
    this.cache = new Map();
    this.size = this.idToToken.length;
  }

  static async load(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`Could not load tokenizer (${r.status})`);
    return new Tokenizer(await r.json());
  }

  tokenId(text) {
    const a = this.added.find((t) => t.content === text);
    return a ? a.id : this.vocab.get(text);
  }

  /** Text (may contain special tokens like <|im_start|>) -> ids */
  encode(text) {
    const ids = [];
    for (const part of this.splitAdded(text)) {
      if (typeof part === 'number') ids.push(part);
      else for (const piece of this.preTokenize(part)) ids.push(...this.bpe(piece));
    }
    return ids;
  }

  splitAdded(text) {
    const out = [];
    let i = 0, start = 0;
    while (i < text.length) {
      const a = this.added.find((t) => text.startsWith(t.content, i));
      if (a) {
        if (i > start) out.push(text.slice(start, i));
        out.push(a.id);
        i += a.content.length;
        start = i;
      } else i++;
    }
    if (start < text.length) out.push(text.slice(start));
    return out;
  }

  preTokenize(text) {
    // Digits(individual_digits) first: each digit becomes its own piece
    const chunks = this.splitDigits ? text.split(/(\p{Nd})/u).filter((s) => s.length) : [text];
    const pieces = [];
    for (const c of chunks) {
      const words = c.match(GPT2_SPLIT) || [];
      for (const w of words) {
        let s = '';
        for (const b of utf8.encode(w)) s += BYTE_MAP.enc[b];
        pieces.push(s);
      }
    }
    return pieces;
  }

  bpe(word) {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1];
      const merged = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { merged.push(a + b); i++; }
        else merged.push(parts[i]);
      }
      parts = merged;
    }
    const ids = parts.map((p) => {
      const id = this.vocab.get(p);
      if (id === undefined) throw new Error(`Unknown token piece ${p}`);
      return id;
    });
    if (this.cache.size < 50000) this.cache.set(word, ids);
    return ids;
  }

  /** ids -> text (special tokens kept unless skipSpecial) */
  decode(ids, { skipSpecial = false } = {}) {
    let out = '', bytes = [];
    const flush = () => {
      if (bytes.length) { out += new TextDecoder().decode(new Uint8Array(bytes)); bytes = []; }
    };
    for (const id of ids) {
      if (this.specialIds.has(id)) {
        flush();
        if (!skipSpecial) out += this.idToToken[id];
        continue;
      }
      for (const ch of this.idToToken[id] || '') {
        const b = BYTE_MAP.dec.get(ch);
        if (b !== undefined) bytes.push(b);
      }
    }
    flush();
    return out;
  }

  /** How a single token should be shown in the UI (spaces visible, newlines as ↵). */
  display(id) {
    if (this.specialIds.has(id)) return this.idToToken[id];
    const t = this.decode([id]);
    return t.replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/�/g, '�') || '∅';
  }
}

/** ChatML prompt used by SmolLM2-Instruct. */
export function chatPrompt(question, system = 'You are a helpful AI assistant named SmolLM, trained by Hugging Face') {
  return `<|im_start|>system\n${system}<|im_end|>\n<|im_start|>user\n${question}<|im_end|>\n<|im_start|>assistant\n`;
}
