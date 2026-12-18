"""第 1 階段：把論文切成「章節 → 段落 → 公式」的索引。

這份索引有兩個用途：
1. 之後只把「需要的那幾段」送給模型（局部切片），避免模型一次讀太多而分心。
2. 用來檢查模型說的「出自第幾節、第幾號公式」是不是真的存在。

輸入格式：Markdown 純文字。
- 章節用 # 標題，例如 "## 3.2 Feature Extraction"
- 公式用 $$ ... $$ 包起來，並用 \\tag{3} 或結尾的 (3) 標上編號
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
# "3.2 Title"、"3.2. Title"、"A.1 Title"
NUMBERED_RE = re.compile(r"^((?:\d+|[A-Z])(?:\.\d+)*)\.?\s+(.+)$")
TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
TRAILING_LABEL_RE = re.compile(r"\(\s*([0-9]+[a-z]?)\s*\)\s*$")
# 內文中提到公式：Eq. (3)、Eqs. 3、Equation 3、式(3)、公式 (3)
EQ_REF_RE = re.compile(
    r"(?:Eqs?\.?|Equations?|式|公式)\s*\(?\s*([0-9]+[a-z]?)\s*\)?", re.IGNORECASE
)
# 內文中提到章節：Section 3.2、Sec. 3、§3.2、第 3.2 節
SEC_REF_RE = re.compile(
    r"(?:Sections?|Sec\.|§|第)\s*((?:\d+)(?:\.\d+)*)\s*節?", re.IGNORECASE
)
METHOD_TITLE_RE = re.compile(
    r"method|approach|proposed|framework|model|algorithm|方法|架構|模型", re.IGNORECASE
)
MOTIVATION_TITLE_RE = re.compile(r"abstract|introduction|摘要|導論|緒論|前言|背景", re.IGNORECASE)
CONCLUSION_TITLE_RE = re.compile(r"conclusion|discussion|summary|結論|討論|總結", re.IGNORECASE)


def normalize_eq_label(label: str) -> str:
    """把 'Eq. (3)'、'(3)'、'3' 都統一成 '3'。"""
    s = str(label).strip()
    s = re.sub(r"^(?:Eqs?\.?|Equations?|式|公式)\s*", "", s, flags=re.IGNORECASE)
    s = s.strip().strip("()（） ").strip()
    return s.lower()


def normalize_section_id(sec: str) -> str:
    """把 'Section 3.2'、'§3.2'、'3.2.' 統一成 '3.2'；非數字章節轉成小寫代號。"""
    s = str(sec).strip()
    s = re.sub(r"^(?:Sections?|Sec\.|§|第)\s*", "", s, flags=re.IGNORECASE)
    s = s.rstrip("節 .").strip()
    m = re.match(r"^((?:\d+|[A-Z])(?:\.\d+)*)", s)
    if m:
        return m.group(1)
    return slugify(s)


def slugify(text: str) -> str:
    s = re.sub(r"[^\w]+", "-", text.strip().lower()).strip("-")
    return s or "section"


@dataclass
class Block:
    """一個段落或一條公式。"""

    id: str
    kind: str  # "text" 或 "equation"
    text: str
    eq_label: str | None = None  # 只有公式才有


@dataclass
class Section:
    id: str
    number: str | None
    title: str
    level: int
    parent: str | None
    blocks: list[Block] = field(default_factory=list)
    children: list[str] = field(default_factory=list)

    @property
    def full_title(self) -> str:
        return f"{self.number} {self.title}" if self.number else self.title


@dataclass
class PaperIndex:
    paper_id: str
    title: str
    sections: dict[str, Section]
    order: list[str]

    # ---------- 查詢工具 ----------
    def section(self, sec_id: str) -> Section | None:
        return self.sections.get(normalize_section_id(sec_id))

    def subtree(self, sec_id: str) -> list[str]:
        """某一節加上它底下所有小節的 id。"""
        sec = self.section(sec_id)
        if not sec:
            return []
        out = [sec.id]
        for child in sec.children:
            out.extend(self.subtree(child))
        return out

    def section_text(self, sec_id: str, include_children: bool = True) -> str:
        ids = self.subtree(sec_id) if include_children else [normalize_section_id(sec_id)]
        parts = []
        for sid in ids:
            sec = self.sections.get(sid)
            if not sec:
                continue
            parts.append(f"[Section {sec.id}] {sec.full_title}")
            for b in sec.blocks:
                parts.append(b.text)
        return "\n\n".join(parts)

    def defined_equations(self, sec_ids: list[str]) -> set[str]:
        labels = set()
        for sid in sec_ids:
            sec = self.sections.get(sid)
            if sec:
                labels |= {b.eq_label for b in sec.blocks if b.eq_label}
        return labels

    def referenced_equations(self, sec_ids: list[str]) -> set[str]:
        labels = set()
        for sid in sec_ids:
            sec = self.sections.get(sid)
            if sec:
                for b in sec.blocks:
                    if b.kind == "text":
                        labels |= {normalize_eq_label(x) for x in EQ_REF_RE.findall(b.text)}
        return labels

    def all_equations(self) -> set[str]:
        return self.defined_equations(self.order)

    def find_top_section(self, pattern: re.Pattern) -> Section | None:
        for sid in self.order:
            sec = self.sections[sid]
            if sec.parent is None and pattern.search(sec.title):
                return sec
        return None

    def method_section(self) -> Section | None:
        """找出「研究方法」那一章；找不到就挑小節最多的那章。"""
        sec = self.find_top_section(METHOD_TITLE_RE)
        if sec:
            return sec
        tops = [self.sections[s] for s in self.order if self.sections[s].parent is None]
        return max(tops, key=lambda s: len(s.children), default=None)

    def to_json(self) -> dict:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "order": self.order,
            "sections": {
                sid: {
                    "id": s.id,
                    "number": s.number,
                    "title": s.title,
                    "full_title": s.full_title,
                    "level": s.level,
                    "parent": s.parent,
                    "children": s.children,
                    "blocks": [
                        {"id": b.id, "kind": b.kind, "text": b.text, "eq_label": b.eq_label}
                        for b in s.blocks
                    ],
                }
                for sid, s in self.sections.items()
            },
        }


def paper_id_of(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def build_index(text: str) -> PaperIndex:
    """把 Markdown 論文切成索引。"""
    lines = text.replace("\r\n", "\n").split("\n")
    sections: dict[str, Section] = {}
    order: list[str] = []
    stack: list[Section] = []  # 用來找出每一節的上一層
    title = ""

    current = Section(id="front", number=None, title="Front matter", level=0, parent=None)
    buf: list[str] = []
    in_eq = False
    eq_buf: list[str] = []

    def add_section(sec: Section):
        base, n = sec.id, 2
        while sec.id in sections:  # 避免同名
            sec.id = f"{base}-{n}"
            n += 1
        sections[sec.id] = sec
        order.append(sec.id)

    def flush_text():
        para = "\n".join(buf).strip()
        buf.clear()
        if para:
            current.blocks.append(Block(id=f"{current.id}-b{len(current.blocks) + 1}", kind="text", text=para))

    def add_equation(raw: str):
        body = raw.strip()
        label = None
        m = TAG_RE.search(body)
        if m:
            label = normalize_eq_label(m.group(1))
        else:
            m = TRAILING_LABEL_RE.search(body)
            if m:
                label = normalize_eq_label(m.group(1))
        current.blocks.append(
            Block(id=f"{current.id}-b{len(current.blocks) + 1}", kind="equation", text=body, eq_label=label)
        )

    for line in lines:
        stripped = line.strip()

        # ---- 公式區塊 ----
        if in_eq:
            eq_buf.append(line)
            if "$$" in stripped:
                in_eq = False
                add_equation("\n".join(eq_buf))
                eq_buf.clear()
            continue
        if stripped.startswith("$$"):
            flush_text()
            # 單行公式：$$ ... $$ (3)
            if stripped.count("$$") >= 2:
                add_equation(stripped)
            else:
                in_eq = True
                eq_buf = [line]
            continue

        # ---- 標題 ----
        m = HEADING_RE.match(line)
        if m:
            flush_text()
            level = len(m.group(1))
            heading = m.group(2).strip()
            if level == 1 and not title:
                title = heading
                continue
            nm = NUMBERED_RE.match(heading)
            number, name = (nm.group(1), nm.group(2)) if nm else (None, heading)
            sec_id = number if number else slugify(name)
            while stack and stack[-1].level >= level:
                stack.pop()
            parent = stack[-1].id if stack else None
            current = Section(id=sec_id, number=number, title=name, level=level, parent=parent)
            add_section(current)
            if parent:
                sections[parent].children.append(current.id)
            stack.append(current)
            continue

        # ---- 一般段落（空行分段）----
        if not stripped:
            flush_text()
        else:
            buf.append(line)

    flush_text()
    if in_eq and eq_buf:
        add_equation("\n".join(eq_buf))
    if current.id == "front" and current.blocks:
        sections["front"] = current
        order.insert(0, "front")

    return PaperIndex(paper_id=paper_id_of(text), title=title or "Untitled", sections=sections, order=order)


# ---------- 給模型看的「切片」 ----------

def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n].rstrip() + " …"


def macro_context(index: PaperIndex) -> str:
    """宏觀主幹只需要：摘要、導論、方法章的開頭與小節標題、結論。"""
    parts = [f"Title: {index.title}"]
    for sid in index.order:
        sec = index.sections[sid]
        if sec.parent is None and MOTIVATION_TITLE_RE.search(sec.title):
            parts.append(index.section_text(sid, include_children=False))
    method = index.method_section()
    if method:
        parts.append(index.section_text(method.id, include_children=False))
        outline = ["Method subsections (cite these ids):"]
        for cid in index.subtree(method.id)[1:]:
            c = index.sections[cid]
            first = next((b.text for b in c.blocks if b.kind == "text"), "")
            outline.append(f"- [Section {c.id}] {c.full_title}: {_clip(first, 300)}")
        parts.append("\n".join(outline))
    concl = index.find_top_section(CONCLUSION_TITLE_RE)
    if concl:
        parts.append(index.section_text(concl.id))
    return "\n\n".join(parts)


def cross_refs(index: PaperIndex, sec_id: str) -> list[str]:
    """找出這一節的內文有提到哪些「其他章節」。"""
    own = set(index.subtree(sec_id))
    found: list[str] = []
    for text in [b.text for sid in own for b in index.sections[sid].blocks if b.kind == "text"]:
        for ref in SEC_REF_RE.findall(text):
            rid = normalize_section_id(ref)
            if rid in index.sections and rid not in own and rid not in found:
                found.append(rid)
    return found


def local_context(index: PaperIndex, sec_id: str) -> tuple[str, list[str]]:
    """子流程用的局部切片：該節全文 + 被引用章節的重點摘要。

    回傳 (給模型的文字, 允許引用的章節 id 清單)。
    """
    main = index.section_text(sec_id)
    allowed = list(index.subtree(sec_id))
    refs = cross_refs(index, sec_id)
    if refs:
        lines = ["Referenced sections (short summary, for context only):"]
        for rid in refs:
            sec = index.sections[rid]
            first = " ".join(b.text for b in sec.blocks if b.kind == "text")
            eqs = [b.text for b in sec.blocks if b.kind == "equation"]
            lines.append(f"[Section {rid}] {sec.full_title}: {_clip(first, 600)}")
            lines.extend(eqs[:3])
            allowed.append(rid)
        main += "\n\n" + "\n".join(lines)
    return main, allowed
